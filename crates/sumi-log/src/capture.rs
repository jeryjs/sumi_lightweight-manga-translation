//! Native stdout/stderr capture while the TUI owns the terminal.
//!
//! [Capture] points the process's stdout and stderr (the OS handles and the C runtime's fds 1
//! and 2) at pipes. One drain thread per pipe logs each line with target "native" (stdout at
//! info, stderr at warn), so prints from Rust code and from native libraries (ONNX Runtime,
//! CUDA) land in the log instead of on the screen. [TerminalGuard] adds the real console for
//! drawing (CONOUT$ on Windows, /dev/tty on Unix) and owns the terminal restore: dropping it, or
//! a fatal panic, restores the terminal and then the handles.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Target of captured lines.
pub const TARGET: &str = "native";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stream {
    Stdout,
    Stderr,
}

fn log_line(stream: Stream, raw: &[u8]) {
    let text = String::from_utf8_lossy(raw);
    let line = text.trim_end_matches(['\r', '\n']);
    if line.trim().is_empty() {
        return;
    }
    match stream {
        Stream::Stdout => tracing::info!(target: TARGET, stream = "stdout", "{line}"),
        Stream::Stderr => tracing::warn!(target: TARGET, stream = "stderr", "{line}"),
    }
}

fn spawn_drain(stream: Stream, pipe: File) -> io::Result<JoinHandle<()>> {
    let name = match stream {
        Stream::Stdout => "sumi-capture-out",
        Stream::Stderr => "sumi-capture-err",
    };
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            let mut r = BufReader::new(pipe);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match r.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => log_line(stream, &buf),
                }
            }
        })
}

type Shared = Arc<Mutex<Option<sys::Redirect>>>;

fn release(r: &Shared) {
    let taken = r.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(taken);
}

/// stdout/stderr redirected into the log until dropped (drop restores them and waits until
/// everything written before was logged).
pub struct Capture {
    redirect: Shared,
    drains: Vec<JoinHandle<()>>,
}

impl Capture {
    pub fn start() -> io::Result<Self> {
        let (redirect, pipes) = sys::Redirect::start()?;
        let mut me = Self {
            redirect: Arc::new(Mutex::new(Some(redirect))),
            drains: Vec::new(),
        };
        for (stream, pipe) in pipes {
            me.drains.push(spawn_drain(stream, pipe)?);
        }
        Ok(me)
    }

    /// Point stdout/stderr back at what they were; safe to call from a panic hook, idempotent.
    fn restorer(&self) -> impl Fn() + Send + Sync + 'static {
        let r = self.redirect.clone();
        move || release(&r)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        release(&self.redirect);
        for d in self.drains.drain(..) {
            let _ = d.join();
        }
    }
}

/// The real console, for drawing while stdout is captured.
pub struct Console(sys::ConsoleOut);

impl Console {
    pub fn open() -> io::Result<Self> {
        sys::ConsoleOut::open().map(Self)
    }
}

impl Write for Console {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

/// Terminal ownership for the TUI: the console to draw on, the stdout/stderr capture and the
/// terminal restore (raw mode, alternate screen, ...) as one RAII value.
pub struct TerminalGuard {
    restore: Arc<dyn Fn() + Send + Sync>,
    capture: Option<Capture>,
}

impl TerminalGuard {
    /// Open the console and start the capture. restore_terminal undoes the caller's terminal
    /// setup (it should open its own [Console]); it runs once, on drop or on a fatal panic.
    pub fn start(
        restore_terminal: impl Fn() + Send + Sync + 'static,
    ) -> io::Result<(Self, Console)> {
        if crate::stderr_active() {
            // the stderr sink would write captured lines back into the pipe
            return Err(io::Error::other(
                "stdout/stderr capture needs logging in Mode::Tui",
            ));
        }
        let console = Console::open()?;
        let capture = Capture::start()?;
        let handles = capture.restorer();
        let done = AtomicBool::new(false);
        let restore: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if !done.swap(true, Ordering::SeqCst) {
                restore_terminal();
            }
            handles();
        });
        crate::panic::set_restore(restore.clone());
        Ok((
            Self {
                restore,
                capture: Some(capture),
            },
            console,
        ))
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        crate::panic::clear_restore();
        (self.restore)();
        drop(self.capture.take());
    }
}

fn flush_rust() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::FromRawHandle;
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::{
        CloseHandle, DUPLICATE_SAME_ACCESS, DuplicateHandle, GENERIC_READ, GENERIC_WRITE, HANDLE,
        INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle, WriteConsoleW,
    };
    use windows_sys::Win32::System::Pipes::CreatePipe;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::Stream;

    // C runtime (ucrt, shared with native DLLs such as onnxruntime.dll). For fds 0-2, _dup2 and
    // _close also call SetStdHandle and close the fd's previous OS handle.
    unsafe extern "C" {
        fn _dup(fd: i32) -> i32;
        fn _dup2(from: i32, to: i32) -> i32;
        fn _close(fd: i32) -> i32;
        fn _open_osfhandle(handle: isize, flags: i32) -> i32;
        fn _get_osfhandle(fd: i32) -> isize;
        fn fflush(stream: *mut c_void) -> i32;
    }
    const O_WRONLY: i32 = 0x0001;
    const O_BINARY: i32 = 0x8000;

    const STDS: [(STD_HANDLE, i32, Stream); 2] = [
        (STD_OUTPUT_HANDLE, 1, Stream::Stdout),
        (STD_ERROR_HANDLE, 2, Stream::Stderr),
    ];

    fn flush_all() {
        super::flush_rust();
        // SAFETY: fflush(NULL) flushes every C stdio stream.
        unsafe { fflush(null_mut()) };
    }

    /// A duplicate of h in this process (null for a null/invalid h or on failure).
    fn dup_handle(h: HANDLE) -> HANDLE {
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            return null_mut();
        }
        let mut out: HANDLE = null_mut();
        // SAFETY: duplicate of our own handle into our own process.
        let ok = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                h,
                GetCurrentProcess(),
                &mut out,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        };
        if ok == 0 { null_mut() } else { out }
    }

    struct Saved {
        /// our copy of the original std handle (the CRT closes the original in _dup2)
        handle: HANDLE,
        /// _dup of the original CRT fd, -1 if the fd was not open
        fd: i32,
        /// the pipe's write end installed as the std handle
        writer: HANDLE,
    }

    pub struct Redirect {
        saved: Vec<Saved>,
    }

    // SAFETY: the raw handles are process-wide kernel handles, usable from any thread.
    unsafe impl Send for Redirect {}

    impl Redirect {
        pub fn start() -> io::Result<(Self, Vec<(Stream, File)>)> {
            flush_all();
            let mut me = Self { saved: Vec::new() };
            let mut readers = Vec::new();
            for (std, fd, stream) in STDS {
                let (mut r, mut w): (HANDLE, HANDLE) = (null_mut(), null_mut());
                // SAFETY: out-pointers are valid; the handles are owned below.
                if unsafe { CreatePipe(&mut r, &mut w, null(), 0) } == 0 {
                    return Err(io::Error::last_os_error());
                }
                // SAFETY: r is a fresh pipe handle owned by the File from here on.
                readers.push((stream, unsafe { File::from_raw_handle(r) }));
                let crt_handle = dup_handle(w);
                if crt_handle.is_null() {
                    let e = io::Error::last_os_error();
                    // SAFETY: w is ours and not shared yet.
                    unsafe { CloseHandle(w) };
                    return Err(e);
                }
                // SAFETY: _open_osfhandle takes ownership of crt_handle; _dup2 copies it onto fd
                // (closing fd's old handle, which is why the original is duplicated first).
                unsafe {
                    let crt = _open_osfhandle(crt_handle as isize, O_WRONLY | O_BINARY);
                    if crt < 0 {
                        CloseHandle(crt_handle);
                        CloseHandle(w);
                        return Err(io::Error::other("_open_osfhandle failed"));
                    }
                    let saved = Saved {
                        handle: dup_handle(GetStdHandle(std)),
                        fd: _dup(fd),
                        writer: w,
                    };
                    _dup2(crt, fd);
                    _close(crt);
                    SetStdHandle(std, w);
                    me.saved.push(saved);
                }
            }
            Ok((me, readers))
        }
    }

    impl Drop for Redirect {
        fn drop(&mut self) {
            flush_all();
            for ((std, fd, _), s) in STDS.iter().zip(self.saved.drain(..)) {
                // SAFETY: restores what start saved. Closing the CRT's pipe handle (in _dup2 or
                // _close) and our writer closes every write end, which ends the drain thread.
                unsafe {
                    if s.fd >= 0 {
                        _dup2(s.fd, *fd);
                        _close(s.fd);
                        // CRT fd and Win32 std handle name the same object again
                        SetStdHandle(*std, _get_osfhandle(*fd) as HANDLE);
                        if !s.handle.is_null() {
                            CloseHandle(s.handle);
                        }
                    } else {
                        _close(*fd);
                        // no CRT fd before: the process owns our copy from here on
                        SetStdHandle(*std, s.handle);
                    }
                    CloseHandle(s.writer);
                }
            }
        }
    }

    /// CONOUT$ written with WriteConsoleW, so UTF-8 output is right whatever the code page.
    pub struct ConsoleOut {
        handle: HANDLE,
        pending: Vec<u8>,
    }

    // SAFETY: a console handle may be used from any thread.
    unsafe impl Send for ConsoleOut {}

    impl ConsoleOut {
        pub fn open() -> io::Result<Self> {
            let name: Vec<u16> = "CONOUT$\0".encode_utf16().collect();
            // SAFETY: name is NUL-terminated; the handle is owned by Self.
            let handle = unsafe {
                CreateFileW(
                    name.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null(),
                    OPEN_EXISTING,
                    0,
                    null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                handle,
                pending: Vec::new(),
            })
        }

        /// Write the complete UTF-8 prefix of pending; an incomplete trailing sequence waits.
        fn drain(&mut self) -> io::Result<()> {
            let valid = match std::str::from_utf8(&self.pending) {
                Ok(s) => s.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => self.pending.len(),
            };
            if valid == 0 {
                return Ok(());
            }
            let wide: Vec<u16> = String::from_utf8_lossy(&self.pending[..valid])
                .encode_utf16()
                .collect();
            let mut off = 0;
            while off < wide.len() {
                let mut end = (off + 8192).min(wide.len());
                if end < wide.len() && (0xD800..0xDC00).contains(&wide[end - 1]) {
                    end -= 1;
                }
                let mut n = 0u32;
                // SAFETY: the slice is valid for (end - off) u16s.
                let ok = unsafe {
                    WriteConsoleW(
                        self.handle,
                        wide[off..].as_ptr().cast(),
                        (end - off) as u32,
                        &mut n,
                        null(),
                    )
                };
                if ok == 0 {
                    return Err(io::Error::last_os_error());
                }
                if n == 0 {
                    return Err(io::ErrorKind::WriteZero.into());
                }
                off += n as usize;
            }
            self.pending.drain(..valid);
            Ok(())
        }

        pub fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.pending.extend_from_slice(buf);
            if self.pending.len() >= 64 * 1024 {
                self.drain()?;
            }
            Ok(buf.len())
        }

        pub fn flush(&mut self) -> io::Result<()> {
            self.drain()
        }
    }

    impl Drop for ConsoleOut {
        fn drop(&mut self) {
            let _ = self.drain();
            // SAFETY: handle came from CreateFileW and is closed once.
            unsafe { CloseHandle(self.handle) };
        }
    }
}

#[cfg(unix)]
mod sys {
    use std::fs::{File, OpenOptions};
    use std::io::{self, Write};
    use std::os::fd::FromRawFd;

    use super::Stream;

    const STDS: [(i32, Stream); 2] = [(1, Stream::Stdout), (2, Stream::Stderr)];

    fn flush_all() {
        super::flush_rust();
        // SAFETY: fflush(NULL) flushes every C stdio stream.
        unsafe { libc::fflush(std::ptr::null_mut()) };
    }

    fn cloexec(fd: i32) {
        // SAFETY: fd is a valid descriptor we own.
        unsafe {
            let f = libc::fcntl(fd, libc::F_GETFD);
            libc::fcntl(fd, libc::F_SETFD, f | libc::FD_CLOEXEC);
        }
    }

    pub struct Redirect {
        saved: Vec<i32>,
    }

    impl Redirect {
        pub fn start() -> io::Result<(Self, Vec<(Stream, File)>)> {
            flush_all();
            let mut me = Self { saved: Vec::new() };
            let mut readers = Vec::new();
            for (fd, stream) in STDS {
                let mut p = [0i32; 2];
                // SAFETY: p has room for two descriptors.
                if unsafe { libc::pipe(p.as_mut_ptr()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                cloexec(p[0]);
                cloexec(p[1]);
                // SAFETY: p[0] is ours; the File owns it from here on.
                readers.push((stream, unsafe { File::from_raw_fd(p[0]) }));
                // SAFETY: plain descriptor juggling on descriptors we own.
                unsafe {
                    let saved = libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0);
                    libc::dup2(p[1], fd);
                    libc::close(p[1]);
                    me.saved.push(saved);
                }
            }
            Ok((me, readers))
        }
    }

    impl Drop for Redirect {
        fn drop(&mut self) {
            flush_all();
            for ((fd, _), saved) in STDS.iter().zip(self.saved.drain(..)) {
                // SAFETY: restores what start saved; this closes the pipe's last write end.
                unsafe {
                    if saved >= 0 {
                        libc::dup2(saved, *fd);
                        libc::close(saved);
                    } else {
                        libc::close(*fd);
                    }
                }
            }
        }
    }

    pub struct ConsoleOut(File);

    impl ConsoleOut {
        pub fn open() -> io::Result<Self> {
            OpenOptions::new().write(true).open("/dev/tty").map(Self)
        }
        pub fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.write(buf)
        }
        pub fn flush(&mut self) -> io::Result<()> {
            self.0.flush()
        }
    }
}
