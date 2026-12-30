//! Capture redirects the whole process's stdout/stderr. The test re-runs itself as a child
//! process so the parent can check the child's real stdout/stderr: captured lines must be in the
//! log and not on the streams, and writes after the capture ends must reach the streams again.

use std::io::Write;
use std::process::Command;

use sumi_log::capture::Capture;
use sumi_log::{Ring, RingLayer};
use tracing::Level;
use tracing_subscriber::prelude::*;

const CHILD: &str = "SUMI_LOG_CAPTURE_CHILD";

#[cfg(windows)]
fn crt_write(fd: i32, b: &[u8]) {
    unsafe extern "C" {
        fn _write(fd: i32, buf: *const std::ffi::c_void, n: u32) -> i32;
    }
    // SAFETY: b is valid for b.len() bytes.
    unsafe { _write(fd, b.as_ptr().cast(), b.len() as u32) };
}

#[cfg(unix)]
fn crt_write(fd: i32, b: &[u8]) {
    // SAFETY: b is valid for b.len() bytes.
    unsafe { libc::write(fd, b.as_ptr().cast(), b.len()) };
}

#[cfg(windows)]
fn crt_puts(s: &std::ffi::CStr) {
    unsafe extern "C" {
        fn puts(s: *const std::ffi::c_char) -> i32;
    }
    // SAFETY: s is NUL-terminated.
    unsafe { puts(s.as_ptr()) };
}

#[cfg(unix)]
fn crt_puts(s: &std::ffi::CStr) {
    // SAFETY: s is NUL-terminated.
    unsafe { libc::puts(s.as_ptr()) };
}

/// The child: capture, write through every path, restore, write again.
fn child() {
    let ring = Ring::new(1000);
    tracing_subscriber::registry()
        .with(RingLayer::new(ring.clone()))
        .init();
    let cap = Capture::start().unwrap();
    println!("captured rust stdout");
    std::io::stdout().flush().unwrap();
    eprintln!("captured rust stderr");
    crt_write(1, b"captured crt write stdout\n");
    crt_write(2, b"captured crt write stderr\n");
    crt_puts(c"captured crt puts");
    drop(cap);
    let got: Vec<(String, Level, String)> = ring
        .since(0, 100)
        .iter()
        .map(|r| (r.target.clone(), r.level, r.message.clone()))
        .collect();
    for (msg, level) in [
        ("captured rust stdout", Level::INFO),
        ("captured rust stderr", Level::WARN),
        ("captured crt write stdout", Level::INFO),
        ("captured crt write stderr", Level::WARN),
        ("captured crt puts", Level::INFO),
    ] {
        assert!(
            got.iter()
                .any(|(t, l, m)| t == "native" && *l == level && m == msg),
            "{msg} missing from {got:?}"
        );
    }
    let before = ring.seq();
    println!("restored rust stdout");
    std::io::stdout().flush().unwrap();
    eprintln!("restored rust stderr");
    crt_write(1, b"restored crt stdout\n");
    crt_write(2, b"restored crt stderr\n");
    assert_eq!(ring.seq(), before, "writes after restore went into the log");
}

#[test]
fn rust_and_c_runtime_writes_land_in_the_log_and_restore_cleanly() {
    if std::env::var_os(CHILD).is_some() {
        child();
        return;
    }
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "rust_and_c_runtime_writes_land_in_the_log_and_restore_cleanly",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "child failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    for s in [
        "restored rust stdout",
        "restored crt stdout",
        "test result: ok",
    ] {
        assert!(
            stdout.contains(s),
            "{s:?} missing from child stdout:\n{stdout}"
        );
    }
    for s in ["restored rust stderr", "restored crt stderr"] {
        assert!(
            stderr.contains(s),
            "{s:?} missing from child stderr:\n{stderr}"
        );
    }
    assert!(
        !stdout.contains("captured") && !stderr.contains("captured"),
        "captured text leaked\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
