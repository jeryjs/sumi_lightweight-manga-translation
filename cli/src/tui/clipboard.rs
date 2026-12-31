//! Clipboard write through the platform tool, on a thread (no extra crate). The text goes in
//! through stdin, never argv; the result comes back as [`Msg::Copied`].

use std::io::Write;
use std::process::{Command, Stdio};

use super::shell::{Msg, Waker};

/// Candidate tools, first that works wins.
fn tools() -> &'static [(&'static str, &'static [&'static str])] {
    #[cfg(windows)]
    {
        &[(
            "powershell",
            &[
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Console]::InputEncoding = [Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())",
            ],
        )]
    }
    #[cfg(target_os = "macos")]
    {
        &[("pbcopy", &[])]
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard", "-in"]),
            ("xsel", &["--clipboard", "--input"]),
        ]
    }
}

fn write(text: &str) -> Result<usize, String> {
    let mut last = String::from("no clipboard tool found");
    for (cmd, args) in tools() {
        let child = Command::new(cmd)
            .args(*args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        let mut child = match child {
            Ok(c) => c,
            Err(e) => {
                last = format!("{cmd}: {e}");
                continue;
            }
        };
        if let Some(mut i) = child.stdin.take()
            && let Err(e) = i.write_all(text.as_bytes())
        {
            let _ = child.kill();
            let _ = child.wait();
            last = format!("{cmd}: {e}");
            continue;
        }
        match child.wait() {
            Ok(s) if s.success() => return Ok(text.chars().count()),
            Ok(s) => last = format!("{cmd} exited with {s}"),
            Err(e) => last = format!("{cmd}: {e}"),
        }
    }
    Err(last)
}

/// Copy `text` to the system clipboard on a thread; reports [`Msg::Copied`].
pub fn copy(text: String, waker: &Waker) {
    let w = waker.clone();
    let spawned = std::thread::Builder::new()
        .name("sumi-clipboard-write".into())
        .spawn(move || w.send(Msg::Copied(write(&text))));
    if let Err(e) = spawned {
        waker.send(Msg::Copied(Err(format!("thread: {e}"))));
    }
}
