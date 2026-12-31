//! Machine output stays on stdout and is never mixed with logs, even at the most verbose level:
//! logs go to stderr (and the log file) only.

use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sumi-streams-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// sumi with an empty config and every log level enabled.
fn sumi(dir: &std::path::Path) -> Command {
    let cfg = dir.join("sumi.toml");
    std::fs::write(&cfg, "").unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_sumi"));
    c.arg("--config")
        .arg(&cfg)
        .env("SUMI_LOG", "trace")
        .env_remove("RUST_LOG")
        .stdin(Stdio::null());
    c
}

const LEVELS: [&str; 5] = ["TRACE", "DEBUG", "INFO", "WARN", "ERROR"];

/// The one skip rule for serve tests: serve stopped before LISTENING, and its log says the
/// ONNX Runtime or a model is missing (anything else is a failure).
fn skip_no_runtime(log: &str) {
    assert!(
        log.contains("ONNX Runtime") || log.contains("model"),
        "serve exited before LISTENING:\n{log}"
    );
    eprintln!("skipped: no ONNX Runtime / models here");
}

fn has_log_line(s: &str) -> bool {
    s.lines().any(|l| LEVELS.iter().any(|lv| l.starts_with(lv)))
}

#[test]
fn doctor_stdout_is_only_the_report() {
    let dir = scratch("doctor");
    let out = sumi(&dir).arg("doctor").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert!(stdout.starts_with(&format!("sumi {}\n", env!("CARGO_PKG_VERSION"))));
    let keys = [
        "sumi ",
        "hardware ",
        "profile ",
        "translate ",
        "root ",
        "models ",
        "model ",
        "ort ",
    ];
    for l in stdout.lines() {
        assert!(
            keys.iter().any(|k| l.starts_with(k)),
            "unexpected stdout line {l:?}"
        );
    }
    assert!(!has_log_line(&stdout), "{stdout}");
    assert!(
        stderr.contains("logging started"),
        "logs reach stderr: {stderr}"
    );
}

#[test]
fn json_mode_keeps_logs_off_stdout() {
    let dir = scratch("json");
    let empty = dir.join("no-pages");
    std::fs::create_dir_all(&empty).unwrap();
    let out = sumi(&dir).arg("--json").arg(&empty).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    // stdout carries only the one JSON error object, never a log line
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "{stdout}");
    let v: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON error object");
    assert_eq!(v["ok"], false, "{stdout}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("no images found"))
    );
    assert!(!has_log_line(&stdout), "{stdout}");
    assert!(stderr.contains("logging started"), "{stderr}");
    assert!(stderr.contains("error: no images found"), "{stderr}");
}

/// The first stdout line of sumi serve is LISTENING (harnesses wait for it). Needs ONNX Runtime
/// and the models of the project root; without them the test reports that and passes.
#[test]
fn serve_first_stdout_line_is_listening() {
    let dir = scratch("serve");
    let mut child = sumi(&dir)
        .args([
            "serve",
            "--port",
            "0",
            "--token",
            "t",
            "--no-gpu",
            "--no-warm",
        ])
        .args(["--backend", "none", "--data-dir"])
        .arg(dir.join("data"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    // drain stderr while waiting: at trace level start-up writes far more than a pipe buffer,
    // and an unread pipe would block the server before LISTENING
    let mut err_pipe = child.stderr.take().unwrap();
    let err = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err_pipe.read_to_string(&mut s);
        s
    });
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut r = BufReader::new(&mut stdout);
        let mut first = String::new();
        let _ = r.read_line(&mut first);
        let _ = tx.send(first);
    });
    let first = rx.recv_timeout(Duration::from_secs(300));
    let _ = child.kill();
    let _ = child.wait();
    let stderr = err.join().unwrap_or_default();
    let first = first.expect("sumi serve neither printed a line nor exited in 300 s");
    if first.is_empty() {
        skip_no_runtime(&stderr);
        return;
    }
    assert!(
        first.starts_with("LISTENING http://"),
        "first stdout line {first:?}\n{stderr}"
    );
    assert!(stderr.contains("logging started"), "{stderr}");
}

/// sumi serve's console: the banner follows LISTENING on stderr; a pipe gets no escape sequences
/// (NO_COLOR-free, non-terminal); --log-format json gives one JSON object per stderr line.
#[test]
fn serve_console_banner_plain_on_a_pipe_and_json_on_request() {
    for json in [false, true] {
        let dir = scratch(if json { "serve-json" } else { "serve-human" });
        let mut c = sumi(&dir);
        c.env("SUMI_LOG", "warn")
            .env_remove("CLICOLOR_FORCE")
            .env_remove("FORCE_COLOR")
            .args([
                "serve",
                "--port",
                "0",
                "--token",
                "t",
                "--no-gpu",
                "--no-warm",
            ])
            .args(["--backend", "none", "--data-dir"])
            .arg(dir.join("data"));
        if json {
            c.args(["--log-format", "json"]);
        }
        let mut child = c
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut err_pipe = child.stderr.take().unwrap();
        let err = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err_pipe.read_to_string(&mut s);
            s
        });
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut first = String::new();
            let _ = BufReader::new(&mut stdout).read_line(&mut first);
            let _ = tx.send(first);
        });
        let first = rx
            .recv_timeout(Duration::from_secs(300))
            .expect("no LISTENING in 300 s");
        // the banner is written right after LISTENING
        std::thread::sleep(Duration::from_millis(500));
        let _ = child.kill();
        let _ = child.wait();
        let stderr = err.join().unwrap_or_default();
        if first.is_empty() {
            skip_no_runtime(&stderr);
            return;
        }
        assert!(first.starts_with("LISTENING http://"), "{first:?}");
        assert!(
            !stderr.contains('\x1b'),
            "escape sequences on a pipe:\n{stderr}"
        );
        assert!(stderr.contains("API v1 · ready"), "{stderr}");
        if json {
            for l in stderr.lines() {
                let v: serde_json::Value =
                    serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}"));
                assert!(v["level"].is_string() && v["msg"].is_string(), "{l}");
            }
            assert!(stderr.contains("\"kind\":\"banner\""), "{stderr}");
        } else {
            assert!(
                stderr
                    .lines()
                    .any(|l| l.trim_start().starts_with("token") && l.ends_with('t')),
                "{stderr}"
            );
        }
    }
}

/// sumi serve --token-hidden: the generated token is on no stderr line (trace level, every
/// target) and not in the log file; the banner shows a mask and names the token file.
#[test]
fn serve_token_hidden_keeps_the_token_out_of_every_log() {
    let dir = scratch("serve-hidden");
    let data = dir.join("data");
    let mut child = sumi(&dir)
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .args([
            "serve",
            "--port",
            "0",
            "--token-hidden",
            "--no-gpu",
            "--no-warm",
        ])
        .args(["--backend", "none", "--data-dir"])
        .arg(&data)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut err_pipe = child.stderr.take().unwrap();
    let err = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err_pipe.read_to_string(&mut s);
        s
    });
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut first = String::new();
        let _ = BufReader::new(&mut stdout).read_line(&mut first);
        let _ = tx.send(first);
    });
    let first = rx
        .recv_timeout(Duration::from_secs(300))
        .expect("no LISTENING in 300 s");
    std::thread::sleep(Duration::from_millis(500));
    let _ = child.kill();
    let _ = child.wait();
    let stderr = err.join().unwrap_or_default();
    if first.is_empty() {
        skip_no_runtime(&stderr);
        return;
    }
    let token = std::fs::read_to_string(data.join("token")).unwrap();
    let token = token.trim();
    assert!(token.starts_with("sumi-"), "{token:?}");
    assert!(!stderr.contains(token), "token on stderr:\n{stderr}");
    let file = data.join("token").display().to_string();
    assert!(
        stderr
            .lines()
            .any(|l| l.contains("\u{2022}\u{2022}\u{2022}\u{2022}") && l.contains(&file)),
        "{stderr}"
    );
    // the log file of the project root (bootstrap root = the crate dir for test builds)
    let logs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/logs");
    for name in ["sumi.log", "sumi.log.1"] {
        if let Ok(s) = std::fs::read_to_string(logs.join(name)) {
            assert!(!s.contains(token), "token in {name}");
        }
    }
}

/// S4: `sumi serve` in its own process group (as a service manager starts it) stops on
/// Ctrl-Break while loading models and when listening: exit 0 within 2 s.
#[cfg(windows)]
#[test]
fn serve_stops_on_ctrl_break_while_loading_and_listening() {
    use std::os::windows::process::CommandExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GenerateConsoleCtrlEvent(event: u32, group: u32) -> i32;
    }
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CTRL_BREAK_EVENT: u32 = 1;
    for (name, ready, want) in [
        ("loading", "inpaint model", "stopped while loading models"),
        ("listening", "LISTENING", "stopped"),
    ] {
        let dir = scratch(&format!("ctrl-{name}"));
        let mut child = sumi(&dir)
            .env("SUMI_LOG", "info")
            .args([
                "serve",
                "--port",
                "0",
                "--token",
                "t",
                "--backend",
                "local",
                "--no-warm",
            ])
            .arg("--data-dir")
            .arg(dir.join("data"))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .creation_flags(CREATE_NEW_PROCESS_GROUP)
            .spawn()
            .unwrap();
        let (tx, rx) = mpsc::channel::<String>();
        let pipes: Vec<Box<dyn Read + Send>> = vec![
            Box::new(child.stdout.take().unwrap()),
            Box::new(child.stderr.take().unwrap()),
        ];
        for p in pipes {
            let tx = tx.clone();
            std::thread::spawn(move || {
                for l in BufReader::new(p).lines().map_while(Result::ok) {
                    let _ = tx.send(l);
                }
            });
        }
        drop(tx);
        let mut seen = String::new();
        let deadline = std::time::Instant::now() + Duration::from_secs(300);
        while !seen.contains(ready) && std::time::Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(l) => seen.push_str(&(l + "\n")),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        if !seen.contains(ready) {
            let _ = child.kill();
            let _ = child.wait();
            skip_no_runtime(&seen);
            return;
        }
        // SAFETY: sends Ctrl-Break to the child's own process group only
        if unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, child.id()) } == 0 {
            let _ = child.kill();
            let _ = child.wait();
            eprintln!("skipped: no console to send Ctrl-Break");
            return;
        }
        let t0 = std::time::Instant::now();
        let status = loop {
            if let Some(s) = child.try_wait().unwrap() {
                break Some(s);
            }
            if t0.elapsed() > Duration::from_secs(5) {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        while let Ok(l) = rx.recv_timeout(Duration::from_millis(300)) {
            seen.push_str(&(l + "\n"));
        }
        let secs = t0.elapsed().as_secs_f64();
        assert_eq!(status.and_then(|s| s.code()), Some(0), "{name}: {seen}");
        assert!(secs < 2.0, "{name}: took {secs:.2}s");
        assert!(seen.contains(want), "{name}: {seen}");
    }
}
