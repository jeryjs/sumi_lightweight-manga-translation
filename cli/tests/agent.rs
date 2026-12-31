//! Agent-facing contract: no-terminal guards, exit codes, one JSON error object, doctor /
//! models / download-models JSON, and `sumi config` edits that keep comments and refuse secrets.
//! Every test runs sumi with stdin from null and stdout/stderr piped (no terminal).

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::Value;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("sumi-agent-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A scratch dir with `sumi.toml` holding `toml`.
fn with_config(name: &str, toml: &str) -> (PathBuf, PathBuf) {
    let d = scratch(name);
    let cfg = d.join("sumi.toml");
    std::fs::write(&cfg, toml).unwrap();
    (d, cfg)
}

fn run(cfg: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sumi"))
        .arg("--config")
        .arg(cfg)
        .args(args)
        .env_remove("SUMI_LOG")
        .env_remove("RUST_LOG")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

fn bare(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_sumi"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap()
}

fn code(o: &Output) -> i32 {
    o.status.code().expect("exited normally")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

/// stdout is exactly one JSON object.
fn one_json(o: &Output) -> Value {
    let s = stdout(o);
    let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "want one JSON line on stdout, got:\n{s}");
    serde_json::from_str(lines[0]).unwrap_or_else(|e| panic!("not JSON ({e}): {s}"))
}

/// The JSON error contract: `{ok:false, error:{code, message}}` and the given exit code.
fn assert_error(o: &Output, exit: i32, err_code: &str) {
    assert_eq!(code(o), exit, "stderr: {}", stderr(o));
    let v = one_json(o);
    assert_eq!(v["ok"], false, "{v}");
    assert_eq!(v["error"]["code"], err_code, "{v}");
    assert!(
        v["error"]["message"]
            .as_str()
            .is_some_and(|m| !m.is_empty())
    );
}

#[test]
fn interactive_commands_refuse_without_a_terminal() {
    let (_d, cfg) = with_config("notty", "");
    for cmd in [&["tui"][..], &["config"][..]] {
        let t = std::time::Instant::now();
        let o = run(&cfg, cmd);
        assert!(t.elapsed().as_secs() < 30, "{cmd:?} hung");
        assert_eq!(code(&o), 2, "{cmd:?}: {}", stderr(&o));
        let err = stderr(&o);
        assert!(err.contains("needs a terminal"), "{err}");
        assert!(err.contains("sumi config get"), "no pointer: {err}");
        assert!(stdout(&o).is_empty());
    }
}

#[test]
fn help_serve_is_the_real_serve_usage() {
    for args in [&["help", "serve"][..], &["serve", "--help"][..]] {
        let o = bare(args);
        assert_eq!(code(&o), 0, "{args:?}");
        let s = stdout(&o);
        assert!(
            s.contains("--port") && s.contains("--token"),
            "{args:?}: {s}"
        );
        assert!(s.contains("Exit codes"), "{args:?}: {s}");
    }
}

#[test]
fn serve_version_and_bad_arguments() {
    let o = bare(&["serve", "--version"]);
    assert_eq!(code(&o), 0);
    assert_eq!(
        stdout(&o).trim(),
        format!("sumi {}", env!("CARGO_PKG_VERSION"))
    );
    let o = bare(&["serve", "--bogus"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("--bogus"));
}

#[test]
fn top_level_flags_a_subcommand_would_ignore_are_refused() {
    let (_d, cfg) = with_config("toplevel", "");
    assert_error(&run(&cfg, &["--json", "serve"]), 2, "usage");
    assert_error(&run(&cfg, &["--json", "tui"]), 2, "usage");
    let o = run(&cfg, &["--tier", "gpu-4g", "config", "get"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    let o = run(&cfg, &["--tier", "gpu-4g", "serve"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    // passed on where the subcommand uses them
    let o = run(&cfg, &["--json", "--tier", "lite-4g", "doctor"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(one_json(&o)["tier"]["effective"], "lite-4g");
}

#[test]
fn clap_errors_become_json_with_exit_2() {
    let (_d, cfg) = with_config("clap", "");
    assert_error(&run(&cfg, &["--json", "--bogus"]), 2, "usage");
    assert_error(
        &run(&cfg, &["doctor", "--json", "--tier", "huge"]),
        2,
        "usage",
    );
    // without --json: plain stderr, nothing on stdout
    let o = run(&cfg, &["--bogus"]);
    assert_eq!(code(&o), 2);
    assert!(stdout(&o).is_empty());
}

#[test]
fn every_subcommand_help_has_the_exit_codes() {
    for args in [
        &["--help"][..],
        &["doctor", "--help"][..],
        &["download-models", "--help"][..],
        &["models", "status", "--help"][..],
        &["config", "set", "--help"][..],
        &["config", "set-secret", "--help"][..],
        &["tui", "--help"][..],
    ] {
        let o = bare(args);
        assert_eq!(code(&o), 0, "{args:?}");
        let s = stdout(&o);
        assert!(
            s.contains("Exit codes") && s.contains("130"),
            "{args:?}: {s}"
        );
    }
}

#[test]
fn doctor_json_reports_and_never_prints_a_key() {
    let secret = "sk-agent-test-0123456789";
    let (_d, cfg) = with_config(
        "doctor",
        &format!(
            "[models]\npreset = \"cpu-16g\"\n\n[translate.profiles.g]\npreset = \"gemini\"\napi_key = \"{secret}\"\n"
        ),
    );
    let o = run(&cfg, &["doctor", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(!stdout(&o).contains(secret) && !stderr(&o).contains(secret));
    let v = one_json(&o);
    for k in [
        "version",
        "os",
        "arch",
        "cores",
        "device",
        "tier",
        "models",
        "translators",
    ] {
        assert!(!v[k].is_null(), "doctor --json lacks {k}: {v}");
    }
    assert_eq!(v["tier"]["preset"], "cpu-16g");
    assert_eq!(v["tier"]["effective"], "cpu-16g");
    assert_eq!(v["tier"]["reason"], "set by [models] preset");
    let o = run(&cfg, &["doctor", "--json", "--tier", "lite-4g"]);
    let v = one_json(&o);
    assert_eq!(v["tier"]["effective"], "lite-4g");
    assert_eq!(v["tier"]["reason"], "set by --tier");
    let m = &v["models"].as_array().unwrap()[0];
    for k in ["id", "stage", "present", "need", "why"] {
        assert!(!m[k].is_null(), "model entry lacks {k}: {m}");
    }
}

#[test]
fn models_status_json_follows_the_tier() {
    let (_d, cfg) = with_config("status", "[models]\npreset = \"cpu-16g\"\n");
    let o = run(&cfg, &["models", "status", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let a = one_json(&o);
    let o = run(&cfg, &["models", "status", "--json", "--tier", "lite-4g"]);
    let b = one_json(&o);
    let needed = |v: &Value| -> Vec<String> {
        v["models"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["need"] == "required")
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert!(!needed(&a).is_empty());
    assert_ne!(
        needed(&a),
        needed(&b),
        "--tier did not change the needed models"
    );
}

#[test]
fn download_models_dry_run_is_ndjson_with_no_carriage_returns() {
    let (_d, cfg) = with_config("dl", "[models]\npreset = \"lite-4g\"\n");
    let o = run(&cfg, &["download-models", "--all", "--dry-run", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let s = stdout(&o);
    assert!(!s.contains('\r') || s.replace("\r\n", "").find('\r').is_none());
    let lines: Vec<Value> = s
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l}")))
        .collect();
    assert_eq!(lines[0]["event"], "plan", "{s}");
    assert_eq!(lines[0]["tier"], "lite-4g");
    let last = lines.last().unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["dry_run"], true);
    assert!(last["downloaded"].as_array().unwrap().is_empty());
    // progress bars only on a terminal
    assert!(!stderr(&o).contains('\r'), "progress on piped stderr");
}

#[test]
fn download_models_unknown_id_is_a_usage_error() {
    let (_d, cfg) = with_config("dlbad", "");
    assert_error(
        &run(&cfg, &["download-models", "nope", "--json"]),
        2,
        "unknown_model",
    );
}

#[test]
fn config_set_get_unset_keep_comments() {
    let (_d, cfg) = with_config(
        "cfgedit",
        "# owner comment\n[models]\npreset = \"cpu-16g\" # inline\n",
    );
    let o = run(
        &cfg,
        &["config", "set", "models.preset", "gpu-4g", "--json"],
    );
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!(one_json(&o)["changed"], true);
    let text = std::fs::read_to_string(&cfg).unwrap();
    assert!(text.contains("# owner comment"), "{text}");
    assert!(text.contains("preset = \"gpu-4g\""), "{text}");

    let v = one_json(&run(&cfg, &["config", "get", "models.preset", "--json"]));
    assert_eq!(v["value"], "gpu-4g");

    let o = run(&cfg, &["config", "set", "serve.port", "5032", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(
        std::fs::read_to_string(&cfg)
            .unwrap()
            .contains("port = 5032")
    );
    let o = run(&cfg, &["config", "unset", "serve.port", "--json"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let text = std::fs::read_to_string(&cfg).unwrap();
    assert!(
        !text.contains("[serve]"),
        "empty table left behind:\n{text}"
    );
    assert!(text.contains("# owner comment"));
}

#[test]
fn config_set_rejects_bad_values_unknown_keys_and_secrets() {
    let original = "# keep me\n[models]\npreset = \"cpu-16g\"\n";
    let (_d, cfg) = with_config("cfgbad", original);
    assert_error(
        &run(&cfg, &["config", "set", "models.preset", "turbo", "--json"]),
        2,
        "invalid_value",
    );
    let o = run(&cfg, &["config", "set", "models.nope", "1", "--json"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert_eq!(one_json(&o)["ok"], false);
    assert_error(
        &run(
            &cfg,
            &[
                "config",
                "set",
                "translate.profiles.g.api_key",
                "sk-x",
                "--json",
            ],
        ),
        2,
        "secret",
    );
    assert_eq!(
        std::fs::read_to_string(&cfg).unwrap(),
        original,
        "file changed"
    );
}

#[test]
fn config_secrets_are_hidden_and_set_by_reference() {
    let secret = "sk-hidden-test-987654321";
    let (_d, cfg) = with_config(
        "cfgsecret",
        &format!("[translate.profiles.g]\npreset = \"gemini\"\napi_key = \"{secret}\"\n"),
    );
    for args in [&["config", "get", "--json"][..], &["config", "get"][..]] {
        let o = run(&cfg, args);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert!(!stdout(&o).contains(secret), "{args:?} printed the key");
    }
    let o = run(
        &cfg,
        &["config", "set-secret", "g", "--env", "MY_KEY", "--json"],
    );
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let v = one_json(&o);
    assert_eq!(v["source"], "env");
    assert!(
        std::fs::read_to_string(&cfg)
            .unwrap()
            .contains("api_key_env = \"MY_KEY\"")
    );
    // a source is required
    let o = run(&cfg, &["config", "set-secret", "g", "--json"]);
    assert_eq!(code(&o), 2);
}

#[test]
fn config_validate_and_paths() {
    let (_d, cfg) = with_config("cfgvalid", "[models]\npreset = \"cpu-16g\"\n");
    let v = one_json(&run(&cfg, &["config", "validate", "--json"]));
    assert_eq!(v["ok"], true);
    let v = one_json(&run(&cfg, &["config", "paths", "--json"]));
    for k in ["config", "root", "models", "logs"] {
        assert!(v[k].is_string(), "paths lacks {k}: {v}");
    }
    // a broken file: config actions still run, validate reports it
    std::fs::write(&cfg, "[models]\npreset = \"turbo\"\n").unwrap();
    let o = run(&cfg, &["config", "validate", "--json"]);
    assert_ne!(code(&o), 0);
    assert_eq!(one_json(&o)["ok"], false);
    let o = run(&cfg, &["config", "set", "models.preset", "auto", "--json"]);
    assert_eq!(code(&o), 0, "set cannot fix a broken file: {}", stderr(&o));
    assert_eq!(
        one_json(&run(&cfg, &["config", "validate", "--json"]))["ok"],
        true
    );
}

#[test]
fn a_broken_config_is_a_json_error_for_other_commands() {
    let d = scratch("missing");
    let o = run(&d.join("missing.toml"), &["--json", "doctor"]);
    assert_error(&o, 1, "invalid_config");
}
