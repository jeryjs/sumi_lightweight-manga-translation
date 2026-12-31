//! `sumi config get|set|unset|validate|paths|set-secret` (D46): sumi.toml without the TUI.
//! Every write goes through [`crate::config::edit_file`] (the same locked, atomic, schema-checked
//! toml_edit writer the negotiated call shapes use), so comments and formatting survive.
//! Secrets never pass through `set` and are never printed: `get` shows `<hidden>` for them.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{Value, json};

use super::{coded, emit, exit, usage};
use crate::config::{self, Config};

/// Keys holding a secret: refused by `set`, hidden by `get`.
const SECRET_KEYS: &[&str] = &["api_key", "hf_token"];
const HIDDEN: &str = "<hidden>";

/// Output of a command: one JSON object (`--json`) or text lines.
fn out(json: bool, v: Value, text: impl FnOnce() -> String) {
    if json {
        emit(&v);
    } else {
        println!("{}", text());
    }
}

fn split_key(key: &str) -> Result<Vec<&str>> {
    let parts: Vec<&str> = key.split('.').collect();
    if key.is_empty() || parts.iter().any(|p| p.is_empty()) {
        return Err(usage(format!(
            "bad key {key:?}: use dotted names like models.preset or translate.profiles.NAME.model"
        )));
    }
    Ok(parts)
}

/// The file as written (must parse and validate); defaults when it does not exist.
fn load(path: &Path) -> Result<Config> {
    if !path.is_file() {
        return Ok(Config::default());
    }
    Config::load(path).map_err(|e| coded(exit::ERROR, "invalid_config", format!("{e:#}")))
}

/// `v` as TOML text (nulls = unset values dropped; TOML has no null).
fn toml_text(v: &Value) -> String {
    fn strip(v: &mut Value) {
        match v {
            Value::Object(m) => {
                m.retain(|_, x| !x.is_null());
                m.values_mut().for_each(strip);
            }
            Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = v.clone();
    strip(&mut v);
    toml::to_string_pretty(&v)
        .map(|s| s.trim_end().to_string())
        .unwrap_or_else(|_| v.to_string())
}

/// Settings as JSON with every secret replaced by `<hidden>`.
fn redacted(cfg: &Config) -> Result<Value> {
    fn walk(v: &mut Value) {
        match v {
            Value::Object(m) => {
                for (k, x) in m.iter_mut() {
                    if SECRET_KEYS.contains(&k.as_str())
                        && x.as_str().is_some_and(|s| !s.is_empty())
                    {
                        *x = Value::String(HIDDEN.into());
                    } else {
                        walk(x);
                    }
                }
            }
            Value::Array(a) => a.iter_mut().for_each(walk),
            _ => {}
        }
    }
    let mut v = serde_json::to_value(cfg).context("serialising config")?;
    walk(&mut v);
    Ok(v)
}

/// Is `key` part of the schema? Probed with the real parser: a document setting it to a string
/// fails with "unknown field" only when the key does not exist.
fn known_key(parts: &[&str]) -> bool {
    let mut doc = toml_edit::DocumentMut::new();
    if set_in(&mut doc, parts, toml_edit::value("x")).is_err() {
        return false;
    }
    match Config::parse(&doc.to_string()) {
        Ok(_) => true,
        Err(e) => !format!("{e:#}").contains("unknown field"),
    }
}

fn unknown_key(key: &str) -> anyhow::Error {
    coded(
        exit::USAGE,
        "unknown_key",
        format!("unknown config key {key:?} (sumi config get --json lists the settings)"),
    )
}

/// Put `item` at `parts` in `doc`, creating tables on the way.
fn set_in(doc: &mut toml_edit::DocumentMut, parts: &[&str], item: toml_edit::Item) -> Result<()> {
    let (last, parents) = parts.split_last().expect("key has parts");
    let mut table = doc.as_table_mut() as &mut dyn toml_edit::TableLike;
    for (i, p) in parents.iter().enumerate() {
        let entry = table.entry(p).or_insert_with(|| {
            let mut t = toml_edit::Table::new();
            t.set_implicit(true);
            toml_edit::Item::Table(t)
        });
        table = entry
            .as_table_like_mut()
            .ok_or_else(|| usage(format!("{} is a value, not a table", parts[..=i].join("."))))?;
    }
    // keep the replaced value's comments and spacing (`preset = "x" # note`)
    let mut item = item;
    if let (Some(old), Some(new)) = (
        table.get(last).and_then(|i| i.as_value()),
        item.as_value_mut(),
    ) {
        *new.decor_mut() = old.decor().clone();
    }
    table.insert(last, item);
    Ok(())
}

/// Remove `parts` from `doc`; false = it was not there.
fn remove_in(doc: &mut toml_edit::DocumentMut, parts: &[&str]) -> bool {
    remove_from(doc.as_table_mut(), parts)
}

/// Remove `parts` under `table`; a parent table left without keys goes too (no empty `[serve]`).
fn remove_from(table: &mut dyn toml_edit::TableLike, parts: &[&str]) -> bool {
    match parts {
        [] => false,
        [last] => table.remove(last).is_some(),
        [p, rest @ ..] => {
            let Some(t) = table.get_mut(p).and_then(|i| i.as_table_like_mut()) else {
                return false;
            };
            let removed = remove_from(t, rest);
            if removed && t.is_empty() {
                table.remove(p);
            }
            removed
        }
    }
}

/// VALUE as a TOML literal (5031, true, 0.5, "text", [..]); anything that is not one is a string.
fn literal(value: &str) -> toml_edit::Value {
    value
        .parse::<toml_edit::Value>()
        .unwrap_or_else(|_| toml_edit::Value::from(value))
}

/// `sumi config get [KEY]`: the effective settings (file values over defaults), secrets hidden.
pub fn get(path: &Path, key: Option<&str>, json: bool) -> Result<()> {
    let cfg = load(path)?;
    let all = redacted(&cfg)?;
    let Some(key) = key else {
        let text = toml_text(&all);
        out(
            json,
            json!({"ok": true, "path": path, "exists": path.is_file(), "config": all}),
            || text,
        );
        return Ok(());
    };
    let parts = split_key(key)?;
    let found = parts.iter().try_fold(&all, |v, p| v.get(p));
    let value = match found {
        Some(v) => v.clone(),
        None if known_key(&parts) => Value::Null,
        None => return Err(unknown_key(key)),
    };
    let set = !value.is_null();
    out(
        json,
        json!({"ok": true, "key": key, "value": value, "set": set}),
        || match &value {
            Value::Null => String::new(),
            Value::String(s) => s.clone(),
            Value::Object(_) => toml_text(&value),
            v => v.to_string(),
        },
    );
    Ok(())
}

/// `sumi config set KEY VALUE`.
pub fn set(path: &Path, key: &str, value: &str, string: bool, json: bool) -> Result<()> {
    let parts = split_key(key)?;
    let leaf = *parts.last().expect("key has parts");
    if SECRET_KEYS.contains(&leaf) {
        return Err(coded(
            exit::USAGE,
            "secret",
            if leaf == "hf_token" {
                "paths.hf_token is a secret: set the HF_TOKEN environment variable instead".into()
            } else {
                format!(
                    "{key} is a secret: use `sumi config set-secret PROFILE --keyring` (value from \
                     stdin) or `--env VAR`"
                )
            },
        ));
    }
    if !known_key(&parts) {
        return Err(unknown_key(key));
    }
    let typed = if string {
        toml_edit::Value::from(value)
    } else {
        literal(value)
    };
    let write = |v: toml_edit::Value| {
        config::edit_file(path, |doc| {
            set_in(doc, &parts, toml_edit::Item::Value(v))?;
            Ok(true)
        })
    };
    // a literal the schema does not take there (model = 123) is retried as the string it was
    // typed as; the first error is the one reported when both fail
    let changed = match write(typed.clone()) {
        Ok(c) => Ok(c),
        Err(e) if !typed.is_str() => write(toml_edit::Value::from(value)).map_err(|_| e),
        Err(e) => Err(e),
    }
    .map_err(|e| invalid(key, e))?;
    report_change(path, key, changed, json);
    Ok(())
}

/// A write the schema rejected (exit 2: the given value is the problem).
fn invalid(key: &str, e: anyhow::Error) -> anyhow::Error {
    if super::classify(&e).0 != exit::ERROR {
        return e;
    }
    let io = e
        .chain()
        .any(|c| c.downcast_ref::<std::io::Error>().is_some());
    if io {
        return e;
    }
    coded(exit::USAGE, "invalid_value", format!("{key}: {e:#}"))
}

fn report_change(path: &Path, key: &str, changed: bool, json: bool) {
    out(
        json,
        json!({"ok": true, "key": key, "changed": changed, "path": path}),
        || {
            if changed {
                format!("{key} updated in {}", path.display())
            } else {
                format!("{key}: no change")
            }
        },
    );
}

/// `sumi config unset KEY`: back to the default (removes the key or table).
pub fn unset(path: &Path, key: &str, json: bool) -> Result<()> {
    let parts = split_key(key)?;
    if !known_key(&parts) {
        return Err(unknown_key(key));
    }
    let changed = if path.is_file() {
        config::edit_file(path, |doc| Ok(remove_in(doc, &parts))).map_err(|e| invalid(key, e))?
    } else {
        false
    };
    report_change(path, key, changed, json);
    Ok(())
}

/// `sumi config validate`: the file parses and passes the schema checks.
pub fn validate(path: &Path, json: bool) -> Result<()> {
    load(path)?;
    let exists = path.is_file();
    out(
        json,
        json!({"ok": true, "path": path, "exists": exists}),
        || {
            if exists {
                format!("{}: valid", path.display())
            } else {
                format!("{}: not found (defaults apply)", path.display())
            }
        },
    );
    Ok(())
}

/// `sumi config paths`: where everything lives.
pub fn paths(path: &Path, json: bool) -> Result<()> {
    let ort = sumi_runtime::runtime::ort_dll_path();
    let rows: Vec<(&str, Value)> = vec![
        ("config", json!(path)),
        ("config_exists", json!(path.is_file())),
        ("root", json!(config::project_root())),
        ("models", json!(config::models_dir())),
        ("logs", json!(config::log_dir())),
        ("ort", json!(ort)),
        ("outputs", json!(crate::engine::default_out_dir())),
    ];
    let text = rows
        .iter()
        .map(|(k, v)| {
            let v = v.as_str().map_or_else(|| v.to_string(), str::to_string);
            format!("{k:<14} {v}")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut obj = serde_json::Map::new();
    obj.insert("ok".into(), json!(true));
    for (k, v) in rows {
        obj.insert(k.into(), v);
    }
    out(json, Value::Object(obj), || text);
    Ok(())
}

/// Where `set-secret` puts a profile's key.
pub enum SecretTarget {
    /// the OS keyring; the value is read from stdin
    Keyring,
    /// an environment variable name (the value stays in the environment)
    Env(String),
}

/// `sumi config set-secret PROFILE --keyring|--env VAR`: the profile's key source becomes the
/// keyring reference or the env var name; the other sources are removed. The secret itself is
/// read from stdin (no echo on a terminal) and never printed or written to sumi.toml.
pub fn set_secret(path: &Path, profile: &str, target: SecretTarget, json: bool) -> Result<()> {
    let cfg = load(path)?;
    if !cfg.translate.profiles.contains_key(profile) {
        return Err(coded(
            exit::USAGE,
            "unknown_profile",
            format!(
                "no [translate.profiles.{profile}] in {}; create it first, e.g. sumi config set \
                 translate.profiles.{profile}.preset gemini",
                path.display()
            ),
        ));
    }
    let (field, value, source) = match &target {
        SecretTarget::Env(var) => {
            let ok = var
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                && var.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if !ok {
                return Err(usage(format!(
                    "--env {var:?}: not an environment variable name"
                )));
            }
            ("api_key_env", var.clone(), "env")
        }
        SecretTarget::Keyring => {
            let secret = read_secret()?;
            let r = crate::secrets::reference(profile);
            crate::secrets::set(&r, &secret)?;
            ("api_key_ref", r, "keyring")
        }
    };
    let changed = config::edit_file(path, |doc| {
        for k in ["api_key_ref", "api_key_env", "api_key"] {
            remove_in(doc, &["translate", "profiles", profile, k]);
        }
        set_in(
            doc,
            &["translate", "profiles", profile, field],
            toml_edit::value(value.as_str()),
        )?;
        Ok(true)
    })?;
    out(
        json,
        json!({"ok": true, "profile": profile, "source": source, field: value, "changed": changed, "path": path}),
        || format!("translate.profiles.{profile}: key from {source} ({field} = {value})"),
    );
    Ok(())
}

/// One secret line from stdin: piped (agents) or typed on a terminal without echo.
fn read_secret() -> Result<String> {
    use std::io::{IsTerminal, Read};
    let s = if std::io::stdin().is_terminal() {
        eprint!("secret (input hidden, Enter to finish): ");
        let s = read_hidden()?;
        eprintln!();
        s
    } else {
        let mut s = String::new();
        std::io::stdin()
            .read_to_string(&mut s)
            .context("reading the secret from stdin")?;
        s
    };
    let s = s.trim().to_string();
    if s.is_empty() || s.contains(['\n', '\r']) {
        return Err(usage(
            "no secret on stdin: pipe exactly one line, e.g. `printf %s \"$KEY\" | sumi config set-secret NAME --keyring`",
        ));
    }
    Ok(s)
}

/// Read a line in raw mode so nothing is echoed.
fn read_hidden() -> Result<String> {
    use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers, read};
    crossterm::terminal::enable_raw_mode().context("terminal raw mode")?;
    let mut s = String::new();
    let r = loop {
        match read() {
            Ok(Event::Key(k)) if k.kind != KeyEventKind::Release => match k.code {
                KeyCode::Enter => break Ok(()),
                KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                    break Err(usage("cancelled"));
                }
                KeyCode::Char(c) => s.push(c),
                KeyCode::Backspace => {
                    s.pop();
                }
                _ => {}
            },
            Ok(Event::Paste(p)) => s.push_str(&p),
            Ok(_) => {}
            Err(e) => break Err(anyhow::Error::new(e).context("reading the terminal")),
        }
    };
    let _ = crossterm::terminal::disable_raw_mode();
    r.map(|()| s)
}

/// The config file a `sumi config` subcommand works on.
pub fn target(explicit: Option<&Path>) -> PathBuf {
    config::config_path(explicit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(text: &str) -> toml_edit::DocumentMut {
        text.parse().unwrap()
    }

    #[test]
    fn keys_are_checked_against_the_schema() {
        assert!(known_key(&["models", "preset"]));
        assert!(known_key(&["log", "level"]));
        assert!(known_key(&["translate", "profiles", "gem", "model"]));
        assert!(known_key(&["serve", "port"]));
        assert!(!known_key(&["models", "presets"]));
        assert!(!known_key(&["nope"]));
        assert!(!known_key(&["translate", "profiles", "gem", "colour"]));
    }

    #[test]
    fn set_in_keeps_comments_and_creates_tables() {
        let mut d = doc("# mine\n[models]\npreset = \"auto\" # inline\n");
        set_in(&mut d, &["models", "preset"], toml_edit::value("gpu-4g")).unwrap();
        set_in(
            &mut d,
            &["translate", "profiles", "g", "model"],
            toml_edit::value("m"),
        )
        .unwrap();
        let s = d.to_string();
        assert!(
            s.starts_with("# mine\n[models]\npreset = \"gpu-4g\" # inline\n"),
            "{s}"
        );
        assert!(s.contains("[translate.profiles.g]\nmodel = \"m\""), "{s}");
        assert!(!s.contains("[translate]\n"), "parents stay implicit: {s}");
        assert!(remove_in(&mut d, &["models", "preset"]));
        assert!(!remove_in(&mut d, &["models", "preset"]));
        assert!(!remove_in(&mut d, &["paths", "root"]));
    }

    #[test]
    fn literals_and_strings() {
        assert_eq!(literal("5031").as_integer(), Some(5031));
        assert_eq!(literal("true").as_bool(), Some(true));
        assert_eq!(literal("gpu-8g").as_str(), Some("gpu-8g"));
        assert_eq!(literal("\"x y\"").as_str(), Some("x y"));
        assert_eq!(literal("http://h/v1").as_str(), Some("http://h/v1"));
    }

    #[test]
    fn secrets_are_hidden() {
        let c = Config::parse(
            "[paths]\nhf_token = \"hf_x\"\n[translate.profiles.p]\npreset = \"custom\"\nbase_url = \"u\"\nmodel = \"m\"\napi_key = \"sk-1\"\n",
        )
        .unwrap();
        let v = redacted(&c).unwrap();
        let s = v.to_string();
        assert!(!s.contains("sk-1") && !s.contains("hf_x"), "{s}");
        assert_eq!(v["translate"]["profiles"]["p"]["api_key"], HIDDEN);
        assert_eq!(v["paths"]["hf_token"], HIDDEN);
    }
}
