//! Translator API keys in the OS keyring (D40/U6): Windows Credential Manager, macOS Keychain,
//! the Secret Service on Linux. sumi.toml stores only a reference, `keyring:sumi/<profile>`
//! (service `sumi`, user `<profile>`); `sumi serve`, batch runs and the TUI resolve it here.

use anyhow::{Context, Result, bail};

pub const SERVICE: &str = "sumi";
const PREFIX: &str = "keyring:";

/// The reference stored in sumi.toml for a profile's key.
pub fn reference(profile: &str) -> String {
    format!("{PREFIX}{SERVICE}/{profile}")
}

/// (service, user) of a `keyring:<service>/<user>` reference.
pub fn parse(r: &str) -> Result<(&str, &str)> {
    let Some(rest) = r.strip_prefix(PREFIX) else {
        bail!("api_key_ref {r:?} must look like keyring:sumi/<profile>");
    };
    match rest.split_once('/') {
        Some((s, u)) if !s.is_empty() && !u.is_empty() => Ok((s, u)),
        _ => bail!("api_key_ref {r:?} must look like keyring:sumi/<profile>"),
    }
}

/// Where to go when the OS keyring cannot be used (headless Linux without a Secret Service).
pub const NO_KEYRING_HINT: &str = "no usable OS keyring (on Linux a Secret Service such as \
     gnome-keyring or KeePassXC must run in a D-Bus session): keep the key in an environment variable \
     instead, `sumi config set-secret PROFILE --env VAR` (or the Env var source in the TUI)";

/// Longest wait for the keyring service: a bus without a Secret Service (or a hung one) fails
/// with the hint instead of blocking the caller.
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(20);

/// Linux: a Secret Service is reached over the D-Bus session bus; without one, fail at once.
fn session_bus_present() -> bool {
    if !cfg!(all(unix, not(target_os = "macos"))) {
        return true;
    }
    std::env::var_os("DBUS_SESSION_BUS_ADDRESS").is_some_and(|v| !v.is_empty())
        || std::env::var_os("XDG_RUNTIME_DIR")
            .is_some_and(|d| std::path::Path::new(&d).join("bus").exists())
}

/// Run one keyring operation on a thread, bounded by [TIMEOUT]; platform/access failures get
/// [NO_KEYRING_HINT]. `NoEntry` is passed through for the caller.
fn with_entry<T: Send + 'static>(
    r: &str,
    what: &str,
    op: impl FnOnce(keyring::Entry) -> keyring::Result<T> + Send + 'static,
) -> Result<keyring::Result<T>> {
    let (s, u) = parse(r)?;
    if !session_bus_present() {
        bail!("{what} {r}: no D-Bus session bus; {NO_KEYRING_HINT}");
    }
    let (s, u) = (s.to_string(), u.to_string());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("sumi-keyring".into())
        .spawn(move || {
            let out = keyring::Entry::new(&s, &u).and_then(op);
            let _ = tx.send(out);
        })
        .context("starting the keyring thread")?;
    let out = rx.recv_timeout(TIMEOUT).map_err(|_| {
        anyhow::anyhow!(
            "{what} {r}: the OS keyring did not answer in {}s; {NO_KEYRING_HINT}",
            TIMEOUT.as_secs()
        )
    })?;
    match out {
        Err(e @ (keyring::Error::PlatformFailure(_) | keyring::Error::NoStorageAccess(_))) => {
            Err(anyhow::Error::new(e).context(format!("{what} {r}; {NO_KEYRING_HINT}")))
        }
        o => Ok(o),
    }
}

/// The secret behind a reference; Ok(None) when no entry exists.
pub fn get(r: &str) -> Result<Option<String>> {
    match with_entry(r, "reading", |e| e.get_password())? {
        Ok(k) => Ok(Some(k)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {r} from the OS keyring")),
    }
}

/// Store a secret under a reference (replaces an existing one).
pub fn set(r: &str, secret: &str) -> Result<()> {
    let secret = secret.to_string();
    with_entry(r, "writing", move |e| e.set_password(&secret))?
        .with_context(|| format!("writing {r} to the OS keyring"))
}

/// Remove a reference's secret (absent is fine).
pub fn delete(r: &str) -> Result<()> {
    match with_entry(r, "deleting", |e| e.delete_credential())? {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(e).with_context(|| format!("deleting {r} from the OS keyring")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn references_round_trip() {
        assert_eq!(reference("gemini"), "keyring:sumi/gemini");
        assert_eq!(parse("keyring:sumi/gemini").unwrap(), ("sumi", "gemini"));
        assert!(parse("sumi/gemini").is_err());
        assert!(parse("keyring:sumi/").is_err());
    }

    #[test]
    fn hint_points_to_env() {
        assert!(NO_KEYRING_HINT.contains("--env"));
    }
}
