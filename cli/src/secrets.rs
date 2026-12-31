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

fn entry(r: &str) -> Result<keyring::Entry> {
    let (s, u) = parse(r)?;
    keyring::Entry::new(s, u).with_context(|| format!("opening the OS keyring entry {r}"))
}

/// The secret behind a reference; Ok(None) when no entry exists.
pub fn get(r: &str) -> Result<Option<String>> {
    match entry(r)?.get_password() {
        Ok(k) => Ok(Some(k)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {r} from the OS keyring")),
    }
}

/// Store a secret under a reference (replaces an existing one).
pub fn set(r: &str, secret: &str) -> Result<()> {
    entry(r)?
        .set_password(secret)
        .with_context(|| format!("writing {r} to the OS keyring"))
}

/// Remove a reference's secret (absent is fine).
pub fn delete(r: &str) -> Result<()> {
    match entry(r)?.delete_credential() {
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
}
