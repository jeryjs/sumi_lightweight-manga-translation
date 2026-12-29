//! Listen-address resolution shared by `sumi-server` and `sumi serve` (S1).
//!
//! Host and port resolve independently: CLI flag > environment (`HOST` / `PORT`) > config file >
//! built-in default. The caller supplies every layer (this never reads a config file) and the
//! environment is a function, so tests inject it. The environment is only consulted for a field
//! without a flag, so a stray `HOST` never breaks an explicit `--host`.

use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use anyhow::{Result, anyhow};

pub const HOST_VAR: &str = "HOST";
pub const PORT_VAR: &str = "PORT";

/// Where a resolved value came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    Flag,
    Env,
    /// config file (its path or another label)
    Config(String),
    Default,
}

impl Source {
    /// Human label for `field` (`host` / `port`): `--host`, `env HOST`, `config FILE`, `default`.
    pub fn label(&self, field: &str) -> String {
        match self {
            Source::Flag => format!("--{field}"),
            Source::Env => format!("env {}", field.to_ascii_uppercase()),
            Source::Config(p) => format!("config {p}"),
            Source::Default => "default".into(),
        }
    }
}

/// One layer of optional values (flags or a config file).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layer {
    pub host: Option<String>,
    pub port: Option<u16>,
}

/// The resolved listen address and where each part came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bind {
    pub host: String,
    pub port: u16,
    pub host_from: Source,
    pub port_from: Source,
}

impl Bind {
    /// `host:port` (IPv6 literals bracketed).
    pub fn addr(&self) -> String {
        host_port(&self.host, self.port)
    }
}

impl fmt::Display for Bind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (host: {}, port: {})",
            self.addr(),
            self.host_from.label("host"),
            self.port_from.label("port")
        )
    }
}

/// `host:port` for a listener / URL; IPv6 literals get brackets.
pub fn host_port(host: &str, port: u16) -> String {
    if host.parse::<Ipv6Addr>().is_ok() {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// The process environment, for [`resolve`]. Non-UTF-8 values come through lossy (and then fail
/// validation with a clear message).
pub fn process_env(key: &str) -> Option<String> {
    std::env::var_os(key).map(|v| v.to_string_lossy().into_owned())
}

/// A port number 0-65535 (0 = any free port).
pub fn parse_port(s: &str) -> std::result::Result<u16, String> {
    s.parse::<u16>()
        .map_err(|_| "expected a port number 0-65535 (0 = any free port)".to_string())
}

/// An IP address (`0.0.0.0`, `::`, `127.0.0.1`) or a hostname; not `host:port`, no brackets.
pub fn check_host(host: &str) -> std::result::Result<(), String> {
    if host.parse::<IpAddr>().is_ok() {
        return Ok(());
    }
    let hostname = !host.is_empty()
        && host.len() <= 253
        && host.split('.').all(|l| {
            !l.is_empty()
                && l.len() <= 63
                && l.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        });
    if hostname {
        Ok(())
    } else {
        Err(
            "expected an IP address or hostname such as 0.0.0.0, ::, 127.0.0.1 or localhost \
             (no port, no brackets)"
                .to_string(),
        )
    }
}

fn invalid(field: &str, value: &str, from: &Source, why: &str) -> anyhow::Error {
    match from {
        Source::Env => anyhow!(
            "invalid {} environment variable {value:?}: {why}",
            field.to_ascii_uppercase()
        ),
        _ => anyhow!(
            "invalid {field} {value:?} from {}: {why}",
            from.label(field)
        ),
    }
}

/// Resolve the listen address: per field, `flags` > `env` (`HOST` / `PORT`, empty = unset) >
/// `config` (label, values) > the defaults. Invalid values are errors naming their source.
pub fn resolve(
    flags: &Layer,
    env: impl Fn(&str) -> Option<String>,
    config: Option<(&str, &Layer)>,
    default_host: &str,
    default_port: u16,
) -> Result<Bind> {
    let env = |k: &str| env(k).filter(|v| !v.is_empty());
    let (host, host_from) = if let Some(h) = &flags.host {
        (h.clone(), Source::Flag)
    } else if let Some(h) = env(HOST_VAR) {
        (h, Source::Env)
    } else if let Some((p, h)) = config.and_then(|(p, c)| c.host.clone().map(|h| (p, h))) {
        (h, Source::Config(p.to_string()))
    } else {
        (default_host.to_string(), Source::Default)
    };
    check_host(&host).map_err(|e| invalid("host", &host, &host_from, &e))?;
    let (port, port_from) = if let Some(p) = flags.port {
        (p, Source::Flag)
    } else if let Some(v) = env(PORT_VAR) {
        let p = parse_port(&v).map_err(|e| invalid("port", &v, &Source::Env, &e))?;
        (p, Source::Env)
    } else if let Some((p, v)) = config.and_then(|(p, c)| c.port.map(|v| (p, v))) {
        (v, Source::Config(p.to_string()))
    } else {
        (default_port, Source::Default)
    };
    Ok(Bind {
        host,
        port,
        host_from,
        port_from,
    })
}

/// URL a client on this machine can connect to: a wildcard bind (`0.0.0.0` / `::`) maps to the
/// loopback address of the same family (Windows refuses connections to `0.0.0.0`).
pub fn connect_url(local: SocketAddr) -> String {
    let ip = match local.ip() {
        IpAddr::V4(v) if v.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v) if v.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    format!("http://{}", SocketAddr::new(ip, local.port()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| m.get(k).cloned()
    }

    fn layer(host: Option<&str>, port: Option<u16>) -> Layer {
        Layer {
            host: host.map(String::from),
            port,
        }
    }

    fn run(flags: Layer, e: &[(&str, &str)], cfg: Option<Layer>) -> Result<Bind> {
        resolve(
            &flags,
            env(e),
            cfg.as_ref().map(|c| ("srv.toml", c)),
            "0.0.0.0",
            5031,
        )
    }

    #[test]
    fn default_when_nothing_is_set() {
        let b = run(Layer::default(), &[], Some(Layer::default())).unwrap();
        assert_eq!(b.to_string(), "0.0.0.0:5031 (host: default, port: default)");
        assert_eq!(b.host_from, Source::Default);
        assert_eq!(b.port_from, Source::Default);
    }

    #[test]
    fn config_beats_default() {
        let b = run(
            Layer::default(),
            &[],
            Some(layer(Some("10.0.0.2"), Some(6000))),
        )
        .unwrap();
        assert_eq!(b.addr(), "10.0.0.2:6000");
        assert_eq!(b.host_from, Source::Config("srv.toml".into()));
        assert_eq!(
            b.to_string(),
            "10.0.0.2:6000 (host: config srv.toml, port: config srv.toml)"
        );
    }

    #[test]
    fn env_beats_config() {
        let e = [("HOST", "127.0.0.1"), ("PORT", "7000")];
        let b = run(
            Layer::default(),
            &e,
            Some(layer(Some("10.0.0.2"), Some(6000))),
        )
        .unwrap();
        assert_eq!(b.addr(), "127.0.0.1:7000");
        assert_eq!(
            b.to_string(),
            "127.0.0.1:7000 (host: env HOST, port: env PORT)"
        );
    }

    #[test]
    fn flags_beat_env() {
        let e = [("HOST", "127.0.0.1"), ("PORT", "7000")];
        let b = run(
            layer(Some("::1"), Some(0)),
            &e,
            Some(layer(Some("10.0.0.2"), Some(6000))),
        )
        .unwrap();
        assert_eq!(b.addr(), "[::1]:0");
        assert_eq!(b.to_string(), "[::1]:0 (host: --host, port: --port)");
    }

    #[test]
    fn fields_resolve_independently() {
        let b = run(
            layer(Some("127.0.0.1"), None),
            &[("PORT", "7000")],
            Some(layer(Some("10.0.0.2"), Some(6000))),
        )
        .unwrap();
        assert_eq!(
            b.to_string(),
            "127.0.0.1:7000 (host: --host, port: env PORT)"
        );
        let b = run(
            layer(None, Some(1)),
            &[],
            Some(layer(Some("10.0.0.2"), None)),
        )
        .unwrap();
        assert_eq!(
            b.to_string(),
            "10.0.0.2:1 (host: config srv.toml, port: --port)"
        );
    }

    #[test]
    fn empty_env_is_unset() {
        let b = run(Layer::default(), &[("HOST", ""), ("PORT", "")], None).unwrap();
        assert_eq!(b.addr(), "0.0.0.0:5031");
        assert_eq!(b.port_from, Source::Default);
    }

    #[test]
    fn invalid_env_port_is_a_clear_error() {
        for v in ["abc", "70000", "-1", " 80", "5031.0"] {
            let e = run(Layer::default(), &[("PORT", v)], None)
                .unwrap_err()
                .to_string();
            assert!(e.starts_with("invalid PORT environment variable"), "{e}");
            assert!(
                e.contains(&format!("{v:?}")) && e.contains("0-65535"),
                "{e}"
            );
        }
    }

    #[test]
    fn invalid_env_host_is_a_clear_error() {
        for v in ["0.0.0.0:5031", "[::]", "two words", "a..b", "http://x"] {
            let e = run(Layer::default(), &[("HOST", v)], None)
                .unwrap_err()
                .to_string();
            assert!(e.starts_with("invalid HOST environment variable"), "{e}");
            assert!(e.contains(&format!("{v:?}")), "{e}");
        }
    }

    #[test]
    fn flags_hide_invalid_env() {
        let e = [("HOST", "bad host"), ("PORT", "x")];
        let b = run(layer(Some("127.0.0.1"), Some(1)), &e, None).unwrap();
        assert_eq!(b.addr(), "127.0.0.1:1");
    }

    #[test]
    fn invalid_flag_or_config_host_names_its_source() {
        let e = run(Layer::default(), &[], Some(layer(Some("a b"), None)))
            .unwrap_err()
            .to_string();
        assert!(
            e.starts_with("invalid host \"a b\" from config srv.toml"),
            "{e}"
        );
        let e = run(layer(Some("x:1"), None), &[], None)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("invalid host \"x:1\" from --host"), "{e}");
    }

    #[test]
    fn hosts_accepted() {
        for h in [
            "0.0.0.0",
            "::",
            "127.0.0.1",
            "localhost",
            "my-box.lan",
            "sumi_server",
        ] {
            assert!(check_host(h).is_ok(), "{h}");
        }
        assert_eq!(host_port("::", 5031), "[::]:5031");
        assert_eq!(host_port("localhost", 5031), "localhost:5031");
    }

    #[test]
    fn connect_url_maps_wildcards_to_loopback() {
        let u = |s: &str| connect_url(s.parse().unwrap());
        assert_eq!(u("0.0.0.0:5031"), "http://127.0.0.1:5031");
        assert_eq!(u("[::]:5031"), "http://[::1]:5031");
        assert_eq!(u("192.168.1.5:80"), "http://192.168.1.5:80");
    }
}
