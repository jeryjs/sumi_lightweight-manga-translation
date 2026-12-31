//! One log-level setting for every sink, resolved once with a fixed precedence:
//! CLI (-q / -v / -vv) > SUMI_LOG > RUST_LOG > [log] level in sumi.toml > defaults
//! (ring and file info, stderr warn). Values use EnvFilter syntax ("info",
//! "warn,sumi_engine=debug,ort=error"); every directive must name a level, so a typo such as
//! "loud" is an error instead of a silent target filter.

use anyhow::{Result, anyhow, bail};
use tracing::level_filters::LevelFilter;
use tracing_subscriber::EnvFilter;

/// Network crates that are very chatty at debug: capped at info unless a directive names them.
const NOISY: &[&str] = &[
    "h2",
    "hyper",
    "hyper_util",
    "rustls",
    "native_tls",
    "ureq",
    "ureq_proto",
];

/// Crates that flood at trace (ORT: ~20k lines per 3-page batch): capped at debug when the level
/// is trace, unless a directive names them.
const TRACE_NOISY: &[&str] = &["ort", "ptr_hash"];

pub const DEFAULT_SINKS: &str = "info";
pub const DEFAULT_STDERR: &str = "warn";

/// The CLI verbosity flags: none, -q, -v or -vv.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verbosity {
    Quiet,
    #[default]
    Default,
    Verbose,
    Debug,
}

impl Verbosity {
    /// From a -v count and -q (-q wins; more than two -v act like -vv).
    pub fn from_flags(verbose: u8, quiet: bool) -> Self {
        match (quiet, verbose) {
            (true, _) => Self::Quiet,
            (false, 0) => Self::Default,
            (false, 1) => Self::Verbose,
            (false, _) => Self::Debug,
        }
    }

    fn directive(self) -> Option<&'static str> {
        match self {
            Self::Quiet => Some("error"),
            Self::Default => None,
            Self::Verbose => Some("info"),
            Self::Debug => Some("debug"),
        }
    }
}

/// Where the level came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Cli,
    Env(&'static str),
    Config,
    Default,
    /// changed while running (the TUI)
    Runtime,
}

/// Filter directives per sink kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LevelSpec {
    /// ring (TUI) and file
    pub sinks: String,
    /// stderr (non-TUI modes)
    pub stderr: String,
    pub source: Source,
}

impl LevelSpec {
    /// One directive for every sink.
    pub fn uniform(d: &str, source: Source) -> Result<Self> {
        validate(d)?;
        let d = d.trim().to_string();
        Ok(Self {
            sinks: d.clone(),
            stderr: d,
            source,
        })
    }

    pub fn defaults() -> Self {
        Self {
            sinks: DEFAULT_SINKS.into(),
            stderr: DEFAULT_STDERR.into(),
            source: Source::Default,
        }
    }

    /// Level of targets no directive names in the ring/file setting ("warn,ort=error" -> WARN).
    pub fn base(&self) -> LevelFilter {
        parse(&self.sinks).map_or(LevelFilter::OFF, |p| p.default)
    }

    /// The same setting with its bare level replaced by `l` (per-target directives kept), for
    /// every sink; source becomes [Source::Runtime].
    pub fn with_base(&self, l: LevelFilter) -> Self {
        let swap = |d: &str| {
            let mut parts: Vec<String> = split_top(d, ',')
                .into_iter()
                .map(str::trim)
                .filter(|p| !p.is_empty() && split_top(p, '=').len() > 1)
                .map(String::from)
                .collect();
            parts.insert(0, l.to_string().to_ascii_lowercase());
            parts.join(",")
        };
        Self {
            sinks: swap(&self.sinks),
            stderr: swap(&self.stderr),
            source: Source::Runtime,
        }
    }
}

struct Parsed {
    /// level of targets no directive names (OFF without a bare level, as in EnvFilter)
    default: LevelFilter,
    targets: Vec<(String, LevelFilter)>,
}

/// Split at sep outside [...] and {...} (span and field filters may contain commas and '=').
fn split_top(s: &str, sep: char) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0i32, 0);
    for (i, c) in s.char_indices() {
        match c {
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            c if c == sep && depth == 0 => {
                out.push(&s[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

fn level_of(s: &str) -> Option<LevelFilter> {
    s.trim().parse::<LevelFilter>().ok()
}

fn parse(d: &str) -> Result<Parsed> {
    let mut p = Parsed {
        default: LevelFilter::OFF,
        targets: Vec::new(),
    };
    let mut any = false;
    for part in split_top(d, ',').into_iter().map(str::trim) {
        if part.is_empty() {
            continue;
        }
        any = true;
        let pieces = split_top(part, '=');
        if pieces.len() == 1 {
            p.default = level_of(part).ok_or_else(|| {
                anyhow!(
                    "{part:?} is not a level (error|warn|info|debug|trace|off); a per-target level looks like {part}=debug"
                )
            })?;
            continue;
        }
        let (target, level) = part.rsplit_once('=').expect("split found '='");
        let lvl = level_of(level)
            .ok_or_else(|| anyhow!("{:?} in {part:?} is not a level", level.trim()))?;
        let name = target.split('[').next().unwrap_or("").trim().to_string();
        p.targets.push((name, lvl));
    }
    if !any {
        bail!("empty level");
    }
    EnvFilter::builder().parse(d).map_err(|e| anyhow!("{e}"))?;
    Ok(p)
}

/// Reject a value that is not a valid level setting.
pub fn validate(d: &str) -> Result<()> {
    parse(d)
        .map(|_| ())
        .map_err(|e| anyhow!("invalid log level {:?}: {e}", d.trim()))
}

/// The filter for one sink, and the most verbose level it can enable.
pub(crate) fn filter(d: &str) -> Result<(EnvFilter, LevelFilter)> {
    let p = parse(d).map_err(|e| anyhow!("invalid log level {:?}: {e}", d.trim()))?;
    let mut full = d.trim().to_string();
    if p.default > LevelFilter::INFO {
        for n in NOISY {
            if !p
                .targets
                .iter()
                .any(|(t, _)| !t.is_empty() && n.starts_with(t.as_str()))
            {
                full.push_str(&format!(",{n}=info"));
            }
        }
    }
    if p.default >= LevelFilter::TRACE {
        for n in TRACE_NOISY {
            if !p
                .targets
                .iter()
                .any(|(t, _)| !t.is_empty() && n.starts_with(t.as_str()))
            {
                full.push_str(&format!(",{n}=debug"));
            }
        }
    }
    let max = p.targets.iter().map(|t| t.1).fold(p.default, std::cmp::max);
    let f = EnvFilter::builder()
        .parse(&full)
        .map_err(|e| anyhow!("invalid log level {full:?}: {e}"))?;
    Ok((f, max))
}

/// Resolve the effective level. env reads an environment variable (injected for tests).
pub fn resolve(
    cli: Verbosity,
    env: impl Fn(&str) -> Option<String>,
    config: Option<&str>,
) -> Result<LevelSpec> {
    if let Some(d) = cli.directive() {
        return LevelSpec::uniform(d, Source::Cli);
    }
    for var in ["SUMI_LOG", "RUST_LOG"] {
        if let Some(v) = env(var).filter(|v| !v.trim().is_empty()) {
            return LevelSpec::uniform(&v, Source::Env(var)).map_err(|e| anyhow!("{var}: {e}"));
        }
    }
    if let Some(c) = config.filter(|c| !c.trim().is_empty()) {
        return LevelSpec::uniform(c, Source::Config).map_err(|e| anyhow!("[log] level: {e}"));
    }
    Ok(LevelSpec::defaults())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            vars.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn flags_map_to_four_settings() {
        assert_eq!(Verbosity::from_flags(0, false), Verbosity::Default);
        assert_eq!(Verbosity::from_flags(1, false), Verbosity::Verbose);
        assert_eq!(Verbosity::from_flags(2, false), Verbosity::Debug);
        assert_eq!(Verbosity::from_flags(5, false), Verbosity::Debug);
        assert_eq!(Verbosity::from_flags(2, true), Verbosity::Quiet);
    }

    #[test]
    fn precedence_cli_env_config_default() {
        let all = [("SUMI_LOG", "debug"), ("RUST_LOG", "trace")];
        let s = resolve(Verbosity::Quiet, env(&all), Some("info")).unwrap();
        assert_eq!(
            (s.sinks.as_str(), s.stderr.as_str(), s.source),
            ("error", "error", Source::Cli)
        );
        let s = resolve(Verbosity::Verbose, env(&all), None).unwrap();
        assert_eq!((s.stderr.as_str(), s.source), ("info", Source::Cli));
        let s = resolve(Verbosity::Default, env(&all), Some("info")).unwrap();
        assert_eq!(
            (s.sinks.as_str(), s.source),
            ("debug", Source::Env("SUMI_LOG"))
        );
        let s = resolve(
            Verbosity::Default,
            env(&[("RUST_LOG", "sumi_engine=debug,ort=warn")]),
            Some("info"),
        )
        .unwrap();
        assert_eq!(
            (s.stderr.as_str(), s.source),
            ("sumi_engine=debug,ort=warn", Source::Env("RUST_LOG"))
        );
        let s = resolve(
            Verbosity::Default,
            env(&[("SUMI_LOG", "  ")]),
            Some("trace"),
        )
        .unwrap();
        assert_eq!((s.sinks.as_str(), s.source), ("trace", Source::Config));
        assert_eq!(
            resolve(Verbosity::Default, env(&[]), None).unwrap(),
            LevelSpec::defaults()
        );
    }

    #[test]
    fn invalid_values_are_errors_naming_their_source() {
        let e = resolve(Verbosity::Default, env(&[("SUMI_LOG", "loud")]), None).unwrap_err();
        assert!(format!("{e:#}").starts_with("SUMI_LOG"), "{e:#}");
        let e = resolve(Verbosity::Default, env(&[]), Some("x=nope")).unwrap_err();
        assert!(format!("{e:#}").contains("[log] level"), "{e:#}");
        assert!(validate(",").is_err());
        assert!(validate("warn,[job{id=a}]=debug").is_ok());
        assert!(validate("OFF").is_ok());
    }

    #[test]
    fn base_level_swaps_and_keeps_target_directives() {
        let s =
            LevelSpec::uniform("warn,sumi_engine=debug,[job{id=a}]=trace", Source::Config).unwrap();
        assert_eq!(s.base(), LevelFilter::WARN);
        let d = s.with_base(LevelFilter::DEBUG);
        assert_eq!(d.sinks, "debug,sumi_engine=debug,[job{id=a}]=trace");
        assert_eq!(d.source, Source::Runtime);
        assert_eq!(d.base(), LevelFilter::DEBUG);
        validate(&d.sinks).unwrap();
        // no bare level before (OFF for other targets): one is added
        let t = LevelSpec::uniform("ort=error", Source::Cli).unwrap();
        assert_eq!(t.base(), LevelFilter::OFF);
        assert_eq!(t.with_base(LevelFilter::INFO).sinks, "info,ort=error");
        assert_eq!(
            LevelSpec::defaults().with_base(LevelFilter::ERROR).stderr,
            "error"
        );
    }

    #[test]
    fn filter_reports_max_level_and_caps_noisy_crates_only_when_verbose() {
        assert_eq!(
            filter("warn,sumi_engine=debug").unwrap().1,
            LevelFilter::DEBUG
        );
        assert_eq!(filter("sumi_engine=info").unwrap().1, LevelFilter::INFO);
        assert_eq!(filter("error").unwrap().1, LevelFilter::ERROR);
        let (f, _) = filter("debug").unwrap();
        assert!(f.to_string().contains("hyper=info"), "{f}");
        let (f, _) = filter("debug,hyper=trace").unwrap();
        assert!(!f.to_string().contains("hyper=info"), "{f}");
        let (f, _) = filter("info").unwrap();
        assert!(!f.to_string().contains("hyper"), "{f}");
        // ort / ptr_hash capped at debug only at trace, and not when named
        let (f, _) = filter("trace").unwrap();
        assert!(f.to_string().contains("ort=debug"), "{f}");
        assert!(f.to_string().contains("ptr_hash=debug"), "{f}");
        let (f, _) = filter("debug").unwrap();
        assert!(!f.to_string().contains("ort="), "{f}");
        let (f, _) = filter("trace,ort=trace").unwrap();
        assert!(!f.to_string().contains("ort=debug"), "{f}");
    }
}
