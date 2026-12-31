//! Line sinks (file, stderr) and their formatter.
//!
//! [Format] turns a record into text; [Plain] is the built-in one. A themed console formatter
//! for sumi serve implements [Format] and is passed in [crate::Mode::Stderr]; nothing else changes.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

use crate::file::Rotating;
use crate::record::{self, LogRecord};

/// Turns one record into output text (one or more complete lines ending in a newline).
pub trait Format: Send + Sync + 'static {
    fn format(&self, rec: &LogRecord, out: &mut String);
}

/// LEVEL [job] target: message key=value; multi-line values follow on indented lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plain {
    /// UTC timestamp first (the file; pm2/journald add their own on stderr)
    pub time: bool,
    pub target: bool,
}

impl Plain {
    pub const STDERR: Plain = Plain {
        time: false,
        target: false,
    };
    pub const FILE: Plain = Plain {
        time: true,
        target: true,
    };
}

pub(crate) fn needs_quotes(v: &str) -> bool {
    v.is_empty() || v.chars().any(|c| c.is_whitespace() || c == '"' || c == '=')
}

impl Format for Plain {
    fn format(&self, r: &LogRecord, out: &mut String) {
        if crate::console::is_art(r) {
            return;
        }
        if self.time {
            out.push_str(&rfc3339(r.time));
            out.push(' ');
        }
        let _ = write!(out, "{:<5} ", r.level.as_str());
        if let Some(j) = &r.job {
            let _ = write!(out, "[{j}] ");
        }
        if self.target {
            let _ = write!(out, "{}: ", r.target);
        }
        let mut msg = r.message.lines();
        out.push_str(msg.next().unwrap_or(""));
        let mut blocks: Vec<(&str, &str)> = Vec::new();
        for (k, v) in &r.fields {
            if v.contains('\n') {
                blocks.push((k, v));
            } else if needs_quotes(v) {
                let _ = write!(out, " {k}={v:?}");
            } else {
                let _ = write!(out, " {k}={v}");
            }
        }
        out.push('\n');
        for line in msg {
            let _ = writeln!(out, "    {line}");
        }
        for (k, v) in blocks {
            let _ = writeln!(out, "  {k}:");
            for line in v.lines() {
                let _ = writeln!(out, "    {line}");
            }
        }
    }
}

/// 2026-12-30T19:20:44.123Z
pub(crate) fn rfc3339(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, dd) = civil(days);
    format!(
        "{y:04}-{m:02}-{dd:02}T{:02}:{:02}:{:02}.{:03}Z",
        sod / 3600,
        sod % 3600 / 60,
        sod % 60,
        d.subsec_millis()
    )
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian.
fn civil(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// Where formatted lines go.
pub(crate) trait Out: Send + Sync + 'static {
    fn write(&self, text: &str);
}

pub(crate) struct Stderr;

impl Out for Stderr {
    fn write(&self, text: &str) {
        let _ = std::io::stderr().lock().write_all(text.as_bytes());
    }
}

pub(crate) struct FileOut(pub Mutex<Rotating>);

impl Out for FileOut {
    fn write(&self, text: &str) {
        let mut f = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = f.write_all(text.as_bytes());
    }
}

/// A layer writing every event it receives through a [Format].
pub(crate) struct LineLayer<O> {
    pub out: O,
    pub format: Box<dyn Format>,
    /// fatal panics are printed by the default panic hook; skip them here (stderr)
    pub skip_fatal_panics: bool,
}

impl<S, O> Layer<S> for LineLayer<O>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    O: Out,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        record::on_new_span(attrs, id, &ctx);
    }
    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        record::on_record(id, values, &ctx);
    }
    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        let rec = record::build(event, &ctx);
        if self.skip_fatal_panics
            && rec.target == crate::panic::TARGET
            && rec.field("recoverable") == Some("false")
        {
            return;
        }
        let mut s = String::with_capacity(128);
        self.format.format(&rec, &mut s);
        self.out.write(&s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tracing::Level;

    #[test]
    fn timestamps_are_utc_rfc3339() {
        assert_eq!(rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        let t = UNIX_EPOCH + Duration::from_millis(951_868_800_250);
        assert_eq!(rfc3339(t), "2000-03-01T00:00:00.250Z");
        let t = UNIX_EPOCH + Duration::from_secs(1_798_761_599);
        assert_eq!(rfc3339(t), "2026-12-31T23:59:59.000Z");
    }

    #[test]
    fn plain_is_line_oriented() {
        let mut r = LogRecord::new(Level::WARN, "sumi_engine::pipeline", "translation failed");
        r.job = Some("ab12".into());
        r.fields = vec![
            ("stage".into(), "translate".into()),
            ("error".into(), "HTTP 500: busy now".into()),
            ("backtrace".into(), "0: a\n1: b".into()),
        ];
        let mut s = String::new();
        Plain::STDERR.format(&r, &mut s);
        assert_eq!(
            s,
            "WARN  [ab12] translation failed stage=translate error=\"HTTP 500: busy now\"\n  backtrace:\n    0: a\n    1: b\n"
        );
        let mut s = String::new();
        Plain::FILE.format(&LogRecord::new(Level::INFO, "t", "a\nb"), &mut s);
        assert!(s.ends_with("Z INFO  t: a\n    b\n"), "{s}");
    }
}
