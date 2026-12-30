//! The record every sink receives, built once per event, and job attribution.

use std::fmt;
use std::sync::Arc;
use std::time::SystemTime;

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::Context;
use tracing_subscriber::registry::LookupSpan;

use crate::JOB_SPAN;

/// Job id taken from the id field of the innermost "job" span.
pub type JobKey = Arc<str>;

#[derive(Debug, Clone)]
pub struct LogRecord {
    /// 1-based, strictly increasing within a [crate::Ring]; 0 outside one.
    pub seq: u64,
    pub time: SystemTime,
    pub level: Level,
    pub target: String,
    pub message: String,
    pub fields: Vec<(String, String)>,
    pub job: Option<JobKey>,
}

impl LogRecord {
    pub fn new(level: Level, target: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            seq: 0,
            time: SystemTime::now(),
            level,
            target: target.into(),
            message: message.into(),
            fields: Vec::new(),
            job: None,
        }
    }

    pub fn field(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Span extension holding a job span's key.
struct JobTag(JobKey);

#[derive(Default)]
struct IdField(Option<String>);

impl Visit for IdField {
    fn record_str(&mut self, f: &Field, v: &str) {
        if f.name() == "id" {
            self.0 = Some(v.to_string());
        }
    }
    fn record_u64(&mut self, f: &Field, v: u64) {
        if f.name() == "id" {
            self.0 = Some(v.to_string());
        }
    }
    fn record_debug(&mut self, f: &Field, v: &dyn fmt::Debug) {
        if f.name() == "id" {
            self.0 = Some(format!("{v:?}"));
        }
    }
}

fn tag<S>(id: &Id, key: Option<String>, ctx: &Context<'_, S>)
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    let (Some(key), Some(span)) = (key, ctx.span(id)) else {
        return;
    };
    // extensions are shared by every sink; the first one to see the span tags it
    if span.extensions().get::<JobTag>().is_none() {
        span.extensions_mut().insert(JobTag(key.into()));
    }
}

/// Tag a new "job" span with its id (sinks call this from on_new_span).
pub(crate) fn on_new_span<S>(attrs: &Attributes<'_>, id: &Id, ctx: &Context<'_, S>)
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    if attrs.metadata().name() != JOB_SPAN {
        return;
    }
    let mut v = IdField::default();
    attrs.record(&mut v);
    tag(id, v.0, ctx);
}

/// Tag a "job" span whose id is recorded after creation.
pub(crate) fn on_record<S>(id: &Id, values: &Record<'_>, ctx: &Context<'_, S>)
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    if ctx.span(id).is_none_or(|s| s.name() != JOB_SPAN) {
        return;
    }
    let mut v = IdField::default();
    values.record(&mut v);
    tag(id, v.0, ctx);
}

#[derive(Default)]
struct Fields {
    message: String,
    fields: Vec<(String, String)>,
    log_target: Option<String>,
}

impl Fields {
    fn put(&mut self, name: &str, v: String) {
        match name {
            "message" => self.message = v,
            // records bridged from the log crate
            "log.target" => self.log_target = Some(v),
            "log.module_path" | "log.file" | "log.line" => {}
            _ => self.fields.push((name.to_string(), v)),
        }
    }
}

impl Visit for Fields {
    fn record_str(&mut self, f: &Field, v: &str) {
        self.put(f.name(), v.to_string());
    }
    fn record_debug(&mut self, f: &Field, v: &dyn fmt::Debug) {
        self.put(f.name(), format!("{v:?}"));
    }
}

/// The record of an event, attributed to its innermost job span.
pub(crate) fn build<S>(event: &Event<'_>, ctx: &Context<'_, S>) -> LogRecord
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    let meta = event.metadata();
    let mut f = Fields::default();
    event.record(&mut f);
    let job = ctx.event_scope(event).and_then(|scope| {
        scope
            .into_iter()
            .find_map(|s| s.extensions().get::<JobTag>().map(|t| t.0.clone()))
    });
    let mut rec = LogRecord::new(
        *meta.level(),
        f.log_target.unwrap_or_else(|| meta.target().to_string()),
        f.message,
    );
    rec.fields = f.fields;
    rec.job = job;
    rec
}
