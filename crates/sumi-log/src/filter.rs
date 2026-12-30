//! Per-sink filter: a reloadable EnvFilter that always lets "job" spans through, so events keep
//! their job attribution whatever the level (an error inside an info-level job span at -q).

use tracing::level_filters::LevelFilter;
use tracing::span::{Attributes, Id, Record};
use tracing::subscriber::Interest;
use tracing::{Event, Metadata};
use tracing_subscriber::layer::{Context, Filter};
use tracing_subscriber::{EnvFilter, Registry, reload};

use crate::JOB_SPAN;

type Inner = reload::Layer<EnvFilter, Registry>;
pub(crate) type Handle = reload::Handle<EnvFilter, Registry>;

pub(crate) struct SinkFilter(Inner);

impl SinkFilter {
    pub fn new(f: EnvFilter) -> (Self, Handle) {
        let (l, h) = reload::Layer::new(f);
        (Self(l), h)
    }
}

fn is_job(m: &Metadata<'_>) -> bool {
    m.is_span() && m.name() == JOB_SPAN
}

impl Filter<Registry> for SinkFilter {
    fn enabled(&self, m: &Metadata<'_>, cx: &Context<'_, Registry>) -> bool {
        is_job(m) || <Inner as Filter<Registry>>::enabled(&self.0, m, cx)
    }
    fn callsite_enabled(&self, m: &'static Metadata<'static>) -> Interest {
        if is_job(m) {
            Interest::always()
        } else {
            <Inner as Filter<Registry>>::callsite_enabled(&self.0, m)
        }
    }
    fn event_enabled(&self, e: &Event<'_>, cx: &Context<'_, Registry>) -> bool {
        <Inner as Filter<Registry>>::event_enabled(&self.0, e, cx)
    }
    fn max_level_hint(&self) -> Option<LevelFilter> {
        // job spans are info level
        let inner =
            <Inner as Filter<Registry>>::max_level_hint(&self.0).unwrap_or(LevelFilter::TRACE);
        Some(inner.max(LevelFilter::INFO))
    }
    fn on_new_span(&self, a: &Attributes<'_>, id: &Id, ctx: Context<'_, Registry>) {
        <Inner as Filter<Registry>>::on_new_span(&self.0, a, id, ctx)
    }
    fn on_record(&self, id: &Id, v: &Record<'_>, ctx: Context<'_, Registry>) {
        <Inner as Filter<Registry>>::on_record(&self.0, id, v, ctx)
    }
    fn on_enter(&self, id: &Id, ctx: Context<'_, Registry>) {
        <Inner as Filter<Registry>>::on_enter(&self.0, id, ctx)
    }
    fn on_exit(&self, id: &Id, ctx: Context<'_, Registry>) {
        <Inner as Filter<Registry>>::on_exit(&self.0, id, ctx)
    }
    fn on_close(&self, id: Id, ctx: Context<'_, Registry>) {
        <Inner as Filter<Registry>>::on_close(&self.0, id, ctx)
    }
}
