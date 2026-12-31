//! Typed job feed for embedders (D40): every protocol event a job emits (`state::emit`) is also
//! published as a [`JobEvent`] on [`crate::State::jobs`], plus the lifecycle events the SSE log
//! has no name for (created, moved, evicted). A subscriber takes [`crate::State::snapshot`] once
//! after subscribing and again after `RecvError::Lagged`; sending never blocks (the db lock is
//! held while publishing).

use std::collections::BTreeMap;
use std::time::Instant;

pub use crate::protocol::Position;
/// The feed's receiver and its errors, so embedders need no tokio dependency of their own.
pub use tokio::sync::broadcast::{Receiver, error::RecvError};

/// Capacity of the job feed; a slower subscriber lags and resyncs from a snapshot.
pub const FEED_CAP: usize = 4096;

#[derive(Debug, Clone)]
pub struct JobEvent {
    /// protocol job id at the time of the event (a URL job moves to its image id: [`Kind::Moved`])
    pub id: String,
    pub request_id: String,
    pub at: Instant,
    pub kind: Kind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    Upload,
    Url(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Created {
        source: Source,
        position: Option<Position>,
        /// "detect,ocr,… ja->en webp"
        opts: String,
        /// requested `context.depth` (None = server default)
        depth: Option<u32>,
    },
    /// A job queued again (failed/cancelled/forced rerun); the earlier run's events are void.
    Restarted,
    /// waiting at `pos` (1 = next)
    Queued {
        pos: u32,
    },
    Stage {
        stage: String,
    },
    Blocks {
        n: usize,
    },
    Patch,
    Done {
        timings_ms: BTreeMap<String, f64>,
        /// dialogue lines left untranslated (> 0 = partial result, not cached)
        untranslated: usize,
        /// context pages actually used, for the console request line (None = no translate stage)
        context_used: Option<String>,
    },
    Failed {
        code: String,
        message: String,
        stage: Option<String>,
    },
    Cancelled,
    /// a fetched URL job became the image job `id` (same job, its events continue there)
    Moved {
        from: String,
    },
    /// its result blobs were evicted by the cache cap; the job is gone
    Evicted,
}

/// One job as it is now, for (re)sync.
#[derive(Debug, Clone)]
pub struct JobSummary {
    pub id: String,
    pub request_id: String,
    pub created: Instant,
    pub source: Source,
    pub position: Option<Position>,
    pub opts: String,
    /// queued | running | done | failed | cancelled
    pub state: &'static str,
    pub stage: Option<String>,
    pub queue_position: Option<u32>,
    pub blocks: usize,
    pub patches: usize,
    pub timings_ms: BTreeMap<String, f64>,
    /// dialogue lines left untranslated by a done job (> 0 = partial)
    pub untranslated: usize,
    pub error: Option<(String, String)>,
}

impl PartialEq for Position {
    fn eq(&self, o: &Self) -> bool {
        self.series == o.series
            && self.chapter_key == o.chapter_key
            && self.page == o.page
            && self.chapter.to_bits() == o.chapter.to_bits()
    }
}
