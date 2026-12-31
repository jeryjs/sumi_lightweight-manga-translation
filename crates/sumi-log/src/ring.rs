//! Bounded in-memory log with a per-job index.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, Layer};
use tracing_subscriber::registry::LookupSpan;

use crate::record::{self, JobKey, LogRecord};

/// Upper bound on message + field bytes of one ring record; longer values are cut.
pub const MAX_RECORD_BYTES: usize = 4096;

struct Inner {
    records: VecDeque<Arc<LogRecord>>,
    /// seqs of each job's records still in records, oldest first
    jobs: HashMap<JobKey, VecDeque<u64>>,
    next: u64,
}

pub struct Ring {
    cap: usize,
    inner: Mutex<Inner>,
    changed: Condvar,
}

impl Ring {
    pub fn new(cap: usize) -> Arc<Self> {
        assert!(cap > 0, "ring capacity must be positive");
        Arc::new(Self {
            cap,
            inner: Mutex::new(Inner {
                records: VecDeque::with_capacity(cap.min(4096)),
                jobs: HashMap::new(),
                next: 1,
            }),
            changed: Condvar::new(),
        })
    }

    // a panic while logging must not disable logging (the panic hook logs too)
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.lock().records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// seq of the newest record (0 before the first).
    pub fn seq(&self) -> u64 {
        self.lock().next - 1
    }

    /// Append a record (its seq is assigned here), evicting the oldest at capacity.
    pub fn push(&self, mut rec: LogRecord) -> u64 {
        cap_size(&mut rec);
        let mut g = self.lock();
        rec.seq = g.next;
        g.next += 1;
        if g.records.len() == self.cap
            && let Some(old) = g.records.pop_front()
            && let Some(k) = &old.job
            && let Some(q) = g.jobs.get_mut(k)
        {
            q.pop_front();
            if q.is_empty() {
                g.jobs.remove(k);
            }
        }
        if let Some(k) = &rec.job {
            g.jobs.entry(k.clone()).or_default().push_back(rec.seq);
        }
        let seq = rec.seq;
        g.records.push_back(Arc::new(rec));
        drop(g);
        self.changed.notify_all();
        seq
    }

    /// Up to limit records with seq greater than after, oldest first.
    pub fn since(&self, after: u64, limit: usize) -> Vec<Arc<LogRecord>> {
        let g = self.lock();
        let first = g.records.front().map_or(g.next, |r| r.seq);
        let start = after.saturating_add(1).max(first);
        let skip = usize::try_from(start - first).unwrap_or(usize::MAX);
        g.records.iter().skip(skip).take(limit).cloned().collect()
    }

    /// The records of one job still in memory, oldest first.
    pub fn job(&self, key: &str) -> Vec<Arc<LogRecord>> {
        let g = self.lock();
        let Some(q) = g.jobs.get(key) else {
            return Vec::new();
        };
        let first = g.records.front().map_or(0, |r| r.seq);
        q.iter()
            .filter_map(|s| g.records.get(usize::try_from(s - first).ok()?).cloned())
            .collect()
    }

    /// Jobs that still have records in memory.
    pub fn jobs(&self) -> Vec<JobKey> {
        self.lock().jobs.keys().cloned().collect()
    }

    /// Block while `keep(newest seq)` is true, at most timeout (a [Ring::wake] re-checks it);
    /// returns [Ring::seq].
    pub fn wait_while(&self, timeout: Duration, mut keep: impl FnMut(u64) -> bool) -> u64 {
        let g = self.lock();
        let (g, _) = self
            .changed
            .wait_timeout_while(g, timeout, |i| keep(i.next - 1))
            .unwrap_or_else(|e| e.into_inner());
        g.next - 1
    }

    /// Wake every waiter so it re-checks its condition (a reader stopping).
    pub fn wake(&self) {
        let _g = self.lock();
        self.changed.notify_all();
    }

    /// Block until a record newer than after exists or timeout passes; returns [Ring::seq].
    pub fn wait(&self, after: u64, timeout: Duration) -> u64 {
        let g = self.lock();
        let (g, _) = self
            .changed
            .wait_timeout_while(g, timeout, |i| i.next - 1 <= after)
            .unwrap_or_else(|e| e.into_inner());
        g.next - 1
    }
}

/// Cut message and field values so the record stays within MAX_RECORD_BYTES.
fn cap_size(rec: &mut LogRecord) {
    let mut left = MAX_RECORD_BYTES;
    let mut cut = clip(&mut rec.message, &mut left);
    for (k, v) in rec.fields.iter_mut() {
        left = left.saturating_sub(k.len());
        cut += clip(v, &mut left);
    }
    if cut > 0 {
        rec.fields.push(("truncated_bytes".into(), cut.to_string()));
    }
}

fn clip(s: &mut String, left: &mut usize) -> usize {
    if s.len() <= *left {
        *left -= s.len();
        return 0;
    }
    let mut end = *left;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    let cut = s.len() - end;
    s.truncate(end);
    s.push('\u{2026}');
    *left = 0;
    cut
}

/// tracing layer that appends every event it receives to a [Ring].
pub struct RingLayer {
    ring: Arc<Ring>,
}

impl RingLayer {
    pub fn new(ring: Arc<Ring>) -> Self {
        Self { ring }
    }
}

impl<S> Layer<S> for RingLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        record::on_new_span(attrs, id, &ctx);
    }
    fn on_record(&self, id: &Id, values: &Record<'_>, ctx: Context<'_, S>) {
        record::on_record(id, values, &ctx);
    }
    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        self.ring.push(record::build(event, &ctx));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing::Level;
    use tracing_subscriber::prelude::*;

    fn rec(msg: &str, job: Option<&str>) -> LogRecord {
        let mut r = LogRecord::new(Level::INFO, "t", msg);
        r.job = job.map(Into::into);
        r
    }

    #[test]
    fn evicts_oldest_and_keeps_the_job_index_in_step() {
        let ring = Ring::new(3);
        ring.push(rec("a", Some("j1")));
        ring.push(rec("b", Some("j2")));
        ring.push(rec("c", Some("j1")));
        assert_eq!(ring.job("j1").len(), 2);
        ring.push(rec("d", None));
        let j1: Vec<_> = ring.job("j1").iter().map(|r| r.message.clone()).collect();
        assert_eq!(j1, ["c"]);
        ring.push(rec("e", None));
        assert!(ring.job("j2").is_empty());
        assert!(!ring.jobs().iter().any(|k| &**k == "j2"));
        assert_eq!(ring.seq(), 5);
        let all: Vec<_> = ring.since(0, 10).iter().map(|r| r.seq).collect();
        assert_eq!(all, [3, 4, 5]);
        let tail: Vec<_> = ring.since(4, 10).iter().map(|r| r.seq).collect();
        assert_eq!(tail, [5]);
    }

    #[test]
    fn caps_record_size_on_a_char_boundary() {
        let ring = Ring::new(4);
        let mut r = rec(&"\u{3042}".repeat(MAX_RECORD_BYTES), None);
        r.fields.push(("detail".into(), "x".repeat(100)));
        ring.push(r);
        let got = ring.since(0, 1).pop().unwrap();
        assert!(got.message.len() <= MAX_RECORD_BYTES + 3);
        assert_eq!(got.field("detail"), Some("\u{2026}"));
        let cut: usize = got.field("truncated_bytes").unwrap().parse().unwrap();
        assert!(cut > MAX_RECORD_BYTES);
    }

    #[test]
    fn wait_wakes_on_push() {
        let ring = Ring::new(4);
        let r2 = ring.clone();
        let t = std::thread::spawn(move || r2.wait(0, Duration::from_secs(10)));
        std::thread::sleep(Duration::from_millis(50));
        ring.push(rec("x", None));
        assert_eq!(t.join().unwrap(), 1);
        assert_eq!(ring.wait(1, Duration::from_millis(10)), 1);
    }

    #[test]
    fn events_take_the_innermost_job_span_through_other_spans() {
        let ring = Ring::new(100);
        let sub = tracing_subscriber::registry().with(RingLayer::new(ring.clone()));
        tracing::subscriber::with_default(sub, || {
            tracing::info!("outside");
            let outer = tracing::info_span!("job", id = %"outer1");
            let _o = outer.enter();
            let other = tracing::info_span!("stage", name = "ocr");
            other.in_scope(|| tracing::warn!(target: "ort", "ep fallback"));
            let inner = tracing::info_span!("job", id = "inner2");
            inner.in_scope(|| tracing::info!(stage = "ocr", "inner event"));
            let late = tracing::info_span!("job", id = tracing::field::Empty);
            late.record("id", "late3");
            late.in_scope(|| tracing::info!("late event"));
        });
        let all = ring.since(0, 100);
        assert_eq!(all[0].job, None);
        assert_eq!(all[1].job.as_deref(), Some("outer1"));
        assert_eq!(all[1].target, "ort");
        assert_eq!(all[1].level, Level::WARN);
        assert_eq!(all[2].job.as_deref(), Some("inner2"));
        assert_eq!(all[2].field("stage"), Some("ocr"));
        assert_eq!(all[3].job.as_deref(), Some("late3"));
        assert_eq!(ring.job("outer1").len(), 1);
    }
}
