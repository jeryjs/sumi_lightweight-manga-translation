//! Server state: jobs, aliases, queue positions, SSE event log, cancellation, context index and
//! the engine bridge. One mutex guards all job state; GPU work happens on `GpuQueue` workers.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::response::sse::Event as SseEvent;
use futures_core::Stream;
use serde_json::{Value, json};
use sumi_engine::Event as EngEvent;
use sumi_engine::queue::GpuQueue;
use sumi_engine::{Layer, PageOptions as EngineOptions, Stage};
use tokio::sync::{broadcast, mpsc};

use crate::blob::BlobStore;
use crate::config::{ServerConfig, Settings};
use crate::encode::{base64_encode, draw_boxes, encode_image};
use crate::events::{FEED_CAP, JobEvent, JobSummary, Kind, Source};
use crate::hooks::{Hold, TestHooks, key as run_key};
use crate::protocol::{
    ApiError, CanonicalOptions, ContextReq, ContextUsed, CreateRequest, CreateResp, ErrorObj,
    ImageRef, Position, STAGES, image_job_id, parse_create, sha256_hex, url_job_id,
};
use crate::runner::{ServerRunner, decode_page, image_size};

pub(crate) struct SubmitReq {
    pub job_id: String,
    pub token: u64,
    /// bytes available directly (server fetch); otherwise read the pinned image blob
    pub bytes: Option<Vec<u8>>,
    pub image_sha: Option<String>,
    pub page_opts: EngineOptions,
}

pub struct Job {
    id: String,
    image_sha: Option<String>,
    opts: CanonicalOptions,
    size: Option<[u32; 2]>,
    position: Option<Position>,
    depth: Option<u32>,
    url: Option<String>,
    force_pending: bool,
    forward: Option<String>,
    watch_until: Option<Instant>,
    stream_gen: u64,
    run_token: u64,
    state: &'static str,
    stage: Option<String>,
    queue_position: Option<u32>,
    blocks: Vec<Value>,
    patches: Vec<Value>,
    result: Option<String>,
    error: Option<ErrorObj>,
    context_used: Option<Vec<ContextUsed>>,
    events: Vec<(String, Value)>,
    request_id: String,
    refs: u32,
    subscribers: u32,
    started: bool,
    submitted: bool,
    engine_stream: bool,
    /// engine queue id of the current run once submitted (cancel/promote handle)
    engine_id: Option<u64>,
    seq_enqueued: u64,
    ocr_done: bool,
    translate_done: bool,
    pins: Vec<String>,
    /// typed feed (crate::events); every `emit` publishes here too
    feed: broadcast::Sender<JobEvent>,
    created: Instant,
    timings_ms: BTreeMap<String, f64>,
    /// dialogue lines of the finished run left untranslated (translator failure): such a
    /// `done` job is `partial` and is never reused as a cached result (T3)
    untranslated: usize,
}

#[derive(Default)]
pub struct Db {
    pub jobs: HashMap<String, Job>,
    /// original URL job id -> current job id (after server fetch resolved)
    pub aliases: HashMap<String, String>,
    pub pending: Vec<String>,
    pub page_index: HashMap<(String, String, u64), String>,
    pub chapters: HashMap<(String, String), f64>,
    pub enqueue_counter: u64,
    /// the engine queue: `requeue` mirrors pending order/priority into it, restarts and
    /// cancellations stop the engine run (E1)
    queue: Option<Arc<GpuQueue>>,
}

pub struct State {
    pub settings: Settings,
    pub blobs: Arc<BlobStore>,
    pub db: Mutex<Db>,
    pub changed: broadcast::Sender<()>,
    /// typed job feed for embedders (the TUI's Requests tab); see [`State::snapshot`]
    pub jobs: broadcast::Sender<JobEvent>,
    submit_tx: mpsc::UnboundedSender<SubmitReq>,
    pub req_seq: AtomicU64,
    /// identity of models + backend + build that goes into every job id (crate::identity)
    pub engine_version: String,
    /// (stage, device) each engine stage loaded on, e.g. ("detect", "cuda"); read-only after load
    pub devices: Vec<(&'static str, String)>,
    pub hooks: TestHooks,
    hold: Option<Arc<Hold>>,
}

pub fn terminal(state: &str) -> bool {
    matches!(state, "done" | "failed" | "cancelled")
}

fn stage_from_str(s: &str) -> Option<Stage> {
    match s {
        "detect" => Some(Stage::Detect),
        "ocr" => Some(Stage::Ocr),
        "translate" => Some(Stage::Translate),
        "inpaint" => Some(Stage::Inpaint),
        "letter" => Some(Stage::Letter),
        "sfx" => Some(Stage::Sfx),
        _ => None,
    }
}

fn to_engine_options(opts: &CanonicalOptions, prev_source: Vec<String>) -> EngineOptions {
    EngineOptions {
        stages: opts
            .stages
            .iter()
            .filter_map(|s| stage_from_str(s))
            .collect(),
        source_lang: opts.source_lang.clone(),
        uppercase: true,
        previous_source: prev_source,
        instructions: opts.instructions.clone(),
        vision: opts.vision,
    }
}

impl State {
    pub fn new(cfg: ServerConfig) -> anyhow::Result<Arc<Self>> {
        let blobs = Arc::new(BlobStore::open(
            &cfg.settings.data_dir.join("blobs"),
            cfg.settings.cache_bytes,
        )?);
        let (changed, _) = broadcast::channel(1024);
        let (jobs, _) = broadcast::channel(FEED_CAP);
        let (submit_tx, mut submit_rx) = mpsc::unbounded_channel::<SubmitReq>();
        // identity hashing (cached by size+mtime) overlaps the engine load
        let id_cfg = cfg.engine.clone();
        let id_dir = cfg.settings.data_dir.clone();
        let identity = std::thread::Builder::new()
            .name("sumi-identity".into())
            .spawn(move || crate::identity::compute(&id_cfg, Some(&id_dir)))?;
        let hold = cfg.hooks.hold_stage.clone().map(|s| Arc::new(Hold::new(s)));
        let engine_cfg = cfg.engine;
        let capacity = cfg.settings.queue_max.saturating_add(64).max(16);
        let runner_hold = hold.clone();
        let devices = Arc::new(Mutex::new(Vec::new()));
        let d2 = devices.clone();
        let queue = Arc::new(GpuQueue::start(capacity, move || {
            let engine = sumi_engine::Engine::load(&engine_cfg)?;
            *d2.lock().expect("devices lock") = engine.devices.clone();
            Ok(ServerRunner::new(engine, runner_hold))
        })?);
        let devices = devices.lock().expect("devices lock").clone();
        let identity = identity
            .join()
            .map_err(|_| anyhow::anyhow!("identity thread panicked"))?;
        for (k, v) in &identity.manifest {
            tracing::debug!(key = %k, value = %v, "identity");
        }
        let state = Arc::new(Self {
            settings: cfg.settings,
            blobs,
            db: Mutex::new(Db {
                queue: Some(queue.clone()),
                ..Db::default()
            }),
            changed,
            jobs,
            submit_tx,
            req_seq: AtomicU64::new(1),
            engine_version: identity.version,
            devices,
            hooks: cfg.hooks,
            hold,
        });
        // weak: the thread must not keep State alive (an embedded server is stopped and dropped)
        let st = Arc::downgrade(&state);
        std::thread::Builder::new()
            .name("sumi-submit".into())
            .spawn(move || {
                // Engine events arrive on std channels; each submitted job gets a bridge thread.
                while let Some(req) = submit_rx.blocking_recv() {
                    let Some(st) = st.upgrade() else { break };
                    submit_one(&st, &queue, req);
                }
                drop(queue);
            })?;
        Ok(state)
    }

    pub fn notify(&self) {
        let _ = self.changed.send(());
    }

    /// Every job as it is now, oldest first (URL jobs that forwarded to another job are left
    /// out: their requests show on the target). Take it after subscribing to [`State::jobs`].
    pub fn snapshot(&self) -> Vec<JobSummary> {
        let db = self.db.lock().expect("state lock");
        let mut v: Vec<JobSummary> = db
            .jobs
            .values()
            .filter(|j| j.forward.is_none())
            .map(|j| JobSummary {
                id: j.id.clone(),
                request_id: j.request_id.clone(),
                created: j.created,
                source: source_of(j),
                position: j.position.clone(),
                opts: opts_summary(&j.opts),
                state: j.state,
                stage: j.stage.clone(),
                queue_position: j.queue_position,
                blocks: j.blocks.len(),
                patches: j.patches.len(),
                timings_ms: j.timings_ms.clone(),
                untranslated: j.untranslated,
                error: j
                    .error
                    .as_ref()
                    .map(|e| (e.code.clone(), e.message.clone())),
            })
            .collect();
        v.sort_by_key(|s| s.created);
        v
    }

    /// The engine queue, for the host's own pages ([`sumi_engine::GpuQueue::submit_local`]).
    pub fn queue(&self) -> Option<Arc<GpuQueue>> {
        self.db.lock().expect("state lock").queue.clone()
    }

    /// Stop the engine: waiting jobs are dropped, running ones stop at their next check; the
    /// workers exit once the last handle is gone (graceful shutdown of an embedded server).
    pub fn close_engine(&self) {
        let q = self.db.lock().expect("state lock").queue.take();
        if let Some(q) = q {
            q.close();
        }
    }

    /// Remove finished jobs whose blobs were evicted by the cache cap.
    pub fn prune_evicted(&self, evicted: &[String]) {
        if evicted.is_empty() {
            return;
        }
        let mut db = self.db.lock().expect("state lock");
        let mut removed: Vec<String> = Vec::new();
        db.jobs.retain(|id, j| {
            if j.state != "done" {
                return true;
            }
            let hit = j
                .result
                .as_ref()
                .map(|r| evicted.contains(r))
                .unwrap_or(false)
                || j.patches.iter().any(|p| {
                    p.get("blob")
                        .and_then(Value::as_str)
                        .map(|b| evicted.contains(&b.to_string()))
                        .unwrap_or(false)
                });
            if hit {
                removed.push(id.clone());
                false
            } else {
                true
            }
        });
        if removed.is_empty() {
            return;
        }
        for id in &removed {
            let _ = self.jobs.send(JobEvent {
                id: id.clone(),
                request_id: String::new(),
                at: Instant::now(),
                kind: Kind::Evicted,
            });
        }
        db.aliases.retain(|_, v| !removed.contains(v));
        db.page_index.retain(|_, v| !removed.contains(v));
        db.pending.retain(|id| !removed.contains(id));
    }
}

fn submit_one(st: &Arc<State>, queue: &GpuQueue, req: SubmitReq) {
    let bytes = match req.bytes {
        Some(b) => b,
        None => match req.image_sha.as_ref().and_then(|sha| st.blobs.get(sha)) {
            Some(b) => b,
            None => {
                let mut db = st.db.lock().expect("state lock");
                let ok = db
                    .jobs
                    .get(&req.job_id)
                    .map(|j| j.run_token == req.token && !terminal(j.state))
                    .unwrap_or(false);
                if ok {
                    fail_job_code(
                        st,
                        &mut db,
                        &req.job_id,
                        "internal",
                        "source image blob is gone",
                        None,
                        "failed",
                        None,
                    );
                    requeue(&mut db);
                }
                st.notify();
                return;
            }
        },
    };
    let image = match decode_page(&bytes) {
        Ok(i) => i,
        Err(e) => {
            let mut db = st.db.lock().expect("state lock");
            let ok = db
                .jobs
                .get(&req.job_id)
                .map(|j| j.run_token == req.token && !terminal(j.state))
                .unwrap_or(false);
            if ok {
                fail_job_code(
                    st,
                    &mut db,
                    &req.job_id,
                    "internal",
                    &format!("decode failed: {e}"),
                    None,
                    "failed",
                    None,
                );
                requeue(&mut db);
            }
            st.notify();
            return;
        }
    };
    let (stream, order, rid) = {
        let db = st.db.lock().expect("state lock");
        match db.jobs.get(&req.job_id) {
            Some(j) if j.run_token == req.token && j.state == "queued" && !j.started => (
                j.watched(Instant::now()),
                j.seq_enqueued,
                j.request_id.clone(),
            ),
            _ => return,
        }
    };
    // same order key as `requeue`, so engine pick order == reported queue_position
    // the engine runs the job inside this span, so its log events carry the job id
    let span = tracing::info_span!(
        "job",
        id = %req.job_id.get(..12).unwrap_or(&req.job_id),
        rid = %rid
    );
    match span.in_scope(|| queue.submit_ordered(image, req.page_opts, stream, order)) {
        Ok((engine_id, rx)) => {
            if let Some(h) = &st.hold {
                h.register(engine_id, run_key(&req.job_id, req.token));
            }
            let ok = {
                let mut db = st.db.lock().expect("state lock");
                match db.jobs.get_mut(&req.job_id) {
                    Some(j) if j.run_token == req.token && !terminal(j.state) => {
                        j.submitted = true;
                        j.engine_stream = stream;
                        j.engine_id = Some(engine_id);
                        // a subscriber may have attached/left since `stream` was read
                        requeue(&mut db);
                        true
                    }
                    _ => false,
                }
            };
            if !ok {
                // restarted/cancelled while submitting: never let the stale run use the GPU
                queue.cancel(engine_id);
            }
            if ok {
                let st2 = st.clone();
                let id = req.job_id.clone();
                let token = req.token;
                let _ = std::thread::Builder::new()
                    .name("sumi-bridge".into())
                    .spawn(move || span.in_scope(|| bridge(st2, id, token, rx)));
            }
        }
        Err(busy) => {
            let mut db = st.db.lock().expect("state lock");
            let ok = db
                .jobs
                .get(&req.job_id)
                .map(|j| j.run_token == req.token && !terminal(j.state))
                .unwrap_or(false);
            if ok {
                fail_job_code(
                    st,
                    &mut db,
                    &req.job_id,
                    "internal",
                    &format!("GPU queue full ({} waiting)", busy.queued),
                    None,
                    "failed",
                    None,
                );
                requeue(&mut db);
            }
            drop(db);
            st.notify();
        }
    }
}

impl Job {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: String,
        image_sha: Option<String>,
        size: Option<[u32; 2]>,
        opts: CanonicalOptions,
        request_id: &str,
        seq: u64,
        feed: &broadcast::Sender<JobEvent>,
    ) -> Self {
        Self {
            id,
            image_sha,
            opts,
            size,
            position: None,
            depth: None,
            url: None,
            force_pending: false,
            forward: None,
            watch_until: None,
            stream_gen: 1,
            run_token: 1,
            state: "queued",
            stage: None,
            queue_position: None,
            blocks: Vec::new(),
            patches: Vec::new(),
            result: None,
            error: None,
            context_used: None,
            events: Vec::new(),
            request_id: request_id.to_string(),
            refs: 1,
            subscribers: 0,
            started: false,
            submitted: false,
            engine_stream: false,
            engine_id: None,
            seq_enqueued: seq,
            ocr_done: false,
            translate_done: false,
            pins: Vec::new(),
            feed: feed.clone(),
            created: Instant::now(),
            timings_ms: BTreeMap::new(),
            untranslated: 0,
        }
    }

    fn publish(&self, kind: Kind) {
        let _ = self.feed.send(JobEvent {
            id: self.id.clone(),
            request_id: self.request_id.clone(),
            at: Instant::now(),
            kind,
        });
    }

    fn publish_created(&self) {
        self.publish(Kind::Created {
            source: source_of(self),
            position: self.position.clone(),
            opts: opts_summary(&self.opts),
            depth: self.depth,
        });
    }

    fn watched(&self, now: Instant) -> bool {
        self.subscribers > 0 || self.watch_until.map(|w| w > now).unwrap_or(false)
    }
}

fn source_of(j: &Job) -> Source {
    match &j.url {
        Some(u) => Source::Url(u.clone()),
        None => Source::Upload,
    }
}

/// "detect,ocr,translate ja->en webp" for the Requests view.
fn opts_summary(o: &CanonicalOptions) -> String {
    format!(
        "{} {}->{} {}",
        o.stages.join(","),
        o.source_lang,
        o.target_lang,
        o.format
    )
}

/// The typed form of a protocol event of `j` (state already updated by the caller).
fn kind_of(j: &Job, name: &str, data: &Value) -> Option<Kind> {
    let s = |v: &Value| v.as_str().map(str::to_string);
    Some(match name {
        "stage" => match (data["queue_position"].as_u64(), s(&data["stage"])) {
            (Some(p), _) if p > 0 => Kind::Queued { pos: p as u32 },
            (_, Some(stage)) => Kind::Stage { stage },
            _ => return None,
        },
        "blocks" => Kind::Blocks {
            n: data["blocks"].as_array().map_or(0, Vec::len),
        },
        "patch" => Kind::Patch,
        "done" => Kind::Done {
            timings_ms: j.timings_ms.clone(),
            untranslated: j.untranslated,
            context_used: context_used_text(&j.context_used),
        },
        "failed" if j.state == "cancelled" => Kind::Cancelled,
        "failed" => {
            let e = &data["error"];
            Kind::Failed {
                code: s(&e["code"]).unwrap_or_default(),
                message: s(&e["message"]).unwrap_or_default(),
                stage: s(&e["stage"]),
            }
        }
        _ => return None,
    })
}

/// Append a protocol (SSE) event to the job's log and publish its typed form.
fn emit(j: &mut Job, name: &str, data: Value) {
    if let Some(k) = kind_of(j, name, &data) {
        j.publish(k);
    }
    j.events.push((name.to_string(), data));
}

fn view_json(j: &Job) -> Value {
    let mut v = json!({
        "id": j.id,
        "state": j.state,
        "stage": j.stage,
        "queue_position": j.queue_position,
        "size": j.size,
        "result": j.result,
        "error": j.error,
    });
    if let Some(cu) = &j.context_used {
        v["context_used"] = json!(cu);
    }
    if partial(j) {
        v["partial"] = json!(true);
    }
    v
}

fn snapshot_value(j: &Job) -> Value {
    json!({
        "state": j.state,
        "stage": j.stage,
        "queue_position": j.queue_position,
        "size": j.size,
        "blocks": j.blocks,
        "patches": j.patches,
    })
}

fn terminal_event(j: &Job) -> Option<(&'static str, Value)> {
    match j.state {
        "done" => Some(("done", done_data(j))),
        "failed" | "cancelled" => Some(("failed", json!({"error": j.error}))),
        _ => None,
    }
}

/// Follow forward links (server-fetch jobs that resolved to an existing image job). URL jobs that
/// became image jobs are mapped through `aliases` to the same job under its image id.
pub fn resolve_id(db: &Db, id: &str) -> Option<String> {
    let mut cur = if db.jobs.contains_key(id) {
        id.to_string()
    } else {
        db.aliases.get(id)?.clone()
    };
    for _ in 0..8 {
        let j = db.jobs.get(&cur)?;
        match &j.forward {
            Some(t) => cur = t.clone(),
            None => return Some(cur),
        }
    }
    Some(cur)
}

fn pending_contains(db: &Db, id: &str) -> bool {
    db.pending.iter().any(|x| x == id)
}

/// Stop the job's engine run (removed if waiting, stops at the next stage check if running).
fn cancel_engine(queue: &Option<Arc<GpuQueue>>, j: &mut Job) {
    if let (Some(eid), Some(q)) = (j.engine_id.take(), queue) {
        q.cancel(eid);
    }
    j.engine_stream = false;
}

/// Recompute queue positions and mirror the priority class into the engine queue (promote on
/// SSE attach / `priority: stream`, demote when the last watcher leaves).
fn requeue(db: &mut Db) {
    let now = Instant::now();
    let ids = std::mem::take(&mut db.pending);
    let mut live: Vec<String> = Vec::with_capacity(ids.len());
    for id in ids {
        if db
            .jobs
            .get(&id)
            .map(|j| j.state == "queued")
            .unwrap_or(false)
            && !live.contains(&id)
        {
            live.push(id);
        }
    }
    live.sort_by_key(|id| {
        let j = &db.jobs[id];
        (if j.watched(now) { 0u8 } else { 1u8 }, j.seq_enqueued)
    });
    for (i, id) in live.iter().enumerate() {
        let pos = (i as u32) + 1;
        let j = db.jobs.get_mut(id).expect("pending job exists");
        let watched = j.watched(now);
        if let (Some(eid), Some(q)) = (j.engine_id, &db.queue)
            && j.engine_stream != watched
            && q.set_stream(eid, watched)
        {
            j.engine_stream = watched;
        }
        if j.queue_position != Some(pos) {
            j.queue_position = Some(pos);
            let stage = j.stage.clone();
            emit(j, "stage", json!({"stage": stage, "queue_position": pos}));
        }
    }
    db.pending = live;
}

fn admit(st: &State, db: &Db) -> Result<(), ApiError> {
    if st.hooks.busy || db.pending.len() >= st.settings.queue_max {
        return Err(ApiError::busy(st.settings.retry_after_s));
    }
    Ok(())
}

fn pin_blob(st: &State, j: &mut Job, sha: &str) {
    if !j.pins.iter().any(|p| p == sha) {
        st.blobs.pin(sha);
        j.pins.push(sha.to_string());
    }
}

fn unpin_all(st: &State, pins: Vec<String>) {
    for p in pins {
        st.blobs.unpin(&p);
    }
}

fn apply_ctx(j: &mut Job, ctx: &ContextReq) {
    if let Some(p) = &ctx.position {
        j.position = Some(p.clone());
    }
    if let Some(d) = ctx.depth {
        j.depth = Some(d);
    }
}

fn hold_priority(j: &mut Job, stream: bool, st: &State) {
    if stream {
        let hold = Duration::from_secs_f64(st.settings.priority_hold_secs.max(0.0));
        j.watch_until = Some(Instant::now() + hold);
    }
}

fn reset_stream(j: &mut Job, request_id: &str) {
    j.stream_gen += 1;
    j.state = "queued";
    j.stage = None;
    j.queue_position = None;
    j.blocks.clear();
    j.patches.clear();
    j.result = None;
    j.error = None;
    j.context_used = None;
    j.events.clear();
    j.request_id = request_id.to_string();
    j.ocr_done = false;
    j.translate_done = false;
    j.untranslated = 0;
}

/// A finished job whose result must not be served as a good cached page (T3).
fn partial(j: &Job) -> bool {
    j.state == "done" && j.untranslated > 0
}

/// `done` event data; `partial` only when set, so older clients see the same event.
fn done_data(j: &Job) -> Value {
    let mut v = json!({"result": j.result});
    if partial(j) {
        v["partial"] = json!(true);
    }
    v
}

// ---------------------------------------------------------------- cross-page context

fn page_blocks_source(j: &Job) -> Vec<String> {
    let mut out = Vec::new();
    for b in &j.blocks {
        let is_sfx = b.get("kind").and_then(Value::as_str) == Some("sfx");
        if !is_sfx
            && let Some(s) = b.get("source").and_then(Value::as_str)
            && !s.is_empty()
        {
            out.push(s.to_string());
        }
    }
    out
}

fn page_blocks_translation(j: &Job) -> Vec<String> {
    let mut out = Vec::new();
    for b in &j.blocks {
        let is_sfx = b.get("kind").and_then(Value::as_str) == Some("sfx");
        if !is_sfx
            && let Some(s) = b.get("translation").and_then(Value::as_str)
            && !s.is_empty()
        {
            out.push(s.to_string());
        }
    }
    out
}

fn previous_of(
    db: &Db,
    series: &str,
    chapter: f64,
    chapter_key: &str,
    page: u64,
) -> Option<(f64, String, u64)> {
    if page > 0 {
        return Some((chapter, chapter_key.to_string(), page - 1));
    }
    if chapter < 0.0 {
        return None;
    }
    let mut lower: Vec<(f64, String)> = db
        .chapters
        .iter()
        .filter(|((s, _), ch)| s == series && **ch >= 0.0 && **ch < chapter)
        .map(|((_, k), ch)| (*ch, k.clone()))
        .collect();
    if lower.is_empty() {
        return None;
    }
    let best = lower
        .iter()
        .map(|(ch, _)| *ch)
        .fold(f64::NEG_INFINITY, f64::max);
    lower.retain(|(ch, _)| *ch == best);
    lower.sort_by(|a, b| a.1.cmp(&b.1));
    let mut chosen: Option<(usize, String)> = None;
    for (_, k) in &lower {
        let count = db
            .page_index
            .keys()
            .filter(|(s, kk, _)| s == series && kk == k)
            .count();
        if chosen.as_ref().map(|(c, _)| count > *c).unwrap_or(true) {
            chosen = Some((count, k.clone()));
        }
    }
    let (_, key) = chosen?;
    let max_page = db
        .page_index
        .keys()
        .filter(|(s, kk, _)| s == series && kk == &key)
        .map(|(_, _, p)| *p)
        .max()?;
    Some((best, key, max_page))
}

/// A previous page as cross-page context sees it.
enum Neighbour<T> {
    /// contributes lines: fills one depth slot
    Use(T),
    /// OCR'd with no dialogue: skipped without spending a slot
    Empty,
    /// not indexed, not OCR'd yet, or nothing usable: spends a slot (never walk far back to stale pages)
    Missing,
}

/// Extra pages the walk may step over beyond `depth` (bounds runs of empty pages).
const CONTEXT_EMPTY_SKIP_MAX: u32 = 32;

/// Walk back with `step` (None = no earlier page) until `depth` slots are spent.
fn walk_context<T>(depth: u32, mut step: impl FnMut() -> Option<Neighbour<T>>) -> Vec<T> {
    let mut out = Vec::new();
    let (mut slots, mut budget) = (depth, depth.saturating_add(CONTEXT_EMPTY_SKIP_MAX));
    while slots > 0 && budget > 0 {
        budget -= 1;
        match step() {
            None => break,
            Some(Neighbour::Use(t)) => {
                out.push(t);
                slots -= 1;
            }
            Some(Neighbour::Missing) => slots -= 1,
            Some(Neighbour::Empty) => {}
        }
    }
    out
}

/// Previous pages actually used as context, chronological (oldest first).
fn context_pages(db: &Db, job_id: &str, st: &State) -> Vec<(f64, u64, &'static str, Vec<String>)> {
    let Some(j) = db.jobs.get(job_id) else {
        return Vec::new();
    };
    let Some(pos) = &j.position else {
        return Vec::new();
    };
    let depth = j.depth.unwrap_or(st.settings.context.default_depth);
    if depth == 0 || st.settings.context.kinds.is_empty() {
        return Vec::new();
    }
    let kinds = &st.settings.context.kinds;
    let want_translation = kinds.iter().any(|k| k == "translation");
    let want_source = kinds.iter().any(|k| k == "source");
    let mut cur = (pos.chapter, pos.chapter_key.clone(), pos.page);
    let mut out = walk_context(depth, || {
        cur = previous_of(db, &pos.series, cur.0, &cur.1, cur.2)?;
        let Some(other) = db
            .page_index
            .get(&(pos.series.clone(), cur.1.clone(), cur.2))
            .filter(|id| id.as_str() != job_id)
            .and_then(|id| db.jobs.get(id))
        else {
            return Some(Neighbour::Missing);
        };
        let source = page_blocks_source(other);
        if other.ocr_done && source.is_empty() {
            // OCR'd, no dialogue: costs no depth slot (PROTOCOL cross-page context)
            return Some(Neighbour::Empty);
        }
        if want_translation {
            let t = page_blocks_translation(other);
            if !t.is_empty() {
                return Some(Neighbour::Use((cur.0, cur.2, "translation", t)));
            }
        }
        if want_source && !source.is_empty() {
            return Some(Neighbour::Use((cur.0, cur.2, "source", source)));
        }
        Some(Neighbour::Missing)
    });
    out.reverse();
    if !out.is_empty() {
        let pages: Vec<String> = out
            .iter()
            .map(|(ch, p, kind, lines)| {
                let chars: usize = lines.iter().map(|s| s.chars().count()).sum();
                format!("ch{ch} p{p} {kind} {chars}ch")
            })
            .collect();
        tracing::trace!(
            job = %job_id.get(..12).unwrap_or(job_id),
            depth,
            pages = %pages.join(", "),
            "context pages used"
        );
    }
    out
}

fn previous_lines_for(db: &Db, job_id: &str, st: &State) -> Vec<String> {
    let mut lines = Vec::new();
    for (_, _, _, ls) in context_pages(db, job_id, st) {
        lines.extend(ls);
    }
    lines
}

/// Compact `context_used` for the console request line: nearest previous page first.
fn context_used_text(cu: &Option<Vec<ContextUsed>>) -> Option<String> {
    cu.as_ref().map(|v| {
        v.iter()
            .map(|c| format!("ch{} p{} {}", c.chapter, c.page, c.kind))
            .collect::<Vec<_>>()
            .join(", ")
    })
}

fn context_used_for(db: &Db, job_id: &str, st: &State) -> Vec<ContextUsed> {
    context_pages(db, job_id, st)
        .into_iter()
        .rev() // protocol order: nearest previous page first (like the mock)
        .map(|(chapter, page, kind, _)| ContextUsed {
            chapter,
            page,
            kind,
        })
        .collect()
}

fn index_position(db: &mut Db, job_id: &str) {
    let pos = match db.jobs.get(job_id).and_then(|j| j.position.clone()) {
        Some(p) => p,
        None => return,
    };
    let key = (pos.series.clone(), pos.chapter_key.clone());
    db.chapters.insert(key.clone(), pos.chapter);
    db.page_index
        .insert((pos.series, pos.chapter_key, pos.page), job_id.to_string());
}

// ---------------------------------------------------------------- job creation

pub fn create_job(
    st: &Arc<State>,
    body: &Value,
    request_id: &str,
) -> Result<(u16, CreateResp), ApiError> {
    let req = parse_create(body, &st.settings).map_err(ApiError::bad_request)?;
    match &req.image {
        ImageRef::Upload { sha256 } => {
            let data = st
                .blobs
                .get(sha256)
                .ok_or_else(|| ApiError::blob_missing(format!("blob {sha256} not uploaded")))?;
            let size = image_size(&data).ok_or_else(|| {
                ApiError::new("unsupported_image", "blob is not a PNG/JPEG/WebP/GIF image")
            })?;
            let id = image_job_id(sha256, &req.options, &st.engine_version);
            let resp = {
                let mut db = st.db.lock().expect("state lock");
                let mut submit = None;
                let r = post_job(
                    st,
                    &mut db,
                    &id,
                    sha256,
                    size,
                    &req.options,
                    &req.context,
                    req.force,
                    req.priority_stream,
                    request_id,
                    &mut submit,
                )?;
                if let Some(s) = submit.take() {
                    let _ = st.submit_tx.send(s);
                }
                r
            };
            st.notify();
            Ok(resp)
        }
        ImageRef::Url { url, headers } => {
            if !st.settings.server_fetch {
                return Err(ApiError::bad_request(
                    "server_fetch is disabled on this server",
                ));
            }
            create_url_job(st, url, headers, &req, request_id)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn post_job(
    st: &Arc<State>,
    db: &mut Db,
    id: &str,
    image_sha: &str,
    size: [u32; 2],
    opts: &CanonicalOptions,
    ctx: &ContextReq,
    force: bool,
    stream: bool,
    request_id: &str,
    submit: &mut Option<SubmitReq>,
) -> Result<(u16, CreateResp), ApiError> {
    let exists = db.jobs.contains_key(id);
    if !exists {
        admit(st, db)?;
        db.enqueue_counter += 1;
        let seq = db.enqueue_counter;
        let mut j = Job::new(
            id.to_string(),
            Some(image_sha.to_string()),
            Some(size),
            opts.clone(),
            request_id,
            seq,
            &st.jobs,
        );
        apply_ctx(&mut j, ctx);
        j.publish_created();
        pin_blob(st, &mut j, image_sha);
        hold_priority(&mut j, stream, st);
        let token = j.run_token;
        let page_opts = to_engine_options(opts, Vec::new());
        db.jobs.insert(id.to_string(), j);
        db.pending.push(id.to_string());
        requeue(db);
        let prev = previous_lines_for(db, id, st);
        let page_opts = EngineOptions {
            previous_source: prev,
            ..page_opts
        };
        *submit = Some(SubmitReq {
            job_id: id.to_string(),
            token,
            bytes: None,
            image_sha: Some(image_sha.to_string()),
            page_opts,
        });
        index_position(db, id);
    } else {
        {
            let j = db.jobs.get_mut(id).expect("job exists");
            apply_ctx(j, ctx);
        }
        let state = db.jobs[id].state;
        let in_pending = pending_contains(db, id);
        let partial = partial(&db.jobs[id]);
        if state == "failed" || state == "cancelled" || ((force || partial) && state == "done") {
            admit(st, db)?;
            start_rerun(st, db, id, request_id, Some(1), 0, submit);
            {
                let j = db.jobs.get_mut(id).expect("job exists");
                hold_priority(j, stream, st);
            }
        } else if force {
            if !in_pending {
                admit(st, db)?;
            }
            start_rerun(st, db, id, request_id, None, 1, submit);
            {
                let j = db.jobs.get_mut(id).expect("job exists");
                hold_priority(j, stream, st);
            }
        } else {
            let j = db.jobs.get_mut(id).expect("job exists");
            j.refs += 1;
            hold_priority(j, stream, st);
        }
        index_position(db, id);
        requeue(db);
    }
    let j = &db.jobs[id];
    Ok((
        if exists { 200 } else { 201 },
        CreateResp {
            id: j.id.clone(),
            state: j.state,
            result: j.result.clone(),
        },
    ))
}

/// Restart a run: new generation/token, refs set or added, queued (keeping its pending place if it
/// was still waiting). Caller requeues and sends `submit`.
fn start_rerun(
    st: &Arc<State>,
    db: &mut Db,
    id: &str,
    request_id: &str,
    refs_set: Option<u32>,
    refs_add: u32,
    submit: &mut Option<SubmitReq>,
) {
    let old_pins;
    let token;
    {
        let j = db.jobs.get_mut(id).expect("job exists");
        // the old run stops now and frees the GPU (before the test hold lets it continue)
        cancel_engine(&db.queue, j);
        reset_stream(j, request_id);
        j.timings_ms.clear();
        j.publish(Kind::Restarted);
        if let Some(h) = &st.hold {
            h.release(&run_key(id, j.run_token));
        }
        j.run_token += 1;
        token = j.run_token;
        j.submitted = false;
        j.engine_stream = false;
        j.started = false;
        match refs_set {
            Some(v) => j.refs = v,
            None => j.refs += refs_add,
        }
        old_pins = std::mem::take(&mut j.pins);
        let image_sha = j.image_sha.clone();
        if let Some(sha) = &image_sha {
            pin_blob(st, j, sha);
        }
        j.queue_position = None;
        if !db.pending.iter().any(|x| x == id) {
            db.enqueue_counter += 1;
            let seq = db.enqueue_counter;
            j.seq_enqueued = seq;
            db.pending.push(id.to_string());
        }
    }
    unpin_all(st, old_pins);
    let opts = db.jobs[id].opts.clone();
    let prev = previous_lines_for(db, id, st);
    let page_opts = to_engine_options(&opts, prev);
    *submit = Some(SubmitReq {
        job_id: id.to_string(),
        token,
        bytes: None,
        image_sha: db.jobs[id].image_sha.clone(),
        page_opts,
    });
}

/// Mark a non-terminal job failed/cancelled, emit its terminal failed event, unpin its blobs and
/// drop it from the pending queue (does not call requeue; callers do).
#[allow(clippy::too_many_arguments)]
fn fail_job_code(
    st: &State,
    db: &mut Db,
    id: &str,
    code: &str,
    message: &str,
    stage: Option<String>,
    state: &'static str,
    request_id: Option<&str>,
) {
    let mut pins = Vec::new();
    let mut found = false;
    if let Some(j) = db.jobs.get_mut(id)
        && !terminal(j.state)
    {
        found = true;
        if let Some(r) = request_id {
            j.request_id = r.to_string();
        }
        let rid = j.request_id.clone();
        j.state = state;
        j.queue_position = None;
        let e = ErrorObj::new(code, message, stage, &rid);
        j.error = Some(e.clone());
        emit(j, "failed", json!({"error": e}));
        cancel_engine(&db.queue, j);
        if let Some(h) = &st.hold {
            h.release(&run_key(id, j.run_token));
        }
        j.run_token += 1;
        j.submitted = false;
        j.engine_stream = false;
        j.started = false;
        pins = std::mem::take(&mut j.pins);
    }
    if found {
        db.pending.retain(|x| x != id);
        unpin_all(st, pins);
    }
}

fn create_url_job(
    st: &Arc<State>,
    url: &str,
    headers: &[(String, String)],
    req: &CreateRequest,
    request_id: &str,
) -> Result<(u16, CreateResp), ApiError> {
    let url_id = url_job_id(url, &req.options, &st.engine_version);
    enum Start {
        Return(u16, CreateResp),
        Fetch { token: u64, created: bool },
    }
    let start = {
        let mut db = st.db.lock().expect("state lock");
        let mut submit = None;
        let existing = if db.jobs.contains_key(&url_id) {
            Some(url_id.clone())
        } else {
            db.aliases.get(&url_id).cloned()
        };

        match existing {
            Some(target_id)
                if db
                    .jobs
                    .get(&target_id)
                    .map(|j| j.image_sha.is_some() || j.forward.is_some())
                    .unwrap_or(false) =>
            {
                let tid = resolve_id(&db, &target_id).unwrap_or(target_id.clone());
                let (sha, size) = {
                    let j = db.jobs.get(&tid).expect("target job exists");
                    (
                        j.image_sha.clone().unwrap_or_default(),
                        j.size.unwrap_or([0, 0]),
                    )
                };
                let r = post_job(
                    st,
                    &mut db,
                    &tid,
                    &sha,
                    size,
                    &req.options,
                    &req.context,
                    req.force,
                    req.priority_stream,
                    request_id,
                    &mut submit,
                )?;
                if let Some(s) = submit.take() {
                    let _ = st.submit_tx.send(s);
                }
                Start::Return(r.0, r.1)
            }
            Some(target_id)
                if db
                    .jobs
                    .get(&target_id)
                    .map(|j| !terminal(j.state) && j.image_sha.is_none() && j.forward.is_none())
                    .unwrap_or(false) =>
            {
                // fetch in progress: join it
                let j = db.jobs.get_mut(&target_id).expect("fetch job");
                j.refs += 1;
                j.force_pending = j.force_pending || req.force;
                apply_ctx(j, &req.context);
                hold_priority(j, req.priority_stream, st);
                let st_name = j.state;
                let resp = CreateResp {
                    id: target_id.clone(),
                    state: st_name,
                    result: None,
                };
                requeue(&mut db);
                Start::Return(200, resp)
            }
            _ => {
                // new fetch job (or the previous one failed/cancelled: start over)
                admit(st, &db)?;
                let created = existing.is_none();
                db.enqueue_counter += 1;
                let seq = db.enqueue_counter;
                let mut j = Job::new(
                    url_id.clone(),
                    None,
                    None,
                    req.options.clone(),
                    request_id,
                    seq,
                    &st.jobs,
                );
                j.url = Some(url.to_string());
                j.force_pending = req.force;
                j.refs = 1;
                j.state = "running";
                j.stage = Some("fetch".into());
                j.started = true;
                apply_ctx(&mut j, &req.context);
                hold_priority(&mut j, req.priority_stream, st);
                j.publish_created();
                emit(
                    &mut j,
                    "stage",
                    json!({"stage": "fetch", "queue_position": null}),
                );
                let token = j.run_token;
                db.jobs.insert(url_id.clone(), j);
                if created {
                    db.aliases.insert(url_id.clone(), url_id.clone());
                }
                st.notify();
                Start::Fetch { token, created }
            }
        }
    };
    match start {
        Start::Return(status, resp) => {
            st.notify();
            Ok((status, resp))
        }
        Start::Fetch { token, created } => {
            crate::fetch::spawn_fetch(
                st.clone(),
                url_id.clone(),
                token,
                url.to_string(),
                headers.to_vec(),
            );
            Ok((
                if created { 201 } else { 200 },
                CreateResp {
                    id: url_id,
                    state: "running",
                    result: None,
                },
            ))
        }
    }
}

/// Called by the fetch thread when the download succeeded or failed.
pub(crate) fn complete_fetch(
    st: &Arc<State>,
    url_id: &str,
    token: u64,
    result: Result<Vec<u8>, (&'static str, String)>,
) {
    let data = match result {
        Err((code, msg)) => {
            let mut db = st.db.lock().expect("state lock");
            let ok = db
                .jobs
                .get(url_id)
                .map(|j| {
                    j.run_token == token
                        && !terminal(j.state)
                        && j.image_sha.is_none()
                        && j.forward.is_none()
                })
                .unwrap_or(false);
            if ok {
                fail_job_code(
                    st,
                    &mut db,
                    url_id,
                    code,
                    &msg,
                    Some("fetch".to_string()),
                    "failed",
                    None,
                );
                requeue(&mut db);
            }
            drop(db);
            st.notify();
            return;
        }
        Ok(d) => d,
    };
    let sha = sha256_hex(&data);
    let size = match image_size(&data) {
        Some(s) => s,
        None => {
            let mut db = st.db.lock().expect("state lock");
            let ok = db
                .jobs
                .get(url_id)
                .map(|j| {
                    j.run_token == token
                        && !terminal(j.state)
                        && j.image_sha.is_none()
                        && j.forward.is_none()
                })
                .unwrap_or(false);
            if ok {
                fail_job_code(
                    st,
                    &mut db,
                    url_id,
                    "fetch_bad_image",
                    "fetched bytes are not a decodable image",
                    Some("fetch".to_string()),
                    "failed",
                    None,
                );
                requeue(&mut db);
            }
            drop(db);
            st.notify();
            return;
        }
    };
    let opts = {
        let db = st.db.lock().expect("state lock");
        match db.jobs.get(url_id) {
            Some(j)
                if j.run_token == token
                    && !terminal(j.state)
                    && j.image_sha.is_none()
                    && j.forward.is_none() =>
            {
                j.opts.clone()
            }
            _ => return,
        }
    };
    let put = match st.blobs.put(&sha, &data) {
        Ok(p) => p,
        Err(e) => {
            let mut db = st.db.lock().expect("state lock");
            let ok = db
                .jobs
                .get(url_id)
                .map(|j| {
                    j.run_token == token
                        && !terminal(j.state)
                        && j.image_sha.is_none()
                        && j.forward.is_none()
                })
                .unwrap_or(false);
            if ok {
                fail_job_code(
                    st,
                    &mut db,
                    url_id,
                    "internal",
                    &format!("blob store: {e}"),
                    Some("fetch".to_string()),
                    "failed",
                    None,
                );
                requeue(&mut db);
            }
            drop(db);
            st.notify();
            return;
        }
    };
    if !put.evicted.is_empty() {
        st.prune_evicted(&put.evicted);
    }
    let real = image_job_id(&sha, &opts, &st.engine_version);
    let mut submit: Option<SubmitReq> = None;
    {
        let mut db = st.db.lock().expect("state lock");
        let valid = db
            .jobs
            .get(url_id)
            .map(|j| {
                j.run_token == token
                    && !terminal(j.state)
                    && j.image_sha.is_none()
                    && j.forward.is_none()
            })
            .unwrap_or(false);
        if !valid {
            st.blobs.unpin(&sha);
            return;
        }
        let target_present = db.jobs.contains_key(&real) || db.aliases.contains_key(&real);
        if !target_present {
            // first sight: the fetch job becomes the image job (same job, events kept)
            let mut j = db.jobs.remove(url_id).expect("fetch job exists");
            j.id = real.clone();
            j.publish(Kind::Moved {
                from: url_id.to_string(),
            });
            j.image_sha = Some(sha.clone());
            j.size = Some(size);
            j.state = "queued";
            j.run_token += 1;
            let token_new = j.run_token;
            j.submitted = false;
            j.engine_stream = false;
            j.started = false;
            j.queue_position = None;
            pin_blob(st, &mut j, &sha);
            db.enqueue_counter += 1;
            let seq = db.enqueue_counter;
            j.seq_enqueued = seq;
            db.jobs.insert(real.clone(), j);
            db.aliases.insert(url_id.to_string(), real.clone());
            db.pending.push(real.clone());
            requeue(&mut db);
            let prev = previous_lines_for(&db, &real, st);
            let page_opts = to_engine_options(&opts, prev);
            submit = Some(SubmitReq {
                job_id: real.clone(),
                token: token_new,
                bytes: Some(data),
                image_sha: Some(sha.clone()),
                page_opts,
            });
            index_position(&mut db, &real);
        } else {
            // image already known (upload or another URL): follow that job
            let target_id = resolve_id(&db, &real).unwrap_or_else(|| real.clone());
            let (fj_refs, fj_force, fj_req, fj_watch, fj_pos, fj_depth);
            {
                let fj = db.jobs.get_mut(url_id).expect("fetch job exists");
                fj.forward = Some(target_id.clone());
                fj_refs = fj.refs;
                fj_force = fj.force_pending;
                fj_req = fj.request_id.clone();
                fj_watch = fj.watch_until;
                fj_pos = fj.position.clone();
                fj_depth = fj.depth;
            }
            // update target
            let target_exists = db.jobs.contains_key(&target_id);
            if target_exists {
                {
                    let t = db.jobs.get_mut(&target_id).expect("target");
                    if let Some(p) = &fj_pos {
                        t.position = Some(p.clone());
                    }
                    if let Some(d) = fj_depth {
                        t.depth = Some(d);
                    }
                    t.watch_until = match (t.watch_until, fj_watch) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (a, b) => a.or(b),
                    };
                }
                let t_state = db.jobs[&target_id].state;
                let in_pending = pending_contains(&db, &target_id);
                let t_partial = partial(&db.jobs[&target_id]);
                if t_state == "failed"
                    || t_state == "cancelled"
                    || ((fj_force || t_partial) && t_state == "done")
                {
                    start_rerun(
                        st,
                        &mut db,
                        &target_id,
                        &fj_req,
                        Some(fj_refs),
                        0,
                        &mut submit,
                    );
                } else if fj_force {
                    let _ = in_pending;
                    start_rerun(st, &mut db, &target_id, &fj_req, None, fj_refs, &mut submit);
                } else if t_state != "done" {
                    let t = db.jobs.get_mut(&target_id).expect("target");
                    t.refs += fj_refs;
                }
                requeue(&mut db);
                index_position(&mut db, &target_id);
            } else {
                let msg = format!("forward target {target_id} disappeared");
                {
                    let code = "internal";
                    fail_job_code(
                        st,
                        &mut db,
                        url_id,
                        code,
                        &msg,
                        Some("fetch".to_string()),
                        "failed",
                        None,
                    );
                    requeue(&mut db);
                }
            }
        }
    }
    if let Some(s) = submit.take() {
        let _ = st.submit_tx.send(s);
    }
    st.notify();
}

// ---------------------------------------------------------------- job view / wait / cancel

pub fn job_exists(st: &State, id: &str) -> bool {
    let db = st.db.lock().expect("state lock");
    resolve_id(&db, id).is_some()
}

pub async fn get_job_view(st: &Arc<State>, id: &str, wait_secs: f64) -> Result<Value, ApiError> {
    {
        let db = st.db.lock().expect("state lock");
        if resolve_id(&db, id).is_none() {
            return Err(ApiError::not_found(format!("unknown job {id}")));
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(wait_secs.max(0.0));
    let mut sub = st.changed.subscribe();
    loop {
        let (view, done) = {
            let db = st.db.lock().expect("state lock");
            let rid = resolve_id(&db, id)
                .ok_or_else(|| ApiError::not_found(format!("unknown job {id}")))?;
            let j = db
                .jobs
                .get(&rid)
                .ok_or_else(|| ApiError::not_found(format!("unknown job {id}")))?;
            (view_json(j), terminal(j.state))
        };
        if done || wait_secs <= 0.0 {
            return Ok(view);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Ok(view);
        }
        tokio::select! {
            _ = sub.recv() => {}
            _ = tokio::time::sleep(left) => {
                let db = st.db.lock().expect("state lock");
                let rid = resolve_id(&db, id).ok_or_else(|| ApiError::not_found(format!("unknown job {id}")))?;
                let j = db.jobs.get(&rid).ok_or_else(|| ApiError::not_found(format!("unknown job {id}")))?;
                return Ok(view_json(j));
            }
        }
    }
}

pub fn cancel_job(st: &Arc<State>, id: &str, request_id: &str) -> Result<Value, ApiError> {
    let mut db = st.db.lock().expect("state lock");
    let rid =
        resolve_id(&db, id).ok_or_else(|| ApiError::not_found(format!("unknown job {id}")))?;
    let terminal_now = db.jobs[&rid].state;
    if !terminal(terminal_now) {
        let mut cancel = false;
        {
            let j = db.jobs.get_mut(&rid).expect("job exists");
            j.refs = j.refs.saturating_sub(1);
            if j.refs == 0 {
                cancel = true;
            }
        }
        if cancel {
            let stage = db.jobs[&rid].stage.clone();
            fail_job_code(
                st,
                &mut db,
                &rid,
                "cancelled",
                "cancelled by client",
                stage,
                "cancelled",
                Some(request_id),
            );
            requeue(&mut db);
        }
    }
    let view = view_json(&db.jobs[&rid]);
    drop(db);
    st.notify();
    Ok(view)
}

// ---------------------------------------------------------------- engine bridge

/// Cancel a job for the host (the TUI's Requests tab) whatever its client refs; false when the id
/// is unknown or the job already ended.
pub fn cancel_now(st: &Arc<State>, id: &str) -> bool {
    let mut db = st.db.lock().expect("state lock");
    let Some(rid) = resolve_id(&db, id) else {
        return false;
    };
    if terminal(db.jobs[&rid].state) {
        return false;
    }
    if let Some(j) = db.jobs.get_mut(&rid) {
        j.refs = 0;
    }
    let stage = db.jobs[&rid].stage.clone();
    fail_job_code(
        st,
        &mut db,
        &rid,
        "cancelled",
        "cancelled by the host",
        stage,
        "cancelled",
        None,
    );
    requeue(&mut db);
    drop(db);
    st.notify();
    true
}

fn bridge(st: Arc<State>, id: String, token: u64, rx: std::sync::mpsc::Receiver<EngEvent>) {
    let mut blocks_seen = 0usize;
    while let Ok(ev) = rx.recv() {
        // E1: a restarted/cancelled run was stopped in the engine (GpuQueue::cancel) and emits
        // nothing after that; only events already buffered can remain. Stop bridging at once
        // instead of draining a stale run.
        let current = {
            let db = st.db.lock().expect("state lock");
            db.jobs
                .get(&id)
                .map(|j| j.run_token == token && !terminal(j.state))
                .unwrap_or(false)
        };
        if !current {
            return;
        }
        match ev {
            EngEvent::Stage(s) => {
                let mut valid = false;
                {
                    let mut db = st.db.lock().expect("state lock");
                    if let Some(j) = db.jobs.get_mut(&id)
                        && j.run_token == token
                        && !terminal(j.state)
                    {
                        valid = true;
                        if j.state == "queued" {
                            j.state = "running";
                            j.queue_position = Some(0);
                        }
                        j.stage = Some(s.as_str().to_string());
                        emit(
                            j,
                            "stage",
                            json!({"stage": s.as_str(), "queue_position": 0}),
                        );
                    }
                    if valid && db.pending.iter().any(|x| x == &id) {
                        db.pending.retain(|x| x != &id);
                        requeue(&mut db);
                    }
                    // --test-hooks --fail-stage: the job fails when it reaches that stage
                    if valid && st.hooks.fail_stage.as_deref() == Some(s.as_str()) {
                        let code = st
                            .hooks
                            .fail_code
                            .clone()
                            .unwrap_or_else(|| "internal".into());
                        fail_job_code(
                            &st,
                            &mut db,
                            &id,
                            &code,
                            &format!("injected failure at {}", s.as_str()),
                            Some(s.as_str().to_string()),
                            "failed",
                            None,
                        );
                        requeue(&mut db);
                        drop(db);
                        st.notify();
                        continue;
                    }
                    if valid && s == Stage::Translate {
                        // context is chosen when translate starts (P1g wait_ms = 0: no waiting)
                        let cu = context_used_for(&db, &id, &st);
                        if let Some(j) = db.jobs.get_mut(&id) {
                            j.context_used = Some(cu);
                        }
                    }
                }
                if valid {
                    st.notify();
                }
            }
            EngEvent::Blocks(blocks) => {
                blocks_seen += 1;
                let vals = match serde_json::to_value(&blocks) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let mut valid = false;
                let mut need_ctx = false;
                {
                    let mut db = st.db.lock().expect("state lock");
                    if let Some(j) = db.jobs.get_mut(&id)
                        && j.run_token == token
                        && !terminal(j.state)
                    {
                        valid = true;
                        j.blocks = match &vals {
                            Value::Array(a) => a.clone(),
                            _ => Vec::new(),
                        };
                        let has_ocr = j.opts.stages.iter().any(|x| x == "ocr");
                        let has_tr = j.opts.stages.iter().any(|x| x == "translate");
                        if blocks_seen >= 2 && has_ocr {
                            j.ocr_done = true;
                        }
                        if blocks_seen >= 3 && has_ocr && has_tr && !j.translate_done {
                            j.translate_done = true;
                            need_ctx = true;
                        }
                        emit(j, "blocks", json!({"blocks": vals}));
                    }
                }
                if !valid {
                    continue;
                }
                if need_ctx {
                    let cu = {
                        let db = st.db.lock().expect("state lock");
                        context_used_for(&db, &id, &st)
                    };
                    let mut db = st.db.lock().expect("state lock");
                    if let Some(j) = db.jobs.get_mut(&id)
                        && j.run_token == token
                        && !terminal(j.state)
                    {
                        j.context_used = Some(cu);
                    }
                }
                st.notify();
            }
            EngEvent::Patch(p) => {
                let layer = match p.layer {
                    Layer::Plate => "plate",
                    Layer::Text => "text",
                    Layer::Sfx => "sfx",
                };
                let (format, quality) = {
                    let db = st.db.lock().expect("state lock");
                    match db.jobs.get(&id) {
                        Some(j) if j.run_token == token && !terminal(j.state) => {
                            (j.opts.format.clone(), j.opts.quality)
                        }
                        _ => continue,
                    }
                };
                let bytes = match encode_image(&p.image, &format, quality) {
                    Ok(b) => b,
                    Err(e) => {
                        fail_from_bridge(&st, &id, token, &format!("patch encode: {e}"));
                        continue;
                    }
                };
                let sha = sha256_hex(&bytes);
                match st.blobs.put(&sha, &bytes) {
                    Ok(put) => {
                        if !put.evicted.is_empty() {
                            st.prune_evicted(&put.evicted);
                        }
                    }
                    Err(e) => {
                        fail_from_bridge(&st, &id, token, &format!("blob store: {e}"));
                        continue;
                    }
                }
                let pv = json!({"seq": p.seq, "rect": p.rect, "layer": layer, "blob": sha});
                let mut valid = false;
                {
                    let mut db = st.db.lock().expect("state lock");
                    if let Some(j) = db.jobs.get_mut(&id)
                        && j.run_token == token
                        && !terminal(j.state)
                    {
                        valid = true;
                        pin_blob(&st, j, &sha);
                        j.patches.push(pv.clone());
                        emit(j, "patch", pv);
                    }
                }
                if valid {
                    st.notify();
                }
            }
            EngEvent::Done(res) => {
                let opts = {
                    let db = st.db.lock().expect("state lock");
                    match db.jobs.get(&id) {
                        Some(j) if j.run_token == token && !terminal(j.state) => j.opts.clone(),
                        _ => continue,
                    }
                };
                let pr = *res;
                let mut img = pr.image;
                if opts.debug_boxes {
                    let rects: Vec<[i32; 4]> = pr.blocks.iter().map(|b| b.rect).collect();
                    draw_boxes(&mut img, &rects, 3);
                }
                let evicted;
                let sha = match encode_image(&img, &opts.format, opts.quality) {
                    Ok(bytes) => {
                        let sha = sha256_hex(&bytes);
                        match st.blobs.put(&sha, &bytes) {
                            Ok(put) => {
                                evicted = put.evicted;
                                sha
                            }
                            Err(e) => {
                                fail_from_bridge(&st, &id, token, &format!("blob store: {e}"));
                                continue;
                            }
                        }
                    }
                    Err(e) => {
                        fail_from_bridge(&st, &id, token, &format!("result encode: {e}"));
                        continue;
                    }
                };
                if !evicted.is_empty() {
                    st.prune_evicted(&evicted);
                }
                let mut pins: Vec<String> = Vec::new();
                let mut valid = false;
                {
                    let mut db = st.db.lock().expect("state lock");
                    // fallback: a translate job that never reported the stage still gets context_used
                    let ctx_fallback = db
                        .jobs
                        .get(&id)
                        .filter(|j| {
                            j.context_used.is_none()
                                && j.opts.stages.iter().any(|x| x == "translate")
                        })
                        .map(|_| context_used_for(&db, &id, &st));
                    if let Some(j) = db.jobs.get_mut(&id)
                        && j.run_token == token
                        && !terminal(j.state)
                    {
                        valid = true;
                        if ctx_fallback.is_some() {
                            j.context_used = ctx_fallback;
                        }
                        j.state = "done";
                        j.timings_ms = pr
                            .timings_ms
                            .iter()
                            .map(|(k, v)| (k.to_string(), *v))
                            .collect();
                        j.engine_id = None;
                        j.result = Some(sha.clone());
                        j.error = None;
                        j.queue_position = None;
                        j.untranslated =
                            if st.hooks.partial && j.opts.stages.iter().any(|x| x == "translate") {
                                pr.untranslated.max(1)
                            } else {
                                pr.untranslated
                            };
                        let data = done_data(j);
                        emit(j, "done", data);
                        pins.append(&mut j.pins);
                        db.pending.retain(|x| x != &id);
                        requeue(&mut db);
                    }
                }
                if valid {
                    if let Some(pr) = pr.timings_ms.get("total") {
                        tracing::info!(ms = pr.round(), "job done");
                    }
                    unpin_all(&st, pins);
                    st.notify();
                }
            }
            EngEvent::Failed { stage, message } => {
                let mut db = st.db.lock().expect("state lock");
                let ok = db
                    .jobs
                    .get(&id)
                    .map(|j| j.run_token == token && !terminal(j.state))
                    .unwrap_or(false);
                if ok {
                    fail_job_code(
                        &st,
                        &mut db,
                        &id,
                        "internal",
                        &message,
                        stage.map(|s| s.as_str().to_string()),
                        "failed",
                        None,
                    );
                    requeue(&mut db);
                }
                drop(db);
                st.notify();
            }
        }
    }
    // Channel closed: a still-active job never produced a terminal event.
    let mut db = st.db.lock().expect("state lock");
    let active = db
        .jobs
        .get(&id)
        .map(|j| j.run_token == token && !terminal(j.state))
        .unwrap_or(false);
    if active {
        fail_job_code(
            &st,
            &mut db,
            &id,
            "internal",
            "engine ended without a result",
            None,
            "failed",
            None,
        );
        requeue(&mut db);
    }
    drop(db);
    st.notify();
}

fn fail_from_bridge(st: &Arc<State>, id: &str, token: u64, message: &str) {
    let mut db = st.db.lock().expect("state lock");
    let ok = db
        .jobs
        .get(id)
        .map(|j| j.run_token == token && !terminal(j.state))
        .unwrap_or(false);
    if ok {
        fail_job_code(st, &mut db, id, "internal", message, None, "failed", None);
        requeue(&mut db);
    }
    drop(db);
    st.notify();
}

// ---------------------------------------------------------------- SSE

pub struct ChanStream<T> {
    rx: mpsc::Receiver<T>,
}

impl<T> Stream for ChanStream<T> {
    type Item = T;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<T>> {
        self.rx.poll_recv(cx)
    }
}

fn inline_patch(st: &State, v: &mut Value, inline: usize) {
    if inline == 0 {
        return;
    }
    let Some(sha) = v.get("blob").and_then(Value::as_str) else {
        return;
    };
    let sha = sha.to_string();
    let Some(bytes) = st.blobs.peek(&sha) else {
        return;
    };
    if bytes.len() <= inline {
        v["data"] = json!(base64_encode(&bytes));
    }
}

fn apply_inline(st: &State, name: &str, data: &mut Value, inline: usize) {
    if inline == 0 {
        return;
    }
    match name {
        "patch" => inline_patch(st, data, inline),
        "snapshot" => {
            if let Some(arr) = data.get_mut("patches").and_then(Value::as_array_mut) {
                for p in arr.iter_mut() {
                    inline_patch(st, p, inline);
                }
            }
        }
        _ => {}
    }
}

/// Poll the shared job state for one SSE stream. Returns events to send and whether to finish.
#[allow(clippy::too_many_arguments)]
fn sse_poll(
    db: &mut Db,
    original: &str,
    cur: &mut String,
    generation: &mut u64,
    idx: &mut usize,
    snap: &mut bool,
    subscribed: &mut bool,
) -> (Vec<(String, Value)>, bool) {
    let mut out = Vec::new();
    let Some(r) = resolve_id(db, original) else {
        return (out, true);
    };
    let mut do_requeue = false;
    if !*subscribed {
        match db.jobs.get_mut(&r) {
            Some(j) => {
                j.subscribers += 1;
                *subscribed = true;
                *cur = r.clone();
                do_requeue = true;
            }
            None => return (out, true),
        }
    }
    if r != *cur {
        // URL fetch that became its image job: same job object moved, keep the stream going.
        let moved_same = db
            .aliases
            .get(cur.as_str())
            .map(|t| t == &r)
            .unwrap_or(false)
            && !db.jobs.contains_key(cur.as_str());
        if moved_same {
            *cur = r.clone();
        } else {
            if let Some(old) = db.jobs.get_mut(cur.as_str()) {
                old.subscribers = old.subscribers.saturating_sub(1);
            }
            let ok = match db.jobs.get_mut(&r) {
                Some(nj) => {
                    nj.subscribers += 1;
                    *cur = r.clone();
                    *generation = nj.stream_gen;
                    *idx = nj.events.len();
                    *snap = true;
                    true
                }
                None => false,
            };
            if !ok {
                *subscribed = false;
                return (out, true);
            }
            do_requeue = true;
        }
    }
    if do_requeue {
        requeue(db);
    }
    let Some(j) = db.jobs.get_mut(cur.as_str()) else {
        return (out, true);
    };
    if j.stream_gen != *generation {
        *generation = j.stream_gen;
        *idx = j.events.len();
        *snap = true;
    }
    if *snap {
        out.push(("snapshot".to_string(), snapshot_value(j)));
        *snap = false;
        *idx = j.events.len();
        if let Some(te) = terminal_event(j) {
            out.push((te.0.to_string(), te.1));
            return (out, true);
        }
    } else {
        while *idx < j.events.len() {
            let (name, data) = j.events[*idx].clone();
            *idx += 1;
            let term = name == "done" || name == "failed";
            out.push((name, data));
            if term {
                return (out, true);
            }
        }
    }
    (out, false)
}

pub fn sse_stream(
    st: Arc<State>,
    id: String,
    inline: usize,
) -> ChanStream<Result<SseEvent, std::convert::Infallible>> {
    let (tx, rx) = mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(256);
    tokio::spawn(async move {
        let mut sub = st.changed.subscribe();
        let mut cur = id.clone();
        let mut generation = 0u64;
        let mut idx = 0usize;
        let mut snap = true;
        let mut subscribed = false;
        let ping = Duration::from_secs_f64(st.settings.ping_secs.max(0.05));
        let mut next_ping = Instant::now() + ping;
        'outer: loop {
            let (events, done) = {
                let mut db = st.db.lock().expect("state lock");
                sse_poll(
                    &mut db,
                    &id,
                    &mut cur,
                    &mut generation,
                    &mut idx,
                    &mut snap,
                    &mut subscribed,
                )
            };
            for (name, mut data) in events {
                apply_inline(&st, &name, &mut data, inline);
                let json = serde_json::to_string(&data).expect("event json");
                let ev = SseEvent::default().event(name.clone()).data(json);
                if tx.send(Ok(ev)).await.is_err() {
                    break 'outer;
                }
                next_ping = Instant::now() + ping;
            }
            if done {
                break;
            }
            tokio::select! {
                r = sub.recv() => {
                    match r {
                        Ok(()) => {}
                        Err(broadcast::error::RecvError::Lagged(_)) => {}
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(next_ping)) => {
                    let ev = SseEvent::default().comment("ping");
                    if tx.send(Ok(ev)).await.is_err() {
                        break;
                    }
                    next_ping = Instant::now() + ping;
                }
            }
        }
        if subscribed {
            let mut db = st.db.lock().expect("state lock");
            if let Some(j) = db.jobs.get_mut(&cur) {
                j.subscribers = j.subscribers.saturating_sub(1);
            }
            requeue(&mut db);
            drop(db);
            st.notify();
        }
    });
    ChanStream { rx }
}

// ---------------------------------------------------------------- info

pub fn info_json(st: &State) -> Value {
    let s = &st.settings;
    json!({
        "protocol": crate::config::PROTOCOL,
        "server": s.server_name,
        "device": s.device,
        "languages": {"source": s.languages_source, "target": s.languages_target},
        "formats": s.formats,
        "stages": STAGES,
        "defaults": {
            "source_lang": s.defaults.source_lang,
            "target_lang": s.defaults.target_lang,
            "format": s.defaults.format,
            "quality": s.defaults.quality,
            "instructions": s.defaults.instructions,
            "vision": s.defaults.vision,
        },
        "server_fetch": s.server_fetch,
        "context": {
            "default_depth": s.context.default_depth,
            "max_depth": s.context.max_depth,
            "kinds": s.context.kinds,
            "lookahead": s.context.lookahead,
            "batch": s.context.batch,
            "wait_ms": s.context.wait_ms,
        },
        "models": s.models,
        "max_upload_bytes": s.max_upload_bytes,
        "max_wait_s": s.max_wait_s,
        "max_inline_bytes": s.max_inline_bytes,
    })
}

#[cfg(test)]
mod context_walk_tests {
    use super::{CONTEXT_EMPTY_SKIP_MAX, Neighbour, Neighbour::*, walk_context};

    fn run(depth: u32, pages: Vec<Neighbour<u32>>) -> (Vec<u32>, usize) {
        let mut it = pages.into_iter();
        let mut calls = 0;
        let out = walk_context(depth, || {
            calls += 1;
            it.next()
        });
        (out, calls)
    }

    #[test]
    fn empty_pages_do_not_consume_a_slot() {
        assert_eq!(run(1, vec![Empty, Empty, Use(3), Use(4)]).0, vec![3]);
        assert_eq!(run(2, vec![Use(1), Empty, Use(3), Use(4)]).0, vec![1, 3]);
    }

    #[test]
    fn missing_pages_consume_a_slot() {
        assert_eq!(run(1, vec![Missing, Use(2)]).0, Vec::<u32>::new());
        assert_eq!(run(2, vec![Missing, Empty, Use(3), Use(4)]).0, vec![3]);
    }

    #[test]
    fn depth_zero_and_series_start() {
        assert_eq!(run(0, vec![Use(1)]), (vec![], 0));
        assert_eq!(run(3, vec![Use(1)]).0, vec![1]);
    }

    #[test]
    fn walk_over_empty_pages_is_bounded() {
        let (out, calls) = run(1, (0..1000).map(|_| Empty).collect());
        assert!(out.is_empty());
        assert_eq!(calls as u32, 1 + CONTEXT_EMPTY_SKIP_MAX);
    }
}
