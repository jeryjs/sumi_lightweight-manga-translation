//! Single-owner GPU queue (P0b/P1b saw OOM under parallel load): one worker thread owns
//! every model session and runs GPU phases strictly one page at a time. Admission control: at
//! most `capacity` jobs wait; more are refused with [`Busy`] (protocol `busy` + Retry-After).
//! Stream jobs (someone is watching) run before background jobs, and local jobs (the host's own
//! pages, [`GpuQueue::submit_local`]) run after both; within each class jobs run in `order`
//! (submit order, or the caller's key via [`GpuQueue::submit_ordered`]).
//!
//! E1: priority is not fixed at submit. [`GpuQueue::promote`] / [`GpuQueue::set_stream`] move a
//! waiting job between the classes (e.g. an SSE subscriber attached to a background job).
//! [`GpuQueue::cancel`] removes a waiting job (its event channel closes without any event) or
//! signals a running one through its [`Cancel`]: delivery and cancellation share one lock, so no
//! event (patch, result, failure) of the job arrives after `cancel` returns, and the runner stops
//! at its next [`Cancel::check`] (stage boundaries, per OCR / lettered block), freeing the GPU.
//!
//! I3c cross-page pipelining, three threads:
//! - `sumi-prep`: CPU preprocess of the next [`AHEAD`] jobs in pick order while the GPU is busy;
//! - `sumi-gpu`: the GPU phase ([`Runner::gpu`]); the pick happens here, so priority never
//!   depends on what was prepared (an unprepared job is prepared inline, as before);
//! - `sumi-post`: CPU post ([`Finish::finish`]: plate, letter, SFX, `done`) of page N while
//!   the GPU runs page N+1. A 1-slot hand-off bounds the GPU to one page ahead of post.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::Result;
use image::RgbImage;
use sumi_log::panic::recoverable;

use crate::pipeline::{Cancel, Engine, Event, Finisher, Mid, PageOptions, Stage};

/// Jobs prepared ahead of the GPU (each layout tensor is ~44 MB).
pub const AHEAD: usize = 2;

pub struct JobInput {
    pub id: u64,
    pub image: RgbImage,
    pub options: PageOptions,
    /// Set by [`GpuQueue::cancel`]; runners call [`Cancel::check`] at stage boundaries.
    pub cancel: Cancel,
    /// The span current at submit. The workers enter it around prepare, gpu and finish, so the
    /// job's log events (engine, translator, ONNX Runtime) belong to it.
    pub span: tracing::Span,
}

/// What the workers run; [`Engine`] in production, a fake in tests.
pub trait Runner {
    type Pre: Send + 'static;
    type Mid: Send + 'static;
    type Fin: Finish<Self::Mid> + Send + 'static;
    /// What preparation needs from the loaded runner (D33: the layout input side); taken once
    /// after load and handed to the prep thread.
    type PrepCfg: Clone + Send + 'static;
    fn prep_cfg(&self) -> Self::PrepCfg;
    /// CPU-only preparation; runs on the prep thread (or inline).
    fn prepare(cfg: &Self::PrepCfg, input: &JobInput) -> Self::Pre;
    /// GPU phase. Should return early once `input.cancel` is set (check at stage boundaries);
    /// events emitted after cancellation are dropped by the queue either way.
    fn gpu(
        &mut self,
        input: &JobInput,
        pre: Self::Pre,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Self::Mid>;
    fn stage(&self) -> Option<Stage>;
    /// The post-phase owner, moved to the post thread once at start.
    fn finisher(&mut self) -> Self::Fin;
}

pub trait Finish<M> {
    fn finish(&mut self, input: &JobInput, mid: M, emit: &mut dyn FnMut(Event)) -> Result<()>;
    fn stage(&self) -> Option<Stage>;
}

impl Runner for Engine {
    type Pre = crate::pipeline::Prepared;
    type Mid = Mid;
    type Fin = Finisher;
    type PrepCfg = usize;
    fn prep_cfg(&self) -> usize {
        self.detect.input_side()
    }
    fn prepare(side: &usize, input: &JobInput) -> crate::pipeline::Prepared {
        Engine::prepare(&input.image, *side)
    }
    fn gpu(
        &mut self,
        input: &JobInput,
        pre: crate::pipeline::Prepared,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Mid> {
        Engine::gpu(self, &input.image, pre, &input.options, &input.cancel, emit)
    }
    fn stage(&self) -> Option<Stage> {
        self.stage
    }
    fn finisher(&mut self) -> Finisher {
        self.finish.take().expect("finisher is taken once")
    }
}

impl Finish<Mid> for Finisher {
    fn finish(&mut self, input: &JobInput, mid: Mid, emit: &mut dyn FnMut(Event)) -> Result<()> {
        Finisher::finish(self, &input.image, &input.options, mid, &input.cancel, emit)
    }
    fn stage(&self) -> Option<Stage> {
        Finisher::stage(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy {
    pub queued: usize,
}

/// What [`GpuQueue::cancel`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelOutcome {
    /// It was waiting: removed; its event channel closed without any event.
    Removed,
    /// It was running (GPU phase, hand-off or post): no further events; it stops at its next
    /// check and its channel closes.
    Signalled,
    /// Unknown id, or already finished.
    NotFound,
}

type AnyPre = Box<dyn Any + Send>;

enum Prep {
    Todo,
    Busy,
    Ready(AnyPre),
}

struct Job {
    input: Arc<JobInput>,
    /// pick order within its class (lower first)
    order: u64,
    pre: Prep,
    events: Sender<Event>,
}

/// Priority class of a waiting job, in pick order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Stream,
    Background,
    Local,
}

impl Class {
    fn of(stream: bool) -> Self {
        if stream {
            Class::Stream
        } else {
            Class::Background
        }
    }
}

#[derive(Default)]
struct State {
    stream: VecDeque<Job>,
    background: VecDeque<Job>,
    /// the host's own pages (TUI batches while it serves the API): picked after every API job
    local: VecDeque<Job>,
    /// cancel handles of jobs past the queue (GPU phase, hand-off, post)
    active: HashMap<u64, Cancel>,
    closed: bool,
}

impl State {
    fn waiting(&self) -> usize {
        self.stream.len() + self.background.len() + self.local.len()
    }

    fn class(&mut self, c: Class) -> &mut VecDeque<Job> {
        match c {
            Class::Stream => &mut self.stream,
            Class::Background => &mut self.background,
            Class::Local => &mut self.local,
        }
    }

    fn insert(&mut self, job: Job, c: Class) {
        let q = self.class(c);
        let at = q.partition_point(|j| j.order <= job.order);
        q.insert(at, job);
    }

    /// Waiting jobs in pick order.
    fn iter(&self) -> impl Iterator<Item = &Job> {
        self.stream
            .iter()
            .chain(self.background.iter())
            .chain(self.local.iter())
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut Job> {
        self.stream
            .iter_mut()
            .chain(self.background.iter_mut())
            .chain(self.local.iter_mut())
    }

    fn pop_next(&mut self) -> Option<Job> {
        self.stream
            .pop_front()
            .or_else(|| self.background.pop_front())
            .or_else(|| self.local.pop_front())
    }

    /// Remove a waiting job; returns it and its class.
    fn take(&mut self, id: u64) -> Option<(Job, Class)> {
        for c in [Class::Stream, Class::Background, Class::Local] {
            let q = self.class(c);
            if let Some(i) = q.iter().position(|j| j.input.id == id) {
                return q.remove(i).map(|j| (j, c));
            }
        }
        None
    }
}

type Shared = Arc<(Mutex<State>, Condvar)>;
type PostItem<M> = (Arc<JobInput>, M, Sender<Event>);

pub struct GpuQueue {
    shared: Shared,
    capacity: usize,
    next: AtomicU64,
    worker: Option<JoinHandle<()>>,
    prep: Option<JoinHandle<()>>,
}

fn panic_text(p: Box<dyn Any + Send>) -> String {
    p.downcast_ref::<&str>()
        .copied()
        .or_else(|| p.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("?")
        .to_string()
}

impl GpuQueue {
    /// Start the workers; `make` builds the runner on the GPU thread (model sessions never
    /// cross threads). Returns once the runner loaded, or its load error.
    pub fn start<R, F>(capacity: usize, make: F) -> Result<Self>
    where
        R: Runner + 'static,
        F: FnOnce() -> Result<R> + Send + 'static,
    {
        let shared: Shared = Arc::default();
        let (ready_tx, ready_rx) = sync_channel::<Result<R::PrepCfg>>(1);
        let s = shared.clone();
        let worker = std::thread::Builder::new()
            .name("sumi-gpu".into())
            .spawn(move || {
                let mut runner = match make() {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let fin = runner.finisher();
                let (post_tx, post_rx) = sync_channel::<PostItem<R::Mid>>(1);
                let ps = s.clone();
                let post = match std::thread::Builder::new()
                    .name("sumi-post".into())
                    .spawn(move || post_loop(fin, post_rx, &ps))
                {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.into()));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(runner.prep_cfg()));
                work(&s, &mut runner, &post_tx);
                drop(post_tx);
                let _ = post.join();
            })?;
        let pcfg = ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("GPU worker died while loading"))??;
        let s = shared.clone();
        let prep = std::thread::Builder::new()
            .name("sumi-prep".into())
            .spawn(move || prep_loop(&s, move |i| Box::new(R::prepare(&pcfg, i)) as AnyPre))?;
        Ok(Self {
            shared,
            capacity,
            next: AtomicU64::new(1),
            worker: Some(worker),
            prep: Some(prep),
        })
    }

    /// Jobs waiting (not counting the running one).
    pub fn queued(&self) -> usize {
        self.shared.0.lock().expect("queue lock").waiting()
    }

    /// Queue a page; events arrive on the returned receiver, ending with `Done` or `Failed`
    /// (or the channel closes without a terminal event after [`GpuQueue::cancel`]).
    pub fn submit(
        &self,
        image: RgbImage,
        options: PageOptions,
        stream: bool,
    ) -> Result<(u64, Receiver<Event>), Busy> {
        self.push(image, options, Class::of(stream), None)
    }

    /// Queue a page of the host itself (the TUI's own batch while it serves the API). Local
    /// jobs run after every stream and background job, so API clients never wait for them.
    pub fn submit_local(
        &self,
        image: RgbImage,
        options: PageOptions,
    ) -> Result<(u64, Receiver<Event>), Busy> {
        self.push(image, options, Class::Local, None)
    }

    /// Stop taking work: refuse new jobs, drop every waiting job (its event channel closes
    /// without an event) and stop the running ones at their next check. Dropping the queue
    /// afterwards joins the workers promptly and frees the models.
    pub fn close(&self) {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().expect("queue lock");
        st.closed = true;
        let s = &mut *st;
        let waiting: Vec<Job> = s
            .stream
            .drain(..)
            .chain(s.background.drain(..))
            .chain(s.local.drain(..))
            .collect();
        for j in &waiting {
            j.input.cancel.cancel();
        }
        for c in s.active.values() {
            c.cancel();
        }
        drop(st);
        cv.notify_all();
        drop(waiting);
    }

    /// Like [`GpuQueue::submit`], but picked by `order` within its class instead of submit
    /// order, so a caller with its own queue (the server) keeps both orders identical and a
    /// restarted job keeps its place. Use one key sequence per queue.
    pub fn submit_ordered(
        &self,
        image: RgbImage,
        options: PageOptions,
        stream: bool,
        order: u64,
    ) -> Result<(u64, Receiver<Event>), Busy> {
        self.push(image, options, Class::of(stream), Some(order))
    }

    fn push(
        &self,
        image: RgbImage,
        options: PageOptions,
        class: Class,
        order: Option<u64>,
    ) -> Result<(u64, Receiver<Event>), Busy> {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().expect("queue lock");
        let queued = st.waiting();
        if queued >= self.capacity || st.closed {
            return Err(Busy { queued });
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = channel();
        let job = Job {
            input: Arc::new(JobInput {
                id,
                image,
                options,
                cancel: Cancel::default(),
                span: tracing::Span::current(),
            }),
            order: order.unwrap_or(id),
            pre: Prep::Todo,
            events: tx,
        };
        st.insert(job, class);
        cv.notify_all();
        Ok((id, rx))
    }

    /// Cancel a job: a waiting one is removed, a running one stops at its next check and frees
    /// the GPU. Either way no event of it is delivered after this returns.
    pub fn cancel(&self, id: u64) -> CancelOutcome {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().expect("queue lock");
        if let Some((job, _)) = st.take(id) {
            job.input.cancel.cancel();
            drop(st);
            cv.notify_all();
            return CancelOutcome::Removed;
        }
        match st.active.get(&id) {
            Some(c) => {
                c.cancel();
                CancelOutcome::Signalled
            }
            None => CancelOutcome::NotFound,
        }
    }

    /// Move a waiting job to the stream (`true`) or background class, keeping its `order`.
    /// Returns false if it is not waiting (running, finished or unknown) or is a local job.
    pub fn set_stream(&self, id: u64, stream: bool) -> bool {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().expect("queue lock");
        match st.take(id) {
            Some((job, Class::Local)) => {
                st.insert(job, Class::Local);
                false
            }
            Some((job, was)) => {
                let c = Class::of(stream);
                st.insert(job, c);
                if was != c {
                    cv.notify_all();
                }
                true
            }
            None => false,
        }
    }

    /// Raise a waiting job to stream priority (an SSE subscriber attached).
    pub fn promote(&self, id: u64) -> bool {
        self.set_stream(id, true)
    }

    /// 0-based place of a waiting job in pick order (0 = next); `None` if not waiting.
    pub fn position(&self, id: u64) -> Option<usize> {
        let st = self.shared.0.lock().expect("queue lock");
        st.iter().position(|j| j.input.id == id)
    }
}

/// Prepare the first [`AHEAD`] waiting jobs in pick order.
fn prep_loop(shared: &Shared, prepare: impl Fn(&JobInput) -> AnyPre) {
    let (lock, cv) = &**shared;
    loop {
        let input = {
            let mut st = lock.lock().expect("queue lock");
            loop {
                if st.closed {
                    return;
                }
                if let Some(j) = st
                    .iter_mut()
                    .take(AHEAD)
                    .find(|j| matches!(j.pre, Prep::Todo))
                {
                    j.pre = Prep::Busy;
                    break j.input.clone();
                }
                st = cv.wait(st).expect("queue lock");
            }
        };
        let p = {
            let _span = input.span.enter();
            recoverable(AssertUnwindSafe(|| prepare(&input)))
        };
        let mut st = lock.lock().expect("queue lock");
        // a job cancelled meanwhile is gone: its preparation is dropped
        if let Some(j) = st.iter_mut().find(|j| j.input.id == input.id) {
            // a panicking prepare is retried inline by the GPU thread, which reports it
            j.pre = p.map_or(Prep::Todo, Prep::Ready);
        }
        cv.notify_all();
    }
}

/// A job left the queue for good (finished, failed or cancelled).
fn finished(shared: &Shared, id: u64) {
    if let Ok(mut st) = shared.0.lock() {
        st.active.remove(&id);
    }
}

fn work<R: Runner>(shared: &Shared, runner: &mut R, post: &SyncSender<PostItem<R::Mid>>) {
    let (lock, cv) = &**shared;
    loop {
        let job = {
            let mut st = lock.lock().expect("queue lock");
            loop {
                let front_busy = st.iter().next().map(|j| matches!(j.pre, Prep::Busy));
                match front_busy {
                    // being prepared: wait (re-picks if a stream job arrives meanwhile)
                    Some(true) => {}
                    Some(false) => {
                        let j = st.pop_next().expect("front exists");
                        st.active.insert(j.input.id, j.input.cancel.clone());
                        break j;
                    }
                    None if st.closed => return,
                    None => {}
                }
                st = cv.wait(st).expect("queue lock");
            }
        };
        cv.notify_all();
        let Job {
            input, pre, events, ..
        } = job;
        let cancel = input.cancel.clone();
        let span = input.span.clone();
        let _span = span.enter();
        let res = {
            let mut emit = |e: Event| {
                cancel.send(&events, e);
            };
            recoverable(AssertUnwindSafe(|| {
                let pre = match pre {
                    Prep::Ready(b) => *b
                        .downcast::<R::Pre>()
                        .map_err(|_| anyhow::anyhow!("prepared input has the wrong type"))?,
                    _ => R::prepare(&runner.prep_cfg(), &input),
                };
                runner.gpu(&input, pre, &mut emit)
            }))
        };
        if cancel.is_cancelled() {
            // the GPU is free now; nothing more is reported and the channel closes
            finished(shared, input.id);
            continue;
        }
        let failed = match res {
            Ok(Ok(mid)) => post
                .send((input.clone(), mid, events.clone()))
                .err()
                .map(|_| "post thread stopped".to_string()),
            Ok(Err(e)) => Some(format!("{e:#}")),
            Err(p) => Some(format!("engine panicked: {}", panic_text(p))),
        };
        if let Some(message) = failed {
            tracing::warn!(
                stage = runner.stage().map(|s| s.as_str()),
                error = %message,
                "page failed"
            );
            cancel.send(
                &events,
                Event::Failed {
                    stage: runner.stage(),
                    message,
                },
            );
            finished(shared, input.id);
        }
    }
}

fn post_loop<M, F: Finish<M>>(mut fin: F, rx: Receiver<PostItem<M>>, shared: &Shared) {
    for (input, mid, events) in rx {
        let cancel = input.cancel.clone();
        let _span = input.span.enter();
        // cancelled while waiting for post: skip the work entirely
        if !cancel.is_cancelled() {
            let res = {
                let mut emit = |e: Event| {
                    cancel.send(&events, e);
                };
                recoverable(AssertUnwindSafe(|| fin.finish(&input, mid, &mut emit)))
            };
            let failed = match res {
                Ok(Ok(())) => None,
                Ok(Err(e)) => Some(format!("{e:#}")),
                Err(p) => Some(format!("engine panicked: {}", panic_text(p))),
            };
            if let Some(message) = failed {
                tracing::warn!(
                    stage = fin.stage().map(|s| s.as_str()),
                    error = %message,
                    "page failed"
                );
                cancel.send(
                    &events,
                    Event::Failed {
                        stage: fin.stage(),
                        message,
                    },
                );
            }
        }
        finished(shared, input.id);
    }
}

impl Drop for GpuQueue {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            if let Ok(mut st) = lock.lock() {
                st.closed = true;
            }
            cv.notify_all();
        }
        if let Some(p) = self.prep.take() {
            let _ = p.join();
        }
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Blocks on its first job until `gate` is released; records run order.
    struct Fake {
        order: Arc<Mutex<Vec<u64>>>,
        started: SyncSender<()>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    struct FakeFin;

    impl Finish<u64> for FakeFin {
        fn finish(&mut self, _: &JobInput, id: u64, emit: &mut dyn FnMut(Event)) -> Result<()> {
            if id == 5 {
                anyhow::bail!("post boom");
            }
            emit(Event::Stage(Stage::Letter));
            Ok(())
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Letter)
        }
    }

    impl Runner for Fake {
        type Pre = u64;
        type Mid = u64;
        type Fin = FakeFin;
        type PrepCfg = ();
        fn prep_cfg(&self) {}
        fn prepare(_: &(), input: &JobInput) -> u64 {
            input.id * 10
        }
        fn gpu(&mut self, input: &JobInput, pre: u64, emit: &mut dyn FnMut(Event)) -> Result<u64> {
            assert_eq!(pre, input.id * 10);
            if input.id == 1 {
                let _ = self.started.send(());
                let (l, c) = &*self.gate;
                let mut open = l.lock().unwrap();
                while !*open {
                    open = c.wait(open).unwrap();
                }
            }
            self.order.lock().unwrap().push(input.id);
            if input.id == 4 {
                anyhow::bail!("boom");
            }
            emit(Event::Stage(Stage::Detect));
            Ok(input.id)
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Ocr)
        }
        fn finisher(&mut self) -> FakeFin {
            FakeFin
        }
    }

    #[test]
    fn stream_first_admission_failures_and_post() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (started_tx, started_rx) = sync_channel(1);
        let (o, g) = (order.clone(), gate.clone());
        let q = GpuQueue::start(2, move || {
            Ok(Fake {
                order: o,
                started: started_tx,
                gate: g,
            })
        })
        .unwrap();
        let img = || RgbImage::new(1, 1);
        let (_, r1) = q.submit(img(), PageOptions::default(), false).unwrap();
        started_rx.recv().unwrap(); // job 1 is running, queue empty
        let (_, r2) = q.submit(img(), PageOptions::default(), false).unwrap();
        let (_, r3) = q.submit(img(), PageOptions::default(), true).unwrap();
        assert_eq!(q.queued(), 2);
        assert_eq!(
            q.submit(img(), PageOptions::default(), true).unwrap_err(),
            Busy { queued: 2 }
        );
        {
            let (l, c) = &*gate;
            *l.lock().unwrap() = true;
            c.notify_all();
        }
        for r in [&r1, &r2, &r3] {
            // GPU-phase events, then post-phase events, in order on one receiver
            assert!(matches!(r.recv().unwrap(), Event::Stage(Stage::Detect)));
            assert!(matches!(r.recv().unwrap(), Event::Stage(Stage::Letter)));
        }
        // stream job 3 overtook background job 2
        assert_eq!(*order.lock().unwrap(), [1, 3, 2]);
        let (_, r4) = q.submit(img(), PageOptions::default(), false).unwrap();
        match r4.recv().unwrap() {
            Event::Failed { stage, message } => {
                assert_eq!(stage, Some(Stage::Ocr));
                assert!(message.contains("boom"));
            }
            other => panic!("unexpected {other:?}"),
        }
        let (_, r5) = q.submit(img(), PageOptions::default(), false).unwrap();
        assert!(matches!(r5.recv().unwrap(), Event::Stage(Stage::Detect)));
        match r5.recv().unwrap() {
            Event::Failed { stage, message } => {
                assert_eq!(stage, Some(Stage::Letter));
                assert!(message.contains("post boom"));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    // ------------------------------------------------------------ E1: cancel / promote

    type Gate = Arc<(Mutex<bool>, Condvar)>;

    fn wait_gate(g: &Gate) {
        let (l, c) = &**g;
        let mut open = l.lock().unwrap();
        while !*open {
            open = c.wait(open).unwrap();
        }
    }

    fn open_gate(g: &Gate) {
        let (l, c) = &**g;
        *l.lock().unwrap() = true;
        c.notify_all();
    }

    /// GPU phase: reports `('g', id)`, emits detect, blocks on the gate if `id == gpu_hold`,
    /// emits ocr, then checks for cancellation like a stage boundary. Post: reports `('p', id)`,
    /// blocks if `id == post_hold`, emits letter.
    struct Gated {
        seen: Sender<(char, u64)>,
        gpu_hold: u64,
        gate: Gate,
        fin: Option<GatedFin>,
    }

    struct GatedFin {
        seen: Sender<(char, u64)>,
        post_hold: u64,
        gate: Gate,
    }

    impl Finish<u64> for GatedFin {
        fn finish(&mut self, input: &JobInput, id: u64, emit: &mut dyn FnMut(Event)) -> Result<()> {
            let _ = self.seen.send(('p', id));
            if id == self.post_hold {
                wait_gate(&self.gate);
            }
            input.cancel.check()?;
            emit(Event::Stage(Stage::Letter));
            Ok(())
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Letter)
        }
    }

    impl Runner for Gated {
        type Pre = ();
        type Mid = u64;
        type Fin = GatedFin;
        type PrepCfg = ();
        fn prep_cfg(&self) {}
        fn prepare(_: &(), _: &JobInput) {}
        fn gpu(&mut self, input: &JobInput, _: (), emit: &mut dyn FnMut(Event)) -> Result<u64> {
            let _ = self.seen.send(('g', input.id));
            emit(Event::Stage(Stage::Detect));
            if input.id == self.gpu_hold {
                wait_gate(&self.gate);
            }
            emit(Event::Stage(Stage::Ocr)); // dropped by the queue once cancelled
            input.cancel.check()?;
            Ok(input.id)
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Ocr)
        }
        fn finisher(&mut self) -> GatedFin {
            self.fin.take().expect("once")
        }
    }

    fn gated(gpu_hold: u64, post_hold: u64) -> (GpuQueue, Receiver<(char, u64)>, Gate) {
        let gate: Gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (tx, rx) = channel();
        let g = gate.clone();
        let q = GpuQueue::start(8, move || {
            Ok(Gated {
                seen: tx.clone(),
                gpu_hold,
                gate: g.clone(),
                fin: Some(GatedFin {
                    seen: tx,
                    post_hold,
                    gate: g,
                }),
            })
        })
        .unwrap();
        (q, rx, gate)
    }

    /// Every event until the channel closes (fails the test after 10 s).
    fn drain(r: &Receiver<Event>) -> Vec<String> {
        let mut out = Vec::new();
        loop {
            match r.recv_timeout(Duration::from_secs(10)) {
                Ok(Event::Stage(s)) => out.push(s.as_str().to_string()),
                Ok(Event::Failed { message, .. }) => out.push(format!("failed: {message}")),
                Ok(other) => out.push(format!("{other:?}")),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return out,
                Err(e) => panic!("channel neither closed nor finished: {e:?} after {out:?}"),
            }
        }
    }

    fn opts() -> PageOptions {
        PageOptions::default()
    }

    fn img() -> RgbImage {
        RgbImage::new(1, 1)
    }

    #[test]
    fn local_jobs_run_after_every_api_job() {
        let (q, seen, gate) = gated(1, 0);
        let (_, r1) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        let (l, rl) = q.submit_local(img(), opts()).unwrap();
        let (b, rb) = q.submit(img(), opts(), false).unwrap();
        let (s, rs) = q.submit(img(), opts(), true).unwrap();
        assert_eq!(
            [s, b, l].map(|i| q.position(i)),
            [Some(0), Some(1), Some(2)]
        );
        assert!(
            !q.set_stream(l, true),
            "a local job never joins the API classes"
        );
        assert_eq!(q.position(l), Some(2));
        open_gate(&gate);
        for r in [&r1, &rs, &rb, &rl] {
            assert_eq!(drain(r), ["detect", "ocr", "letter"]);
        }
        let ran: Vec<u64> = seen
            .try_iter()
            .filter(|x| x.0 == 'g')
            .map(|x| x.1)
            .collect();
        assert_eq!(ran, [s, b, l]);
    }

    #[test]
    fn close_drops_waiting_jobs_and_refuses_new_ones() {
        let (q, seen, gate) = gated(1, 0);
        let (_, r1) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        let (_, r2) = q.submit(img(), opts(), true).unwrap();
        let (_, r3) = q.submit_local(img(), opts()).unwrap();
        q.close();
        assert_eq!(q.queued(), 0);
        assert!(r2.recv().is_err() && r3.recv().is_err());
        assert!(q.submit(img(), opts(), true).is_err());
        open_gate(&gate);
        // the running job was cancelled: it ends without a terminal event
        let ev = drain(&r1);
        assert!(!ev.iter().any(|e| e.starts_with("Done")), "{ev:?}");
        let t = Instant::now();
        drop(q);
        assert!(t.elapsed() < Duration::from_secs(5), "workers joined");
    }

    #[test]
    fn cancel_queued_removes_it_without_events() {
        let (q, seen, gate) = gated(1, 0);
        let (_, r1) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        let (id2, r2) = q.submit(img(), opts(), false).unwrap();
        let (_, r3) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(q.cancel(id2), CancelOutcome::Removed);
        assert_eq!(q.queued(), 1);
        assert!(
            r2.recv().is_err(),
            "a removed job's channel closes with no event"
        );
        open_gate(&gate);
        assert_eq!(drain(&r1), ["detect", "ocr", "letter"]);
        assert_eq!(drain(&r3), ["detect", "ocr", "letter"]);
        let ran: Vec<u64> = seen
            .try_iter()
            .filter(|s| s.0 == 'g')
            .map(|s| s.1)
            .collect();
        assert_eq!(ran, [3], "job 2 never reached the GPU");
        assert_eq!(q.cancel(id2), CancelOutcome::NotFound);
    }

    #[test]
    fn cancel_running_stops_at_next_check_and_frees_the_gpu() {
        let (q, seen, gate) = gated(1, 0);
        let (id1, r1) = q.submit(img(), opts(), false).unwrap();
        let (_, r2) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        assert!(matches!(r1.recv().unwrap(), Event::Stage(Stage::Detect)));
        assert_eq!(q.cancel(id1), CancelOutcome::Signalled);
        let t = Instant::now();
        open_gate(&gate);
        // ocr (emitted after cancel), post and any failure are all suppressed
        assert_eq!(drain(&r1), Vec::<String>::new());
        assert_eq!(seen.recv().unwrap(), ('g', 2), "job 1 never reached post");
        let free = t.elapsed();
        assert_eq!(drain(&r2), ["detect", "ocr", "letter"]);
        assert!(
            free < Duration::from_secs(1),
            "cancel -> next job took {free:?}"
        );
        assert_eq!(q.cancel(id1), CancelOutcome::NotFound);
    }

    #[test]
    fn cancel_in_post_emits_nothing_more() {
        let (q, seen, gate) = gated(0, 1);
        let (id1, r1) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        assert_eq!(seen.recv().unwrap(), ('p', 1));
        assert_eq!(q.cancel(id1), CancelOutcome::Signalled);
        open_gate(&gate);
        assert_eq!(
            drain(&r1),
            ["detect", "ocr"],
            "no letter/done/failed after cancel"
        );
        let (_, r2) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(drain(&r2), ["detect", "ocr", "letter"]);
    }

    #[test]
    fn promote_and_demote_reorder_waiting_jobs() {
        let (q, seen, gate) = gated(1, 0);
        let (_, r1) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        let (i2, r2) = q.submit(img(), opts(), false).unwrap();
        let (i3, r3) = q.submit(img(), opts(), false).unwrap();
        let (i4, r4) = q.submit(img(), opts(), false).unwrap();
        assert_eq!(q.position(i4), Some(2));
        assert!(q.promote(i4));
        assert_eq!(
            [i4, i2, i3].map(|i| q.position(i)),
            [Some(0), Some(1), Some(2)]
        );
        assert!(q.set_stream(i4, false)); // demoted: back to its submit-order place
        assert_eq!(
            [i2, i3, i4].map(|i| q.position(i)),
            [Some(0), Some(1), Some(2)]
        );
        assert!(q.promote(i3));
        assert!(q.promote(i3)); // idempotent
        assert_eq!(q.position(i3), Some(0));
        open_gate(&gate);
        for r in [&r1, &r2, &r3, &r4] {
            assert_eq!(drain(r), ["detect", "ocr", "letter"]);
        }
        let ran: Vec<u64> = seen
            .try_iter()
            .filter(|s| s.0 == 'g')
            .map(|s| s.1)
            .collect();
        assert_eq!(ran, [i3, i2, i4]);
        assert!(!q.promote(i2), "finished jobs are not waiting");
    }

    #[test]
    fn submit_ordered_keeps_the_callers_order() {
        let (q, seen, gate) = gated(1, 0);
        let (_, r1) = q.submit_ordered(img(), opts(), false, 1).unwrap();
        assert_eq!(seen.recv().unwrap(), ('g', 1));
        let (a, ra) = q.submit_ordered(img(), opts(), false, 20).unwrap();
        let (b, rb) = q.submit_ordered(img(), opts(), false, 10).unwrap(); // a restart keeps its place
        let (c, rc) = q.submit_ordered(img(), opts(), true, 30).unwrap();
        assert_eq!(
            [c, b, a].map(|i| q.position(i)),
            [Some(0), Some(1), Some(2)]
        );
        open_gate(&gate);
        for r in [&r1, &ra, &rb, &rc] {
            assert_eq!(drain(r), ["detect", "ocr", "letter"]);
        }
        let ran: Vec<u64> = seen
            .try_iter()
            .filter(|s| s.0 == 'g')
            .map(|s| s.1)
            .collect();
        assert_eq!(ran, [c, b, a]);
    }

    // ------------------------------------------------------------ job span attribution

    /// One process-wide subscriber for this test binary (the workers log on their own threads).
    fn test_ring() -> Arc<sumi_log::Ring> {
        use std::sync::OnceLock;
        use tracing_subscriber::prelude::*;
        static RING: OnceLock<Arc<sumi_log::Ring>> = OnceLock::new();
        RING.get_or_init(|| {
            let ring = sumi_log::Ring::new(10_000);
            tracing_subscriber::registry()
                .with(sumi_log::RingLayer::new(ring.clone()))
                .init();
            sumi_log::panic::install();
            ring
        })
        .clone()
    }

    struct Spy;
    struct SpyFin;

    impl Finish<u64> for SpyFin {
        fn finish(&mut self, _: &JobInput, _: u64, _: &mut dyn FnMut(Event)) -> Result<()> {
            tracing::info!("post event");
            Ok(())
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Letter)
        }
    }

    impl Runner for Spy {
        type Pre = ();
        type Mid = u64;
        type Fin = SpyFin;
        type PrepCfg = ();
        fn prep_cfg(&self) {}
        fn prepare(_: &(), _: &JobInput) {
            tracing::info!("prepare event");
        }
        fn gpu(&mut self, input: &JobInput, _: (), _: &mut dyn FnMut(Event)) -> Result<u64> {
            tracing::info!("gpu event");
            if input.id == 2 {
                panic!("spy gpu panic");
            }
            Ok(input.id)
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Ocr)
        }
        fn finisher(&mut self) -> SpyFin {
            SpyFin
        }
    }

    #[test]
    fn workers_run_each_job_inside_its_submit_span() {
        let ring = test_ring();
        let q = GpuQueue::start(4, || Ok(Spy)).unwrap();
        let ok = tracing::info_span!("job", id = "spy-ok");
        let (_, r1) = ok.in_scope(|| q.submit(img(), opts(), false)).unwrap();
        assert!(drain(&r1).is_empty());
        let bad = tracing::info_span!("job", id = "spy-panic");
        let (_, r2) = bad.in_scope(|| q.submit(img(), opts(), false)).unwrap();
        let ev = drain(&r2);
        assert!(
            ev.len() == 1 && ev[0].contains("engine panicked: spy gpu panic"),
            "{ev:?}"
        );
        let msgs = |k: &str| -> Vec<(String, String)> {
            ring.job(k)
                .iter()
                .map(|r| (r.target.clone(), r.message.clone()))
                .collect()
        };
        let okm = msgs("spy-ok");
        for m in ["prepare event", "gpu event", "post event"] {
            assert!(okm.iter().any(|(_, x)| x == m), "{m} missing: {okm:?}");
        }
        let badm = msgs("spy-panic");
        assert!(badm.iter().any(|(_, x)| x == "page failed"), "{badm:?}");
        let p = ring
            .job("spy-panic")
            .into_iter()
            .find(|r| r.target == "panic")
            .expect("the panic is logged under its job");
        assert_eq!(p.message, "spy gpu panic");
        assert_eq!(p.field("recoverable"), Some("true"));
        assert!(!msgs("spy-ok").iter().any(|(_, x)| x.contains("spy gpu")));
    }
}
