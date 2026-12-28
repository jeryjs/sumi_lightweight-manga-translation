//! Single-owner GPU queue (P0b/P1b saw OOM under parallel load): one worker thread owns
//! every model session and runs GPU phases strictly one page at a time. Admission control: at
//! most `capacity` jobs wait; more are refused with [`Busy`] (protocol `busy` + Retry-After).
//! Stream jobs (someone is watching) run before background jobs, FIFO within each.
//!
//! I3c cross-page pipelining, three threads:
//! - `sumi-prep`: CPU preprocess of the next [`AHEAD`] jobs in pick order while the GPU is busy;
//! - `sumi-gpu`: the GPU phase ([`Runner::gpu`]); the pick happens here, so priority never
//!   depends on what was prepared (an unprepared job is prepared inline, as before);
//! - `sumi-post`: CPU post ([`Finish::finish`]: plate, letter, SFX, `done`) of page N while
//!   the GPU runs page N+1. A 1-slot hand-off bounds the GPU to one page ahead of post.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::Result;
use image::RgbImage;

use crate::pipeline::{Engine, Event, Finisher, Mid, PageOptions, Stage};

/// Jobs prepared ahead of the GPU (each layout tensor is ~44 MB).
pub const AHEAD: usize = 2;

pub struct JobInput {
    pub id: u64,
    pub image: RgbImage,
    pub options: PageOptions,
    pub stream: bool,
}

/// What the workers run; [`Engine`] in production, a fake in tests.
pub trait Runner {
    type Pre: Send + 'static;
    type Mid: Send + 'static;
    type Fin: Finish<Self::Mid> + Send + 'static;
    /// CPU-only preparation; runs on the prep thread (or inline).
    fn prepare(input: &JobInput) -> Self::Pre;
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
    type Pre = Vec<f32>;
    type Mid = Mid;
    type Fin = Finisher;
    fn prepare(input: &JobInput) -> Vec<f32> {
        Engine::prepare(&input.image)
    }
    fn gpu(&mut self, input: &JobInput, pre: Vec<f32>, emit: &mut dyn FnMut(Event)) -> Result<Mid> {
        Engine::gpu(self, &input.image, pre, &input.options, emit)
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
        Finisher::finish(self, &input.image, &input.options, mid, emit)
    }
    fn stage(&self) -> Option<Stage> {
        Finisher::stage(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy {
    pub queued: usize,
}

type AnyPre = Box<dyn Any + Send>;

enum Prep {
    Todo,
    Busy,
    Ready(AnyPre),
}

struct Job {
    input: Arc<JobInput>,
    pre: Prep,
    events: Sender<Event>,
}

#[derive(Default)]
struct State {
    stream: VecDeque<Job>,
    background: VecDeque<Job>,
    closed: bool,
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
        let (ready_tx, ready_rx) = sync_channel::<Result<()>>(1);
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
                let post = match std::thread::Builder::new()
                    .name("sumi-post".into())
                    .spawn(move || post_loop(fin, post_rx))
                {
                    Ok(h) => h,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.into()));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                work(&s, &mut runner, &post_tx);
                drop(post_tx);
                let _ = post.join();
            })?;
        ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("GPU worker died while loading"))??;
        let s = shared.clone();
        let prep = std::thread::Builder::new()
            .name("sumi-prep".into())
            .spawn(move || prep_loop(&s, |i| Box::new(R::prepare(i)) as AnyPre))?;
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
        let st = self.shared.0.lock().expect("queue lock");
        st.stream.len() + st.background.len()
    }

    /// Queue a page; events arrive on the returned receiver, ending with `Done` or `Failed`.
    pub fn submit(
        &self,
        image: RgbImage,
        options: PageOptions,
        stream: bool,
    ) -> Result<(u64, Receiver<Event>), Busy> {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().expect("queue lock");
        let queued = st.stream.len() + st.background.len();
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
                stream,
            }),
            pre: Prep::Todo,
            events: tx,
        };
        if stream {
            st.stream.push_back(job)
        } else {
            st.background.push_back(job)
        }
        cv.notify_all();
        Ok((id, rx))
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
                let s = &mut *st;
                if let Some(j) = s
                    .stream
                    .iter_mut()
                    .chain(s.background.iter_mut())
                    .take(AHEAD)
                    .find(|j| matches!(j.pre, Prep::Todo))
                {
                    j.pre = Prep::Busy;
                    break j.input.clone();
                }
                st = cv.wait(st).expect("queue lock");
            }
        };
        let p = catch_unwind(AssertUnwindSafe(|| prepare(&input)));
        let mut st = lock.lock().expect("queue lock");
        let s = &mut *st;
        if let Some(j) = s
            .stream
            .iter_mut()
            .chain(s.background.iter_mut())
            .find(|j| j.input.id == input.id)
        {
            // a panicking prepare is retried inline by the GPU thread, which reports it
            j.pre = p.map_or(Prep::Todo, Prep::Ready);
        }
        cv.notify_all();
    }
}

fn work<R: Runner>(shared: &Shared, runner: &mut R, post: &SyncSender<PostItem<R::Mid>>) {
    let (lock, cv) = &**shared;
    loop {
        let job = {
            let mut st = lock.lock().expect("queue lock");
            loop {
                let front = st.stream.front().or_else(|| st.background.front());
                match front.map(|j| matches!(j.pre, Prep::Busy)) {
                    // being prepared: wait (re-picks if a stream job arrives meanwhile)
                    Some(true) => {}
                    Some(false) => {
                        let j = st.stream.pop_front().or_else(|| st.background.pop_front());
                        break j.expect("front exists");
                    }
                    None if st.closed => return,
                    None => {}
                }
                st = cv.wait(st).expect("queue lock");
            }
        };
        cv.notify_all();
        let Job { input, pre, events } = job;
        let tx = events.clone();
        let mut emit = |e: Event| {
            let _ = tx.send(e);
        };
        let res = catch_unwind(AssertUnwindSafe(|| {
            let pre = match pre {
                Prep::Ready(b) => *b
                    .downcast::<R::Pre>()
                    .map_err(|_| anyhow::anyhow!("prepared input has the wrong type"))?,
                _ => R::prepare(&input),
            };
            runner.gpu(&input, pre, &mut emit)
        }));
        let failed = match res {
            Ok(Ok(mid)) => post
                .send((input, mid, events.clone()))
                .err()
                .map(|_| "post thread stopped".to_string()),
            Ok(Err(e)) => Some(format!("{e:#}")),
            Err(p) => Some(format!("engine panicked: {}", panic_text(p))),
        };
        if let Some(message) = failed {
            let _ = events.send(Event::Failed {
                stage: runner.stage(),
                message,
            });
        }
    }
}

fn post_loop<M, F: Finish<M>>(mut fin: F, rx: Receiver<PostItem<M>>) {
    for (input, mid, events) in rx {
        let tx = events.clone();
        let mut emit = |e: Event| {
            let _ = tx.send(e);
        };
        let res = catch_unwind(AssertUnwindSafe(|| fin.finish(&input, mid, &mut emit)));
        let failed = match res {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(format!("{e:#}")),
            Err(p) => Some(format!("engine panicked: {}", panic_text(p))),
        };
        if let Some(message) = failed {
            let _ = events.send(Event::Failed {
                stage: fin.stage(),
                message,
            });
        }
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
        fn prepare(input: &JobInput) -> u64 {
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
}
