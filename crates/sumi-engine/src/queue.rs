//! Single-owner GPU queue (P0b/P1b saw OOM under parallel load): one worker thread owns
//! every model session and runs pages strictly one at a time. Admission control: at most
//! `capacity` jobs wait; more are refused with [`Busy`] (protocol `busy` + Retry-After).
//! Stream jobs (someone is watching) run before background jobs, FIFO within each.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use anyhow::Result;
use image::RgbImage;

use crate::pipeline::{Engine, Event, PageOptions, Stage};

pub struct JobInput {
    pub id: u64,
    pub image: RgbImage,
    pub options: PageOptions,
    pub stream: bool,
}

/// What the worker runs; [`Engine`] in production, a fake in tests.
pub trait Runner {
    fn run(&mut self, input: &JobInput, emit: &mut dyn FnMut(Event)) -> Result<()>;
    fn stage(&self) -> Option<Stage>;
}

impl Runner for Engine {
    fn run(&mut self, input: &JobInput, emit: &mut dyn FnMut(Event)) -> Result<()> {
        Engine::run(self, &input.image, &input.options, emit)
    }
    fn stage(&self) -> Option<Stage> {
        self.stage
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Busy {
    pub queued: usize,
}

struct Job {
    input: JobInput,
    events: Sender<Event>,
}

#[derive(Default)]
struct State {
    stream: VecDeque<Job>,
    background: VecDeque<Job>,
    closed: bool,
}

type Shared = Arc<(Mutex<State>, Condvar)>;

pub struct GpuQueue {
    shared: Shared,
    capacity: usize,
    next: AtomicU64,
    worker: Option<JoinHandle<()>>,
}

impl GpuQueue {
    /// Start the worker; `make` builds the runner on the worker thread (model sessions never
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
                    Ok(r) => {
                        let _ = ready_tx.send(Ok(()));
                        r
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                work(&s, &mut runner);
            })?;
        ready_rx
            .recv()
            .map_err(|_| anyhow::anyhow!("GPU worker died while loading"))??;
        Ok(Self {
            shared,
            capacity,
            next: AtomicU64::new(1),
            worker: Some(worker),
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
            input: JobInput {
                id,
                image,
                options,
                stream,
            },
            events: tx,
        };
        if stream {
            st.stream.push_back(job)
        } else {
            st.background.push_back(job)
        }
        cv.notify_one();
        Ok((id, rx))
    }
}

fn work<R: Runner>(shared: &Shared, runner: &mut R) {
    let (lock, cv) = &**shared;
    loop {
        let job = {
            let mut st = lock.lock().expect("queue lock");
            loop {
                if let Some(j) = st.stream.pop_front().or_else(|| st.background.pop_front()) {
                    break j;
                }
                if st.closed {
                    return;
                }
                st = cv.wait(st).expect("queue lock");
            }
        };
        let tx = job.events.clone();
        let mut emit = |e: Event| {
            let _ = tx.send(e);
        };
        let res = catch_unwind(AssertUnwindSafe(|| runner.run(&job.input, &mut emit)));
        let failed = match res {
            Ok(Ok(())) => None,
            Ok(Err(e)) => Some(format!("{e:#}")),
            Err(p) => Some(format!(
                "engine panicked: {}",
                p.downcast_ref::<&str>()
                    .copied()
                    .or_else(|| p.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("?")
            )),
        };
        if let Some(message) = failed {
            let _ = job.events.send(Event::Failed {
                stage: runner.stage(),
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
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::SyncSender;

    /// Blocks on its first job until `gate` is released; records run order.
    struct Fake {
        order: Arc<Mutex<Vec<u64>>>,
        started: SyncSender<()>,
        gate: Arc<(Mutex<bool>, Condvar)>,
    }

    impl Runner for Fake {
        fn run(&mut self, input: &JobInput, emit: &mut dyn FnMut(Event)) -> Result<()> {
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
            Ok(())
        }
        fn stage(&self) -> Option<Stage> {
            Some(Stage::Ocr)
        }
    }

    #[test]
    fn stream_first_admission_and_failures() {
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
            assert!(matches!(r.recv().unwrap(), Event::Stage(Stage::Detect)));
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
    }
}
