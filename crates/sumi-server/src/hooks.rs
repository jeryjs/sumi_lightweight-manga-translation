//! Test hooks (`--test-hooks`): server-side equivalents of the mock's fault injection, plus a
//! GPU hold so timing-sensitive protocol tests are deterministic on the real server. All off
//! by default; `main` rejects every hook flag unless `--test-hooks` is given.

use std::collections::{HashMap, HashSet};
use std::sync::{Condvar, Mutex};

#[derive(Debug, Clone, Default)]
pub struct TestHooks {
    /// every new job (or re-run) is refused with `503 busy` (mock `--busy`)
    pub busy: bool,
    /// server fetch fails with `fetch_<kind>` without touching the network (mock `--fail-fetch`)
    pub fail_fetch: Option<String>,
    /// jobs fail when they reach this stage (mock `--fail-stage`)
    pub fail_stage: Option<String>,
    /// error code for `fail_stage` (mock `--fail-code`, default `internal`)
    pub fail_code: Option<String>,
    /// the first engine run reaching this stage blocks the GPU worker right after announcing
    /// it, until that job run ends by restart (force), cancel or failure: a provably running
    /// job and a provably busy queue, without sleeps.
    pub hold_stage: Option<String>,
    /// every finished translate job reports at least one untranslated line, so it is `partial`
    /// and not reused (mock `--partial`; T3)
    pub partial: bool,
}

/// Key of one protocol run of a job.
pub fn key(job_id: &str, token: u64) -> String {
    format!("{job_id}#{token}")
}

/// One-shot hold (see [`TestHooks::hold_stage`]).
pub struct Hold {
    pub stage: String,
    st: Mutex<HoldState>,
    cv: Condvar,
}

#[derive(Default)]
struct HoldState {
    used: bool,
    /// engine job id -> protocol run key (registered right after submit)
    runs: HashMap<u64, String>,
    /// protocol runs that ended
    released: HashSet<String>,
}

impl Hold {
    pub fn new(stage: String) -> Self {
        Self {
            stage,
            st: Mutex::new(HoldState::default()),
            cv: Condvar::new(),
        }
    }

    /// Map an engine job to its protocol run (the engine may reach the stage before this).
    pub fn register(&self, engine_id: u64, run: String) {
        let mut s = self.st.lock().expect("hold lock");
        s.runs.insert(engine_id, run);
        self.cv.notify_all();
    }

    /// Called on the worker thread after `stage` was emitted for `engine_id`. Blocks the
    /// first engine job that gets here until its protocol run is released.
    pub fn reached(&self, engine_id: u64) {
        let mut s = self.st.lock().expect("hold lock");
        if s.used {
            return;
        }
        s.used = true;
        loop {
            if let Some(k) = s.runs.get(&engine_id)
                && s.released.contains(k)
            {
                return;
            }
            s = self.cv.wait(s).expect("hold lock");
        }
    }

    /// Protocol run `run` ended (restart/cancel/fail): unblock it if it is (or will be) held.
    pub fn release(&self, run: &str) {
        let mut s = self.st.lock().expect("hold lock");
        s.released.insert(run.to_string());
        self.cv.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    #[test]
    fn holds_first_job_until_its_run_is_released() {
        let h = Arc::new(Hold::new("ocr".into()));
        let (tx, rx) = channel();
        let h2 = h.clone();
        // the worker reaches the stage before the job was registered
        let t = std::thread::spawn(move || {
            h2.reached(1);
            tx.send(()).unwrap();
        });
        h.register(1, key("a", 1));
        h.release(&key("a", 2)); // another run of the same job: still held
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());
        h.release(&key("a", 1));
        rx.recv().unwrap();
        t.join().unwrap();
        h.reached(2); // one-shot: later jobs pass
    }

    #[test]
    fn release_before_reach_does_not_block() {
        let h = Hold::new("ocr".into());
        h.register(5, key("b", 3));
        h.release(&key("b", 3));
        h.reached(5);
    }
}
