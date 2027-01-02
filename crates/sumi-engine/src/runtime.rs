//! ONNX Runtime for the engine: dynamic ORT load, CUDA EP (heuristic conv search,
//! per-session arena cap) with CPU fallback, cuDNN/CUDA preload over a trimmed DLL set.
//! Patterns follow cli/src/runtime.rs; paths come from [`RuntimeConfig`], never globals.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use ort::environment::Environment;
use ort::ep::ArenaExtendStrategy;
use ort::ep::cuda::{CUDA, ConvAlgorithmSearch};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

/// Convert any ort/display error into anyhow.
pub fn oe(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!(e.to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
}

impl Device {
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Cuda => "cuda",
        }
    }
}

/// Where the runtime DLLs live and how sessions are built.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// ONNX Runtime library (GPU build): onnxruntime.dll / libonnxruntime.so(.N) / .dylib.
    pub ort_dylib: PathBuf,
    /// cuDNN 9 bin directory.
    pub cudnn_bin: Option<PathBuf>,
    /// Extra NVIDIA dirs (cuBLAS etc.); added to the DLL search path.
    pub extra_dll_dirs: Vec<PathBuf>,
    /// CUDA toolkit bin (cudart); auto-detected when None.
    pub cuda_bin: Option<PathBuf>,
    /// Try CUDA at all.
    pub cuda: bool,
    /// CPU intra-op threads per session.
    pub threads: usize,
    /// CPU intra-op threads for the large per-page graphs (detector, inpaint); 0 = auto:
    /// the core count capped at [`HEAVY_THREADS_MAX`], never below `threads`. Small graphs
    /// (OCR crops, translators) get slower past ~8 threads, these keep scaling (E9).
    pub heavy_threads: usize,
    /// ORT intra-op worker threads spin while waiting for work. Faster on an idle machine,
    /// but idle spinning pools steal cores from the other sessions running at the same time.
    pub intra_spin: bool,
    /// Run translate and inpaint one after the other instead of side by side (small CPUs,
    /// where both fight for the same cores).
    pub serial_translate: bool,
    /// CPU threads of the local translator sessions (Fume); 0 = its built-in default.
    pub translate_threads: usize,
    /// CUDA arena cap (MiB, 0 = none) for sessions sumi-runtime builds: the translators (Fume).
    pub translate_mem_mb: usize,
}

impl RuntimeConfig {
    /// Layout used by the CLI: `<root>/runtime/{ort,nvidia/...}`.
    pub fn from_root(root: &Path) -> Self {
        let nv = root.join("runtime").join("nvidia");
        let mut extra = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&nv) {
            for e in rd.flatten() {
                for sub in ["bin", "bin/x86_64"] {
                    let p = e.path().join(sub);
                    if p.is_dir() {
                        extra.push(p);
                    }
                }
            }
        }
        extra.sort();
        Self {
            ort_dylib: sumi_runtime::runtime::ort_in(&root.join("runtime").join("ort")),
            cudnn_bin: Some(nv.join("cudnn").join("bin")).filter(|p| p.is_dir()),
            extra_dll_dirs: extra,
            cuda_bin: None,
            cuda: true,
            // Y1: the fastest cluster's cores, at most 8 (big.LITTLE phones: the big cores only)
            threads: sumi_runtime::hardware::cpu().default_threads(8),
            heavy_threads: 0,
            // Y1: small CPUs (<= 4 logical cores) sleep idle workers and translate before inpaint
            intra_spin: !sumi_runtime::hardware::cpu().small(),
            serial_translate: sumi_runtime::hardware::cpu().small(),
            translate_threads: 0,
            // I3c: Fume (int8) needs ~1.07 GB with no cap, so 1024 never bound; caps < ~1 GB make
            // the CUDA EP arena fail at init and ORT silently drops Fume to CPU (+~65 ms/page).
            translate_mem_mb: 0,
        }
    }
}

/// Stops the ORT call that is running right now (E9): one per engine, shared by every session
/// of it. A job's [`crate::Cancel`] holds it during the job's GPU phase only.
pub struct Interrupt {
    opts: ort::session::RunOptions,
    hit: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for Interrupt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Interrupt")
            .field("fired", &self.fired())
            .finish()
    }
}

impl Interrupt {
    pub fn new() -> Result<Self> {
        Ok(Self {
            opts: ort::session::RunOptions::new().map_err(oe)?,
            hit: Default::default(),
        })
    }

    pub fn opts(&self) -> &ort::session::RunOptions {
        &self.opts
    }

    /// The running call (and any started before [`Interrupt::reset`]) returns an error.
    pub fn terminate(&self) {
        self.hit.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Err(e) = self.opts.terminate() {
            tracing::warn!(error = %e, "could not interrupt the running model call");
        }
    }

    /// Clear before the next job's first call.
    pub fn reset(&self) {
        self.hit.store(false, std::sync::atomic::Ordering::SeqCst);
        let _ = self.opts.unterminate();
    }

    /// A call failed because of [`Interrupt::terminate`], not the model.
    pub fn fired(&self) -> bool {
        self.hit.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Upper bound of the auto heavy-graph thread count. cpu-16g on a 24-core Core Ultra 9 275HX,
/// 15-page corpus: 8 threads 12.4 s/page, 16 threads 10.2 s/page (detect main 3.13 -> 2.31 s,
/// inpaint 8.3 -> 6.7 s), identical blocks (E9).
pub const HEAVY_THREADS_MAX: usize = 16;

/// Resolved heavy-graph threads for `cfg` (see [`RuntimeConfig::heavy_threads`]).
fn heavy_threads(cfg: &RuntimeConfig) -> usize {
    let threads = cfg.threads.max(1);
    match cfg.heavy_threads {
        0 => {
            let cores = std::thread::available_parallelism().map_or(threads, |n| n.get());
            cores.min(HEAVY_THREADS_MAX).max(threads)
        }
        n => n,
    }
}

fn find_cuda_bin() -> Option<PathBuf> {
    let ok = |d: &Path| d.join("cudart64_13.dll").is_file() || d.join("cudart64_12.dll").is_file();
    if let Ok(p) = std::env::var("CUDA_PATH") {
        for sub in ["bin/x64", "bin"] {
            let d = Path::new(&p).join(sub);
            if ok(&d) {
                return Some(d);
            }
        }
    }
    let base = Path::new("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA");
    let mut vs: Vec<PathBuf> = std::fs::read_dir(base)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    vs.sort();
    vs.reverse();
    vs.into_iter()
        .flat_map(|v| ["bin/x64", "bin"].map(|s| v.join(s)))
        .find(|d| ok(d))
}

#[cfg(windows)]
fn add_dll_dir(dir: &Path) {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddDllDirectory(path: *const u16) -> *mut core::ffi::c_void;
        fn SetDefaultDllDirectories(flags: u32) -> i32;
    }
    let wide: Vec<u16> = OsStr::new(dir).encode_wide().chain(Some(0)).collect();
    // SAFETY: wide is NUL-terminated and outlives the call.
    unsafe {
        SetDefaultDllDirectories(0x0000_1000);
        AddDllDirectory(wide.as_ptr());
    }
}

#[cfg(not(windows))]
fn add_dll_dir(_dir: &Path) {}

/// Initialised ORT: environment + whether CUDA preload succeeded.
#[derive(Clone)]
pub struct Runtime {
    env: &'static Environment,
    pub cuda: bool,
    pub threads: usize,
    /// Threads of detector and inpaint CPU sessions (see [`RuntimeConfig::heavy_threads`]).
    pub heavy_threads: usize,
    /// See [`RuntimeConfig::intra_spin`].
    pub intra_spin: bool,
    /// See [`RuntimeConfig::serial_translate`].
    pub serial_translate: bool,
    /// Run options every session of this engine runs with (cancel inside a call).
    pub interrupt: std::sync::Arc<Interrupt>,
    /// CUDA was asked for ([`RuntimeConfig::cuda`]), whether or not it loaded.
    pub cuda_requested: bool,
    /// Why sessions that wanted CUDA run on CPU, oldest first; [`Runtime::take_fallback`].
    fallbacks: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    /// CPU sessions trade a little speed for memory: no memory patterns, and no arena for
    /// detector sessions. Set for the phone/low-memory tiers.
    pub low_mem: bool,
}

static CUDA_OK: OnceLock<bool> = OnceLock::new();

impl Runtime {
    pub fn init(cfg: &RuntimeConfig) -> Result<Self> {
        // LOAD_LIBRARY_SEARCH_* (set by add_dll_dir) rejects relative paths: absolutise all.
        let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
        let cfg = &RuntimeConfig {
            ort_dylib: abs(&cfg.ort_dylib),
            cudnn_bin: cfg.cudnn_bin.as_deref().map(abs),
            extra_dll_dirs: cfg.extra_dll_dirs.iter().map(|p| abs(p)).collect(),
            cuda_bin: cfg.cuda_bin.as_deref().map(abs),
            ..cfg.clone()
        };
        // Sessions built by sumi-runtime (the translators) use the same ORT + cuDNN paths.
        // First source wins: when the CLI hosts the engine its config-backed source applies.
        let shared = sumi_runtime::runtime::RuntimeSettings {
            ort_dylib: Some(cfg.ort_dylib.clone()),
            cudnn_bin: cfg.cudnn_bin.clone(),
            gpu_mem_mb: cfg.translate_mem_mb as f64,
            threads: cfg.translate_threads,
            no_intra_spin: !cfg.intra_spin,
            ..Default::default()
        };
        sumi_runtime::runtime::set_settings_source(move || shared.clone());
        if !cfg.ort_dylib.is_file() {
            bail!(
                "ONNX Runtime not found at {}: {}",
                cfg.ort_dylib.display(),
                sumi_runtime::runtime::ort_missing_hint()
            );
        }
        let cuda_bin = cfg.cuda_bin.clone().or_else(find_cuda_bin);
        for d in cfg.extra_dll_dirs.iter().chain(cuda_bin.iter()) {
            add_dll_dir(d);
        }
        let env = sumi_runtime::runtime::init_runtime_from(&cfg.ort_dylib)?;
        let cuda = cfg.cuda
            && *CUDA_OK.get_or_init(|| match (&cuda_bin, &cfg.cudnn_bin) {
                (Some(c), Some(d)) => ort::ep::cuda::preload_dylibs(Some(c), Some(d)).is_ok(),
                _ => false,
            });
        if cfg.cuda && !cuda {
            tracing::warn!(
                cuda_bin = ?cuda_bin,
                cudnn_bin = ?cfg.cudnn_bin,
                "CUDA requested but the CUDA/cuDNN runtime could not be loaded; all stages run on CPU"
            );
        }
        Ok(Self {
            env,
            cuda,
            threads: cfg.threads.max(1),
            heavy_threads: heavy_threads(cfg),
            intra_spin: cfg.intra_spin,
            serial_translate: cfg.serial_translate,
            interrupt: std::sync::Arc::new(Interrupt::new()?),
            cuda_requested: cfg.cuda,
            fallbacks: Default::default(),
            low_mem: false,
        })
    }

    /// Build a session. `gpu` = wanted on CUDA; `mem_mb` = arena cap (0 = none).
    /// Falls back to CPU if CUDA is unavailable or fails.
    pub fn session(&self, model: &Path, gpu: bool, mem_mb: usize) -> Result<(Session, Device)> {
        self.session_with(model, gpu, mem_mb, true, self.threads)
    }

    /// [`Runtime::session`] for a large per-page graph (inpaint): [`Runtime::heavy_threads`].
    pub fn heavy_session(
        &self,
        model: &Path,
        gpu: bool,
        mem_mb: usize,
    ) -> Result<(Session, Device)> {
        self.session_with(model, gpu, mem_mb, true, self.heavy())
    }

    fn note_fallback(&self, why: String) {
        let mut f = self.fallbacks.lock().unwrap_or_else(|e| e.into_inner());
        f.push(why);
    }

    /// Reasons recorded since the last call (the stage just loaded), first one only.
    pub fn take_fallback(&self) -> Option<String> {
        let mut f = self.fallbacks.lock().unwrap_or_else(|e| e.into_inner());
        let first = f.first().cloned();
        f.clear();
        first
    }

    /// Heavy-graph threads; the low-memory tiers keep `threads` (phone big.LITTLE cores).
    fn heavy(&self) -> usize {
        if self.low_mem {
            self.threads
        } else {
            self.heavy_threads
        }
    }

    /// [`Runtime::session`] for detector graphs. With `low_mem` their CPU session runs without
    /// the arena: the arena keeps the largest page's activations for the life of the process
    /// (h1032 main: +1.5 GB held after the first page), while OCR and inpaint are slower without it.
    pub fn detector_session(
        &self,
        model: &Path,
        gpu: bool,
        mem_mb: usize,
    ) -> Result<(Session, Device)> {
        self.session_with(model, gpu, mem_mb, false, self.heavy())
    }

    fn session_with(
        &self,
        model: &Path,
        gpu: bool,
        mem_mb: usize,
        arena: bool,
        threads: usize,
    ) -> Result<(Session, Device)> {
        let base = || -> ort::Result<ort::session::builder::SessionBuilder> {
            Ok(Session::builder(self.env)?
                .with_optimization_level(GraphOptimizationLevel::All)?
                .with_intra_threads(threads)?
                .with_intra_op_spinning(self.intra_spin)?
                .with_inter_threads(1)?)
        };
        if gpu && self.cuda_requested && !self.cuda {
            self.note_fallback("the CUDA/cuDNN runtime could not be loaded".into());
        }
        if gpu && self.cuda {
            let mut ep = CUDA::default()
                .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
                .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic);
            if mem_mb > 0 {
                ep = ep.with_memory_limit(mem_mb * 1024 * 1024);
            }
            let built = (|| -> ort::Result<Session> {
                // error_on_failure: ORT's default silently drops a failed CUDA EP to CPU while we
                // would still report `cuda`; make it an error so the fallback below is explicit.
                let mut b = base()?.with_execution_providers([ep.build().error_on_failure()])?;
                b.commit_from_file(model)
            })();
            match built {
                Ok(s) => return Ok((s, Device::Cuda)),
                Err(e) => {
                    tracing::warn!(
                        model = %model.display(),
                        error = %e,
                        "CUDA session failed; using CPU"
                    );
                    self.note_fallback(format!("CUDA session failed: {e}"));
                }
            }
        }
        let s = (|| -> ort::Result<Session> {
            let mut b = base()?;
            if self.low_mem {
                // Memory patterns pre-plan one block per input shape and keep it; page sizes vary.
                b = b.with_memory_pattern(false)?;
                if !arena {
                    b = b.with_execution_providers([ort::ep::CPU::default()
                        .with_arena_allocator(false)
                        .build()])?;
                }
            }
            b.commit_from_file(model)
        })()
        .map_err(oe)
        .with_context(|| format!("loading {}", model.display()))?;
        Ok((s, Device::Cpu))
    }
}
