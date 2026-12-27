//! ONNX Runtime setup: dynamic loading of the GPU ONNX Runtime build (from the lab venv),
//! stage-aware device policy (mirrors `pipeline/ort_utils.py`) and a session factory.
//!
//! Device selection:
//!   explicit `DevicePref` -> env `MT_DEVICE` (auto only) -> "auto"
//!   "auto" is stage-aware, measured on the RTX 5070 Ti Laptop:
//!     * inpaint, translate, layout-mask: CUDA (~8x, ~2.5x, ~10x faster)
//!     * detect, ocr: stay on CPU (no CUDA gain; CPU 8 threads is faster / deterministic)
//!   "cuda" forces CUDA for every stage; "cpu" forces everything on CPU.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
use ort::environment::Environment;
use ort::ep::ArenaExtendStrategy;
use ort::ep::cuda::{CUDA, ConvAlgorithmSearch};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

/// Convert any ort/display error into an `anyhow::Error`.
pub fn oe(e: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!(e.to_string())
}

/// Project root: the directory that holds `models/`, `assets/`, `inputs/`.
/// Override with the `MT_ROOT` env var (e.g. for a relocated release binary).
pub fn project_root() -> PathBuf {
    if let Ok(r) = std::env::var("MT_ROOT")
        && !r.is_empty()
    {
        return PathBuf::from(r);
    }
    // src/runtime.rs -> rust crate dir -> project root
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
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

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePref {
    Auto,
    Cuda,
    Cpu,
}

impl DevicePref {
    pub fn as_str(self) -> &'static str {
        match self {
            DevicePref::Auto => "auto",
            DevicePref::Cuda => "cuda",
            DevicePref::Cpu => "cpu",
        }
    }
}

impl std::str::FromStr for DevicePref {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(DevicePref::Auto),
            "cuda" | "gpu" => Ok(DevicePref::Cuda),
            "cpu" => Ok(DevicePref::Cpu),
            _ => Err(()),
        }
    }
}

/// Pipeline stage; decides the default device in `auto` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Detect,
    Ocr,
    Translate,
    Inpaint,
    Mask,
    Default,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Detect => "detect",
            Stage::Ocr => "ocr",
            Stage::Translate => "translate",
            Stage::Inpaint => "inpaint",
            Stage::Mask => "mask",
            Stage::Default => "default",
        }
    }
}

fn find_ort_dll() -> Result<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(p);
        if p.is_file() {
            return Ok(p);
        }
        bail!("ORT_DYLIB_PATH points to a missing file: {}", p.display());
    }
    let root = project_root();
    let candidates = [
        root.join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("onnxruntime")
            .join("capi")
            .join("onnxruntime.dll"),
        // release layout: onnxruntime.dll next to the executable
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.join("onnxruntime.dll")))
            .unwrap_or_default(),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!(
        "onnxruntime.dll not found (looked in {} and {}). Set ORT_DYLIB_PATH.",
        candidates[0].display(),
        candidates[1].display()
    )
}

static ENV: OnceLock<Environment> = OnceLock::new();

/// Initialise ONNX Runtime once and return the shared environment.
pub fn init_runtime() -> Result<&'static Environment> {
    if let Some(e) = ENV.get() {
        return Ok(e);
    }
    let dll = find_ort_dll()?;
    let env = ort::init_from(&dll)
        .with_context(|| format!("loading ONNX Runtime from {}", dll.display()))?
        .with_name("manga-translate")
        .build()
        .context("creating ONNX Runtime environment")?;
    let _ = ENV.set(env);
    Ok(ENV.get().expect("environment was just set"))
}

/// Directory with the CUDA Toolkit 13.x runtime DLLs (`cudart`, `cublas`, `cufft`).
fn find_cuda_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CUDA_PATH") {
        for sub in ["bin/x64", "bin"] {
            let d = Path::new(&p).join(sub);
            if d.join("cudart64_13.dll").is_file() || d.join("cudart64_12.dll").is_file() {
                return Some(d);
            }
        }
    }
    let base = Path::new("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(base)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    versions.reverse();
    for v in versions {
        for sub in ["bin/x64", "bin"] {
            let d = v.join(sub);
            if d.join("cudart64_13.dll").is_file() || d.join("cudart64_12.dll").is_file() {
                return Some(d);
            }
        }
    }
    None
}

/// Directory with cuDNN 9 DLLs (shipped via the `nvidia-cudnn-cu13` wheel in the venv).
fn find_cudnn_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MT_CUDNN_BIN") {
        let d = PathBuf::from(p);
        if d.is_dir() {
            return Some(d);
        }
    }
    let d = project_root()
        .join(".venv")
        .join("Lib")
        .join("site-packages")
        .join("nvidia")
        .join("cudnn")
        .join("bin");
    d.is_dir().then_some(d)
}

#[cfg(windows)]
mod win_dll {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddDllDirectory(path: *const u16) -> *mut core::ffi::c_void;
        fn SetDefaultDllDirectories(directory_flags: u32) -> i32;
    }

    /// Same effect as Python's `os.add_dll_directory`: restrict DLL search to the default
    /// dirs + explicitly added directories (needed for cuDNN's lazily loaded sub-libraries).
    pub fn add(dir: &Path) {
        const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;
        let wide: Vec<u16> = OsStr::new(dir).encode_wide().chain(Some(0)).collect();
        unsafe {
            SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            AddDllDirectory(wide.as_ptr());
        }
    }
}

#[cfg(not(windows))]
mod win_dll {
    use std::path::Path;
    pub fn add(_dir: &Path) {}
}

static DLL_DIRS_READY: OnceLock<()> = OnceLock::new();

/// Register CUDA / cuDNN (and other nvidia wheel) DLL directories, like `setup_dll_dirs()`
/// in `pipeline/ort_utils.py`.
pub fn setup_dll_dirs() {
    DLL_DIRS_READY.get_or_init(|| {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let nv = project_root()
            .join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("nvidia");
        if let Ok(rd) = std::fs::read_dir(&nv) {
            let mut subs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path().join("bin"))
                .filter(|p| p.is_dir())
                .collect();
            subs.sort();
            dirs.extend(subs);
        }
        if let Some(cuda) = find_cuda_bin() {
            dirs.push(cuda);
        }
        for d in &dirs {
            if std::env::var("MT_VERBOSE").is_ok() {
                eprintln!("dll dir: {}", d.display());
            }
            win_dll::add(d);
        }
    });
}

static CUDA_READY: OnceLock<bool> = OnceLock::new();

/// True when the CUDA / cuDNN runtime DLLs could be preloaded into the process.
pub fn cuda_ready() -> bool {
    *CUDA_READY.get_or_init(|| {
        setup_dll_dirs();
        let Some(cuda_bin) = find_cuda_bin() else {
            return false;
        };
        let Some(cudnn_bin) = find_cudnn_bin() else {
            return false;
        };
        match ort::ep::cuda::preload_dylibs(Some(&cuda_bin), Some(&cudnn_bin)) {
            Ok(()) => true,
            Err(e) => {
                if std::env::var("MT_VERBOSE").is_ok() {
                    eprintln!("warning: CUDA preload failed: {e}");
                }
                false
            }
        }
    })
}

/// Stage-aware device resolution ("auto" puts GPU-friendly stages on CUDA, detect/ocr on CPU).
pub fn resolve_device(pref: DevicePref, stage: Stage) -> Device {
    let pref = match pref {
        DevicePref::Auto => std::env::var("MT_DEVICE")
            .ok()
            .and_then(|v| v.parse::<DevicePref>().ok())
            .unwrap_or(DevicePref::Auto),
        other => other,
    };
    match pref {
        DevicePref::Cpu => Device::Cpu,
        DevicePref::Cuda => {
            if cuda_ready() {
                Device::Cuda
            } else {
                Device::Cpu
            }
        }
        DevicePref::Auto => {
            if !cuda_ready() {
                return Device::Cpu;
            }
            match stage {
                Stage::Detect | Stage::Ocr => Device::Cpu,
                _ => Device::Cuda,
            }
        }
    }
}

/// A session together with the device it actually runs on.
pub struct Loaded {
    pub session: Session,
    pub device: Device,
}

fn cpu_builder(
    env: &Environment,
    threads: usize,
) -> ort::Result<ort::session::builder::SessionBuilder> {
    Ok(Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::All)?
        .with_intra_threads(threads)?
        .with_inter_threads(1)?)
}

fn build_cpu(env: &Environment, model: &Path, threads: usize) -> ort::Result<Session> {
    let mut b = cpu_builder(env, threads)?;
    b.commit_from_file(model)
}

fn build_cuda(env: &Environment, model: &Path, threads: usize) -> ort::Result<Session> {
    let mut ep = CUDA::default()
        .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
        .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic);
    if let Ok(mb) = std::env::var("MT_GPU_MEM_MB")
        && let Ok(v) = mb.trim().parse::<f64>()
    {
        ep = ep.with_memory_limit((v * 1024.0 * 1024.0) as usize);
    }
    let mut b = cpu_builder(env, threads)?.with_execution_providers([ep.build()])?;
    b.commit_from_file(model)
}

/// Create a session for `model` on the resolved device. Falls back to CPU if CUDA init fails.
pub fn make_session(
    model: impl AsRef<Path>,
    stage: Stage,
    pref: DevicePref,
    threads: usize,
) -> Result<Loaded> {
    let env = init_runtime()?;
    let model = model.as_ref();
    if resolve_device(pref, stage) == Device::Cuda {
        match build_cuda(env, model, threads) {
            Ok(s) => {
                return Ok(Loaded {
                    session: s,
                    device: Device::Cuda,
                });
            }
            Err(e) => {
                if pref == DevicePref::Cuda {
                    eprintln!(
                        "warning: CUDA session init failed for {} ({e}); falling back to CPU",
                        model.display()
                    );
                }
            }
        }
    }
    let s = build_cpu(env, model, threads)
        .with_context(|| format!("loading ONNX model {}", model.display()))?;
    Ok(Loaded {
        session: s,
        device: Device::Cpu,
    })
}

/// Convenience: run a session and extract the raw f32 slice of output `index`.
/// The closure receives `(shape, data)`.
pub fn run_f32<R>(
    session: &mut Session,
    inputs: impl Into<ort::session::SessionInputs<'static, 'static>>,
    index: usize,
    f: impl FnOnce(&[i64], &[f32]) -> R,
) -> Result<R> {
    let outputs = session
        .run(inputs)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    let value = &outputs[index];
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow::anyhow!(e.to_string()))?;
    Ok(f(shape, data))
}
