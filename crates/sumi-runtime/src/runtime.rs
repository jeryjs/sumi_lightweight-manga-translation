//! ONNX Runtime setup: dynamic loading of the GPU ONNX Runtime build from `runtime/`,
//! stage-aware device policy and a session factory.
//!
//! Device selection:
//!   The caller passes the device preference (the CLI: `[runtime] device` / `--device`).
//!   "auto" is stage-aware, measured on the RTX 5070 Ti Laptop:
//!     * inpaint, translate, layout-mask: CUDA (~8x, ~2.5x, ~10x faster)
//!     * detect, ocr, moji, sfx-ocr: stay on CPU (no CUDA gain; CPU 8 threads is faster / deterministic)
//!   "cuda" forces CUDA for every stage; "cpu" forces everything on CPU.
//!
//! Runtime DLL layout (all gitignored, `runtime/` next to the project root):
//!   runtime/ort/onnxruntime.dll + providers   (onnxruntime-gpu 1.32)
//!   runtime/nvidia/cudnn/bin/*.dll            (cuDNN 9)
//!   runtime/nvidia/cu13/bin/x86_64/*.dll      (cuBLAS etc.)
//! CUDA Toolkit (`cudart`, found under `CUDA_PATH` / Program Files) supplies the rest.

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

/// Where the runtime finds its files and how it builds sessions. The library never reads a
/// config file: the application installs a source with [`set_settings_source`] (the CLI maps
/// `sumi.toml` + flags); it is called on each use, so later overrides apply.
#[derive(Debug, Clone, Default)]
pub struct RuntimeSettings {
    /// Directory holding `runtime/` (ORT + cuDNN DLLs).
    pub root: PathBuf,
    /// ONNX Runtime library override (default `<root>/runtime/ort/onnxruntime.dll`, then next to the exe).
    pub ort_dylib: Option<PathBuf>,
    /// cuDNN bin directory override (default `<root>/runtime/nvidia/cudnn/bin`).
    pub cudnn_bin: Option<PathBuf>,
    /// CUDA arena cap in MiB (0 = no cap).
    pub gpu_mem_mb: f64,
    /// CPU threads per session; 0 = the stage's default capped at the core count.
    pub threads: usize,
    /// Turn off ORT intra-op spinning (idle workers sleep instead of busy-waiting).
    pub no_intra_spin: bool,
}

type SettingsSource = Box<dyn Fn() -> RuntimeSettings + Send + Sync>;

static SETTINGS: OnceLock<SettingsSource> = OnceLock::new();

/// Install the settings source (first call wins). Without one, defaults apply (root = current dir).
pub fn set_settings_source(source: impl Fn() -> RuntimeSettings + Send + Sync + 'static) {
    let _ = SETTINGS.set(Box::new(source));
}

fn settings() -> RuntimeSettings {
    SETTINGS
        .get()
        .map_or_else(RuntimeSettings::default, |f| f())
}

/// Project root: the directory that holds `models/`, `assets/`, `runtime/` ([`RuntimeSettings::root`]).
pub fn project_root() -> PathBuf {
    settings().root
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

/// ONNX Runtime library file name on this platform.
pub const ORT_LIB: &str = if cfg!(windows) {
    "onnxruntime.dll"
} else if cfg!(target_os = "macos") {
    "libonnxruntime.dylib"
} else {
    "libonnxruntime.so"
};

/// Sumi executable file name on this platform.
pub const SUMI_EXE: &str = if cfg!(windows) { "sumi.exe" } else { "sumi" };

/// The user-facing hint when no ONNX Runtime library is found.
pub fn ort_missing_hint() -> String {
    format!("put {ORT_LIB} next to {SUMI_EXE} or in runtime/ort/")
}

/// The ONNX Runtime library in `dir`: the plain name, else (Linux/macOS) a versioned one such as
/// libonnxruntime.so.1.32.0 as shipped in the release tarballs. Returns the plain name's path when
/// nothing matches, so callers can report where they looked.
pub fn ort_in(dir: &Path) -> PathBuf {
    let plain = dir.join(ORT_LIB);
    if plain.is_file() || cfg!(windows) {
        return plain;
    }
    let stem = ORT_LIB.trim_end_matches(".so").trim_end_matches(".dylib");
    let mut versioned: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n.strip_prefix(stem).is_some_and(|rest| {
                        rest.starts_with(".so.")
                            || (rest.starts_with('.') && rest.ends_with(".dylib"))
                    })
                })
        })
        .collect();
    versioned.sort();
    versioned.into_iter().next().unwrap_or(plain)
}

/// Path of the ONNX Runtime library that would be loaded, if any.
pub fn ort_dll_path() -> Option<PathBuf> {
    find_ort_dll().ok()
}

fn find_ort_dll() -> Result<PathBuf> {
    if let Some(p) = &settings().ort_dylib {
        if p.is_file() {
            return Ok(p.clone());
        }
        bail!(
            "paths.ort_dylib in sumi.toml points to a missing file: {}",
            p.display()
        );
    }
    let root = project_root();
    let candidates = [
        ort_in(&root.join("runtime").join("ort")),
        // release layout: the library next to the executable
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(ort_in))
            .unwrap_or_default(),
    ];
    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }
    bail!(
        "{ORT_LIB} not found (looked in {} and {}). Set paths.ort_dylib in sumi.toml.",
        candidates[0].display(),
        candidates[1].display()
    )
}

static ENV: OnceLock<Environment> = OnceLock::new();

#[cfg(test)]
mod ort_lookup_tests {
    use super::*;

    #[test]
    fn finds_plain_then_versioned_library() {
        let d = std::env::temp_dir().join(format!("sumi-ortlookup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(ort_in(&d), d.join(ORT_LIB));
        if !cfg!(windows) {
            let v = d.join(format!("{ORT_LIB}.1.32.0"));
            std::fs::write(&v, b"x").unwrap();
            assert_eq!(ort_in(&d), v);
        }
        std::fs::write(d.join(ORT_LIB), b"x").unwrap();
        assert_eq!(ort_in(&d), d.join(ORT_LIB));
        assert!(ort_missing_hint().contains(ORT_LIB) && ort_missing_hint().contains(SUMI_EXE));
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// Initialise ONNX Runtime once and return the shared environment.
pub fn init_runtime() -> Result<&'static Environment> {
    if let Some(e) = ENV.get() {
        return Ok(e);
    }
    init_runtime_from(&find_ort_dll()?)
}

/// Initialise the process-wide ONNX Runtime environment from `dll` (ORT allows one per
/// process; the engine and the CLI's translators share it). No-op once initialised.
pub fn init_runtime_from(dll: &Path) -> Result<&'static Environment> {
    if let Some(e) = ENV.get() {
        return Ok(e);
    }
    let env = ort::init_from(dll)
        .with_context(|| format!("loading ONNX Runtime from {}", dll.display()))?
        .with_name("sumi")
        .with_logger(std::sync::Arc::new(ort_log))
        .build()
        .context("creating ONNX Runtime environment")?;
    let _ = ENV.set(env);
    let env = ENV.get().expect("environment was just set");
    env.set_log_level(ort_severity(
        ORT_SEVERITY.load(std::sync::atomic::Ordering::Relaxed),
    ));
    Ok(env)
}

/// ONNX Runtime's own severity as a code (0 verbose, 1 info, 2 warning, 3 error, 4 fatal).
static ORT_SEVERITY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn ort_severity(code: u8) -> ort::logging::LogLevel {
    use ort::logging::LogLevel;
    match code {
        0 => LogLevel::Verbose,
        1 => LogLevel::Info,
        2 => LogLevel::Warning,
        3 => LogLevel::Error,
        _ => LogLevel::Fatal,
    }
}

/// Let ONNX Runtime produce messages down to max, the most verbose level any log sink records
/// (ORT verbose and info map to trace). Call at start-up and whenever the level changes;
/// applies to an environment that already exists too.
pub fn set_ort_log_level(max: tracing::level_filters::LevelFilter) {
    use tracing::level_filters::LevelFilter;
    // ORT's verbose and info output is graph-optimizer detail: trace only
    let code = if max >= LevelFilter::TRACE {
        0
    } else if max >= LevelFilter::WARN {
        2
    } else if max >= LevelFilter::ERROR {
        3
    } else {
        4
    };
    ORT_SEVERITY.store(code, std::sync::atomic::Ordering::Relaxed);
    if let Some(e) = ENV.get() {
        e.set_log_level(ort_severity(code));
    }
}

/// ONNX Runtime warnings that are expected on every CUDA session load and need no action: the
/// partitioner placing shape ops on the CPU ("nodes were not assigned to the preferred execution
/// providers") and the Memcpy nodes that placement implies. Matched by the reporting function in
/// `location` (file:line function; the line is ignored) or a short stable phrase of the message,
/// so a reworded or moved message still matches by the other.
const ORT_EXPECTED: [(&str, &str); 2] = [
    ("MemcpyTransformer", "memcpy nodes are added"),
    (
        "VerifyEachNodeIsAssignedToAnEp",
        "not assigned to the preferred execution provider",
    ),
];

/// The tracing level of an ONNX Runtime message: verbose and info are trace; the expected
/// load-time warnings ([ORT_EXPECTED]) are debug; other warnings stay warn; error and fatal
/// are error.
fn ort_level(level: ort::logging::LogLevel, location: &str, message: &str) -> tracing::Level {
    use ort::logging::LogLevel;
    match level {
        LogLevel::Verbose | LogLevel::Info => tracing::Level::TRACE,
        LogLevel::Warning => {
            let msg = message.to_ascii_lowercase();
            let expected = ORT_EXPECTED
                .iter()
                .any(|(func, phrase)| location.contains(func) || msg.contains(phrase));
            if expected {
                tracing::Level::DEBUG
            } else {
                tracing::Level::WARN
            }
        }
        LogLevel::Error | LogLevel::Fatal => tracing::Level::ERROR,
    }
}

/// ONNX Runtime's logger: each message becomes a tracing event (target "ort") on the thread that
/// logged it, so it belongs to the job span entered there.
fn ort_log(level: ort::logging::LogLevel, category: &str, id: &str, location: &str, message: &str) {
    let message = message.trim_end();
    if matches!(level, ort::logging::LogLevel::Fatal) {
        tracing::error!(target: "ort", category, logger = id, location, fatal = true, "{message}");
        return;
    }
    match ort_level(level, location, message) {
        tracing::Level::TRACE => {
            tracing::trace!(target: "ort", category, logger = id, location, "{message}")
        }
        tracing::Level::DEBUG => {
            tracing::debug!(target: "ort", category, logger = id, location, "{message}")
        }
        tracing::Level::WARN => {
            tracing::warn!(target: "ort", category, logger = id, location, "{message}")
        }
        _ => tracing::error!(target: "ort", category, logger = id, location, "{message}"),
    }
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

/// CUDA runtime files present (toolkit bin + cuDNN dir)? File checks only, no loading.
pub fn cuda_runtime_present() -> bool {
    find_cuda_bin().is_some() && find_cudnn_bin().is_some()
}

/// Directory with the cuDNN 9 DLLs (`runtime/nvidia/cudnn/bin` or `[paths].cudnn_bin`).
fn find_cudnn_bin() -> Option<PathBuf> {
    if let Some(d) = &settings().cudnn_bin {
        return d.is_dir().then(|| d.clone());
    }
    let d = project_root()
        .join("runtime")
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

/// Register the CUDA / cuDNN / cuBLAS DLL directories under `runtime/nvidia/` (cuDNN's
/// lazily loaded sub-libraries, cuBLAS etc.) plus the CUDA Toolkit bin directory.
pub fn setup_dll_dirs() {
    DLL_DIRS_READY.get_or_init(|| {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let nv = project_root().join("runtime").join("nvidia");
        if let Ok(rd) = std::fs::read_dir(&nv) {
            let mut subs: Vec<PathBuf> = Vec::new();
            for e in rd.flatten() {
                for sub in ["bin", "bin/x86_64"] {
                    let p = e.path().join(sub);
                    if p.is_dir() {
                        subs.push(p);
                    }
                }
            }
            subs.sort();
            dirs.extend(subs);
        }
        if let Some(cuda) = find_cuda_bin() {
            dirs.push(cuda);
        }
        for d in &dirs {
            tracing::debug!(dir = %d.display(), "DLL search directory");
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
                tracing::info!(error = %e, "CUDA/cuDNN preload failed; CUDA is unavailable");
                false
            }
        }
    })
}

/// Stage-aware device resolution ("auto" puts GPU-friendly stages on CUDA, detect/ocr on CPU).
pub fn resolve_device(pref: DevicePref, stage: Stage) -> Device {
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
        .with_intra_op_spinning(!settings().no_intra_spin)?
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
    let mb = settings().gpu_mem_mb;
    if mb > 0.0 {
        ep = ep.with_memory_limit((mb * 1024.0 * 1024.0) as usize);
    }
    // error_on_failure: ORT's default silently drops a failed CUDA EP to CPU (I3c: Fume under a
    // small arena cap) while the caller would report `cuda`; fail so make_session falls back loudly.
    let mut b =
        cpu_builder(env, threads)?.with_execution_providers([ep.build().error_on_failure()])?;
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
    let threads = match settings().threads {
        0 => crate::hardware::profile().threads(threads),
        n => n,
    };
    if resolve_device(pref, stage) == Device::Cuda {
        match build_cuda(env, model, threads) {
            Ok(s) => {
                return Ok(Loaded {
                    session: s,
                    device: Device::Cuda,
                });
            }
            Err(e) => tracing::warn!(
                model = %model.display(),
                error = %e,
                "CUDA session init failed; using CPU"
            ),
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

#[cfg(test)]
mod tests {
    use super::ort_level;
    use ort::logging::LogLevel;
    use tracing::Level;

    // as ONNX Runtime 1.2x reports them (cli/data/logs/sumi.log)
    const MEMCPY: (&str, &str) = (
        "transformer_memcpy.cc:111 onnxruntime::MemcpyTransformer::ApplyImpl",
        "414 Memcpy nodes are added to the graph main_graph for CUDAExecutionProvider. It might have negative impact on performance (including unable to run CUDA graph).",
    );
    const UNASSIGNED: (&str, &str) = (
        "session_state.cc:1618 onnxruntime::VerifyEachNodeIsAssignedToAnEp",
        "Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance.",
    );

    #[test]
    fn expected_load_warnings_are_debug() {
        for (loc, msg) in [MEMCPY, UNASSIGNED] {
            assert_eq!(
                ort_level(LogLevel::Warning, loc, msg),
                Level::DEBUG,
                "{msg}"
            );
        }
    }

    #[test]
    fn match_survives_a_moved_line_or_a_reworded_message() {
        // other line number, same function
        let loc = "transformer_memcpy.cc:140 onnxruntime::MemcpyTransformer::ApplyImpl";
        assert_eq!(ort_level(LogLevel::Warning, loc, "reworded"), Level::DEBUG);
        // unknown location, message phrase still there
        let msg = "12 Memcpy nodes are added to the graph sub for CUDAExecutionProvider.";
        assert_eq!(ort_level(LogLevel::Warning, "", msg), Level::DEBUG);
        let msg = "Some nodes were NOT ASSIGNED to the preferred execution providers.";
        assert_eq!(ort_level(LogLevel::Warning, "x.cc:1 f", msg), Level::DEBUG);
    }

    #[test]
    fn real_warnings_and_errors_keep_their_level() {
        let loc = "cuda_execution_provider.cc:200 onnxruntime::CUDAExecutionProvider";
        let msg = "CUDA failure 2: out of memory";
        assert_eq!(ort_level(LogLevel::Warning, loc, msg), Level::WARN);
        assert_eq!(ort_level(LogLevel::Error, loc, msg), Level::ERROR);
        assert_eq!(ort_level(LogLevel::Fatal, loc, msg), Level::ERROR);
        // an error from the memcpy transformer is still an error
        assert_eq!(ort_level(LogLevel::Error, MEMCPY.0, MEMCPY.1), Level::ERROR);
        assert_eq!(
            ort_level(LogLevel::Fatal, UNASSIGNED.0, UNASSIGNED.1),
            Level::ERROR
        );
    }

    #[test]
    fn verbose_and_info_are_trace() {
        assert_eq!(ort_level(LogLevel::Verbose, "", "x"), Level::TRACE);
        assert_eq!(ort_level(LogLevel::Info, MEMCPY.0, MEMCPY.1), Level::TRACE);
    }
}
