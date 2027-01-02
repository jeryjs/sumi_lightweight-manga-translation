//! Cheap hardware probe for opinionated defaults: CPU core count + whether the CUDA runtime
//! files exist. No DLL loading, no subprocesses — microseconds, done once.
//!
//! Only fills in values the caller did not set explicitly.

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Profile {
    pub cores: usize,
    pub cuda: bool,
}

impl Profile {
    fn detect() -> Self {
        Self {
            cores: cpu().cores,
            cuda: crate::runtime::cuda_runtime_present(),
        }
    }

    /// Short label shown in the TUI / `sumi doctor`.
    pub fn name(&self) -> &'static str {
        if self.cuda { "cuda" } else { "cpu" }
    }

    /// `auto` (stage-aware CUDA) when the CUDA runtime is there, else plain `cpu`.
    pub fn device(&self) -> &'static str {
        if self.cuda { "auto" } else { "cpu" }
    }

    /// Koharu glyph masks: ~1.2 s/page on CUDA, ~30 s/page on CPU -> on only with CUDA.
    pub fn layout_mask(&self) -> bool {
        self.cuda
    }

    /// Cap a model's built-in thread count at the machine's cores.
    pub fn threads(&self, wanted: usize) -> usize {
        wanted.min(self.cores.max(1))
    }
}

static PROFILE: OnceLock<Profile> = OnceLock::new();

/// Cores + CUDA. Reads the runtime settings (cuDNN path), so a settings source must never
/// call this; use [`cpu`] there.
pub fn profile() -> &'static Profile {
    PROFILE.get_or_init(Profile::detect)
}

/// CPU shape only. Reads nothing but the OS, so it is safe inside a runtime settings source
/// (calling [`profile`] there deadlocks: its CUDA probe reads the settings).
#[derive(Debug, Clone)]
pub struct Cpu {
    pub cores: usize,
    /// Cores in the fastest cluster (big.LITTLE phones: the big cores); = `cores` when
    /// every core is alike or the clusters can't be read.
    pub perf_cores: usize,
}

/// Cores whose cpufreq max is within 10% of the highest (Linux/Android sysfs), so Intel
/// favoured-core turbo bins count as one cluster; None if unreadable. Reads every cpuN
/// directory, online or not: Android takes cores offline at runtime (the Galaxy M52 showed 6
/// of 8 online), and counting only the first `available_parallelism` cores then missed big
/// cores (2 threads instead of 4).
fn fastest_cluster() -> Option<usize> {
    let mut maxes = Vec::new();
    for e in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        let Some(n) = name.strip_prefix("cpu") else {
            continue;
        };
        if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let f = std::fs::read_to_string(e.path().join("cpufreq/cpuinfo_max_freq")).ok();
        if let Some(v) = f.and_then(|t| t.trim().parse::<u64>().ok()) {
            maxes.push(v);
        }
    }
    let top = *maxes.iter().max()?;
    Some(maxes.iter().filter(|&&m| m * 10 >= top * 9).count())
}

impl Cpu {
    fn detect() -> Self {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        Self {
            cores,
            perf_cores: fastest_cluster().unwrap_or(cores),
        }
    }

    /// At most 4 logical cores (e.g. a 2-core/4-thread laptop). Measured on an i5-3230M, lite-4g,
    /// 15 pages (Y1): idle ORT workers spinning and translate running beside inpaint fight for
    /// the same cores (23.5 s/page); spinning off + translate before inpaint 17.7 s/page,
    /// identical blocks. On the 8-core Galaxy M52 spinning off is slower (17.1 -> 32.4 s).
    pub fn small(&self) -> bool {
        self.cores <= 4
    }

    /// Default CPU threads per session: the fastest cluster's cores, at most `cap`. On the
    /// Galaxy M52 (4 big + 4 little cores) 8 threads made every stage wait for the little
    /// cores: mobile-8g 25.2 s/page vs 17.1 s with 4 (Y1, 15 pages).
    pub fn default_threads(&self, cap: usize) -> usize {
        self.perf_cores.clamp(1, cap.max(1))
    }
}

static CPU: OnceLock<Cpu> = OnceLock::new();

pub fn cpu() -> &'static Cpu {
    CPU.get_or_init(Cpu::detect)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_profile_is_conservative() {
        let p = Profile {
            cores: 4,
            cuda: false,
        };
        assert_eq!(p.device(), "cpu");
        assert!(!p.layout_mask());
        assert_eq!(p.threads(8), 4);
        let g = Profile {
            cores: 24,
            cuda: true,
        };
        assert_eq!(g.device(), "auto");
        assert!(g.layout_mask());
        assert_eq!(g.threads(8), 8);
    }

    #[test]
    fn thread_defaults_follow_the_fast_cores() {
        let laptop = Cpu {
            cores: 4,
            perf_cores: 4,
        };
        assert!(laptop.small());
        assert_eq!(laptop.default_threads(8), 4);
        let phone = Cpu {
            cores: 8,
            perf_cores: 4,
        };
        assert!(!phone.small());
        assert_eq!(phone.default_threads(8), 4);
        let desktop = Cpu {
            cores: 24,
            perf_cores: 24,
        };
        assert!(!desktop.small());
        assert_eq!(desktop.default_threads(8), 8);
    }
}
