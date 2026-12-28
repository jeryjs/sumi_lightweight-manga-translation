//! Cheap hardware probe for opinionated defaults: CPU core count + whether the CUDA runtime
//! files exist. No DLL loading, no subprocesses — microseconds, done once.
//!
//! Only fills in values that neither the CLI nor `sumi.toml` set.

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Profile {
    pub cores: usize,
    pub cuda: bool,
}

impl Profile {
    fn detect() -> Self {
        Self {
            cores: std::thread::available_parallelism().map_or(4, |n| n.get()),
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

pub fn profile() -> &'static Profile {
    PROFILE.get_or_init(Profile::detect)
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
}
