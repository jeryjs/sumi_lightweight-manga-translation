//! Model tiers (presets): one recommended model per stage and memory class, picked at load
//! from free VRAM/RAM and the device kind (logged with the reason); a config/flag overrides the
//! pick. Which model each preset uses comes from the model catalogue ([`crate::catalog`]).

use std::path::PathBuf;

use anyhow::{Context, Result};

use crate::catalog::{self, Catalog, Resolved, Stage};
use crate::stages::{EngineConfig, free_vram_mib, total_vram_mib};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tier {
    /// GPU >= 8 GB: highres 1920, full head (chunking cost +61 ms, no VRAM saving)
    Gpu8,
    /// GPU 4-8 GB: highres 1920, chunked head (16)
    Gpu4,
    /// CPU/NPU 16 GB: own h1272 re-export, full head (chunking raises CPU RAM)
    Cpu16,
    /// mobile-8g: own h792 re-export, full head (chunking raises CPU time, saves no RAM)
    Mobile8,
    /// lite-4g: ogkalu v4-s int8 + LGLayout + LGTextMask (+ ink fallback)
    Lite4,
}

/// Auto-pick floors in MiB of *free* memory at load.
pub const GPU8_VRAM: u64 = 7000;
pub const GPU4_VRAM: u64 = 3000;
pub const CPU16_RAM: u64 = 6000;
/// mobile-8g peak RSS on the Galaxy M52 (15-page corpus, 4 threads) was 1898 MiB, set by the
/// h792 main graph; ~400 MiB margin on top. Below this lite-4g (1366 MiB peak there) is picked.
pub const MOBILE8_RAM: u64 = 2300;
/// Total-RAM floors: free RAM alone let an 8 GB box with ~7 GB free pass as cpu-16g (its working
/// set is ~7.1 GB, so it would swap), and a 4 GB box with a quiet moment pass as mobile-8g.
/// A 16 GB machine reports ~15.6 GiB, an 8 GB one ~7.6 GiB, a 6 GB phone ~5.5 GiB.
pub const CPU16_TOTAL_RAM: u64 = 12000;
pub const MOBILE8_TOTAL_RAM: u64 = 5000;

impl Tier {
    pub const ALL: [Tier; 5] = [
        Tier::Gpu8,
        Tier::Gpu4,
        Tier::Cpu16,
        Tier::Mobile8,
        Tier::Lite4,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Gpu8 => "gpu-8g",
            Tier::Gpu4 => "gpu-4g",
            Tier::Cpu16 => "cpu-16g",
            Tier::Mobile8 => "mobile-8g",
            Tier::Lite4 => "lite-4g",
        }
    }

    /// `auto` = None.
    pub fn parse(s: &str) -> Result<Option<Tier>, String> {
        if s == "auto" {
            return Ok(None);
        }
        Tier::ALL
            .into_iter()
            .find(|t| t.as_str() == s)
            .map(Some)
            .ok_or_else(|| {
                format!("unknown tier {s:?} (auto, gpu-8g, gpu-4g, cpu-16g, mobile-8g, lite-4g)")
            })
    }

    /// Mask-head queries per call (0 = all in one call).
    pub fn head_chunk(self) -> usize {
        match self {
            Tier::Gpu4 => 16,
            // gpu-8g: the full head is fastest and inpaint sets the VRAM peak anyway; on CPU
            // chunking cost ~3x head time for the same peak memory
            Tier::Gpu8 | Tier::Cpu16 | Tier::Mobile8 | Tier::Lite4 => 0,
        }
    }

    /// Low-memory CPU sessions (see [`crate::runtime::Runtime::low_mem`]).
    pub fn low_mem(self) -> bool {
        matches!(self, Tier::Mobile8 | Tier::Lite4)
    }
}

/// Pure auto-pick: (tier, reason). `free_vram` None = no NVIDIA GPU visible.
/// The tier follows *free* VRAM/RAM (what can load now); when the card's total VRAM would allow
/// a higher GPU tier, the reason says so (other apps hold the rest).
pub fn pick(
    gpu: bool,
    free_vram: Option<u64>,
    total_vram: Option<u64>,
    free_ram: Option<u64>,
    total_ram: Option<u64>,
) -> (Tier, String) {
    let (tier, why) = pick_free(gpu, free_vram, free_ram, total_ram);
    let on_gpu = matches!(tier, Tier::Gpu8 | Tier::Gpu4);
    let higher = match total_vram {
        Some(t) if gpu && free_vram.is_some() && t >= GPU8_VRAM && tier != Tier::Gpu8 => {
            Some((t, Tier::Gpu8))
        }
        Some(t) if gpu && free_vram.is_some() && t >= GPU4_VRAM && !on_gpu => Some((t, Tier::Gpu4)),
        _ => None,
    };
    match higher {
        Some((t, h)) => (
            tier,
            format!(
                "{why}; total VRAM {t} MiB allows {h} (other apps hold the rest; free VRAM or set --tier {h})",
                h = h.as_str()
            ),
        ),
        None => (tier, why),
    }
}

fn pick_free(
    gpu: bool,
    free_vram: Option<u64>,
    free_ram: Option<u64>,
    total_ram: Option<u64>,
) -> (Tier, String) {
    if gpu && let Some(v) = free_vram {
        if v >= GPU8_VRAM {
            return (Tier::Gpu8, format!("free VRAM {v} MiB >= {GPU8_VRAM}"));
        }
        if v >= GPU4_VRAM {
            return (Tier::Gpu4, format!("free VRAM {v} MiB >= {GPU4_VRAM}"));
        }
    }
    let dev = match (gpu, free_vram) {
        (false, _) => "cpu requested".to_string(),
        (true, None) => "no CUDA GPU visible".to_string(),
        (true, Some(v)) => format!("free VRAM {v} MiB < {GPU4_VRAM}"),
    };
    // unknown total = trust free (platforms without a probe)
    let total_ok = |floor: u64| total_ram.is_none_or(|t| t >= floor);
    let tot = total_ram.map_or(String::new(), |t| format!(", total {t} MiB"));
    match free_ram {
        Some(r) if r >= CPU16_RAM && total_ok(CPU16_TOTAL_RAM) => (
            Tier::Cpu16,
            format!("{dev}; free RAM {r} MiB >= {CPU16_RAM}{tot}"),
        ),
        Some(r) if r >= MOBILE8_RAM && total_ok(MOBILE8_TOTAL_RAM) => {
            let cap = if r >= CPU16_RAM {
                format!(" (total < {CPU16_TOTAL_RAM} MiB rules out cpu-16g)")
            } else {
                String::new()
            };
            (
                Tier::Mobile8,
                format!("{dev}; free RAM {r} MiB >= {MOBILE8_RAM}{tot}{cap}"),
            )
        }
        Some(r) if r >= MOBILE8_RAM => (
            Tier::Lite4,
            format!("{dev}; free RAM {r} MiB{tot} < {MOBILE8_TOTAL_RAM} total"),
        ),
        Some(r) => (
            Tier::Lite4,
            format!("{dev}; free RAM {r} MiB < {MOBILE8_RAM}"),
        ),
        None => (Tier::Mobile8, format!("{dev}; free RAM unknown")),
    }
}

/// Available physical RAM in MiB (see [crate::sysmem]).
pub fn free_ram_mib() -> Option<u64> {
    crate::sysmem::ram().map(|r| r.avail_mib)
}

/// Total physical RAM in MiB (see [crate::sysmem]).
pub fn total_ram_mib() -> Option<u64> {
    crate::sysmem::ram().map(|r| r.total_mib)
}

/// How detection runs for a resolved model set.
#[derive(Debug, Clone)]
pub struct DetectPlan {
    /// catalogue id of the detect model
    pub id: String,
    /// the lite detector (ogkalu boxes + LGLayout + LGTextMask) instead of a Koharu layout graph
    pub lite: bool,
    /// square layout input side (0 for the lite detector)
    pub side: usize,
    /// files it loads, keyed for the engine identity
    pub files: Vec<(&'static str, PathBuf)>,
}

impl EngineConfig {
    /// The tier to load and why: the configured one, else the auto pick.
    pub fn resolve_tier(&self) -> (Tier, String) {
        match self.tier {
            Some(t) => (t, "configured".into()),
            None => pick(
                self.gpu,
                if self.gpu { free_vram_mib() } else { None },
                if self.gpu { total_vram_mib() } else { None },
                free_ram_mib(),
                total_ram_mib(),
            ),
        }
    }

    /// Source language the OCR/translate stages serve (ja without a translator).
    pub fn source_lang(&self) -> &str {
        self.translate.as_ref().map_or("ja", |t| t.lang.as_str())
    }

    /// The catalogue in effect (local copy in the models folder, else built in) and its origin.
    pub fn catalog(&self) -> (Catalog, String) {
        Catalog::load(&self.models_dir)
    }

    /// The model per stage for `tier`: the catalogue recommendation plus `[models]` overrides.
    pub fn resolve_models(&self, tier: Tier) -> Result<Resolved> {
        catalog::resolve(&self.catalog().0, tier, &self.overrides, self.source_lang())
    }

    /// Detection model, kind, input side and files for `tier`.
    pub fn detect_plan(&self, tier: Tier) -> Result<DetectPlan> {
        let (cat, _) = self.catalog();
        let r = catalog::resolve(&cat, tier, &self.overrides, self.source_lang())?;
        let id = r.id(Stage::Detect).context("no detect model")?.to_string();
        let m = cat.get(&id).context("detect model not in catalogue")?;
        let first = |id: &str| -> Result<PathBuf> {
            Ok(cat
                .get(id)
                .with_context(|| format!("{id} not in catalogue"))?
                .file(&self.models_dir, 0))
        };
        Ok(if id == "detect-ogkalu" {
            DetectPlan {
                files: vec![
                    ("detect.text", m.file(&self.models_dir, 0)),
                    ("detect.layout", first("lglayout")?),
                    ("detect.mask", first("lgtextmask")?),
                ],
                id,
                lite: true,
                side: 0,
            }
        } else {
            // the 1920 graph keeps its configurable paths (--layout-dir); re-exports come from the catalogue
            let files = if id == "layout-highres" {
                vec![
                    ("layout.main", self.layout_main.clone()),
                    ("layout.head", self.layout_head.clone()),
                ]
            } else {
                anyhow::ensure!(
                    m.files.len() >= 2,
                    "{id}: a layout model needs main + head files"
                );
                vec![
                    ("layout.main", m.file(&self.models_dir, 0)),
                    ("layout.head", m.file(&self.models_dir, 1)),
                ]
            };
            DetectPlan {
                side: m.export.as_ref().map_or(crate::layout::RES, |e| e.side),
                files,
                id,
                lite: false,
            }
        })
    }

    /// Tiers whose detection files are all present.
    pub fn installed_tiers(&self) -> Vec<Tier> {
        Tier::ALL
            .into_iter()
            .filter(|&t| {
                self.detect_plan(t)
                    .is_ok_and(|p| p.files.iter().all(|(_, f)| f.is_file()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_pick_follows_free_memory() {
        assert_eq!(
            pick(true, Some(10382), None, Some(20000), None).0,
            Tier::Gpu8
        );
        assert_eq!(
            pick(true, Some(3500), None, Some(20000), None).0,
            Tier::Gpu4
        );
        assert_eq!(
            pick(true, Some(1000), None, Some(20000), None).0,
            Tier::Cpu16
        );
        assert_eq!(pick(true, None, None, Some(8000), None).0, Tier::Cpu16);
        assert_eq!(
            pick(false, Some(12000), None, Some(4000), None).0,
            Tier::Mobile8
        );
        assert_eq!(pick(false, None, None, Some(1500), None).0, Tier::Lite4);
        // mobile-8g peaks at ~1.9 GB: below the floor lite-4g is picked
        assert_eq!(pick(false, None, None, Some(2200), None).0, Tier::Lite4);
        assert_eq!(pick(false, None, None, Some(2300), None).0, Tier::Mobile8);
        assert_eq!(pick(false, None, None, Some(3000), None).0, Tier::Mobile8);
        assert_eq!(pick(false, None, None, None, None).0, Tier::Mobile8);
        assert!(
            pick(true, None, None, Some(8000), None)
                .1
                .contains("no CUDA GPU")
        );
    }

    #[test]
    fn total_ram_caps_the_cpu_tiers() {
        // U9: JU server, 4 vCPU, 8 GB, no GPU, ~7 GB free: mobile-8g, never cpu-16g
        let (t, why) = pick(false, None, None, Some(7100), Some(7940));
        assert_eq!(t, Tier::Mobile8, "{why}");
        assert!(why.contains("rules out cpu-16g"), "{why}");
        assert_eq!(
            pick(true, None, None, Some(7100), Some(7940)).0,
            Tier::Mobile8
        );
        // a 16 GB desktop keeps cpu-16g
        assert_eq!(
            pick(false, None, None, Some(9000), Some(15800)).0,
            Tier::Cpu16
        );
        // a 4 GB box with a quiet moment stays lite-4g
        assert_eq!(
            pick(false, None, None, Some(2400), Some(3826)).0,
            Tier::Lite4
        );
        // the Latitude as measured (2252 free)
        assert_eq!(
            pick(false, None, None, Some(2252), Some(3826)).0,
            Tier::Lite4
        );
        // an 8 GB phone keeps mobile-8g
        assert_eq!(
            pick(false, None, None, Some(3000), Some(7400)).0,
            Tier::Mobile8
        );
    }

    #[test]
    fn auto_pick_says_when_total_vram_allows_a_higher_tier() {
        // U5's case: a 12 GB card with 3144 MiB free picks gpu-4g and names gpu-8g
        let (t, why) = pick(true, Some(3144), Some(12227), Some(20000), None);
        assert_eq!(t, Tier::Gpu4);
        assert!(why.contains("allows gpu-8g"), "{why}");
        // a busy 4 GB card falls to the CPU and names gpu-4g
        let (t, why) = pick(true, Some(1000), Some(4096), Some(20000), None);
        assert_eq!(t, Tier::Cpu16);
        assert!(why.contains("allows gpu-4g"), "{why}");
        // nothing to add when free already allows the top tier, or the card is too small
        assert!(
            !pick(true, Some(10000), Some(12227), Some(20000), None)
                .1
                .contains("allows")
        );
        assert!(
            !pick(true, Some(1000), Some(2048), Some(20000), None)
                .1
                .contains("allows")
        );
        // cpu requested: total VRAM is irrelevant
        assert!(
            !pick(false, None, Some(12227), Some(20000), None)
                .1
                .contains("allows")
        );
    }

    #[test]
    fn names_round_trip() {
        for t in Tier::ALL {
            assert_eq!(Tier::parse(t.as_str()), Ok(Some(t)));
        }
        assert_eq!(Tier::parse("auto"), Ok(None));
        assert!(Tier::parse("x").is_err());
    }
}
