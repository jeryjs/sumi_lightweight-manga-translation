//! Stage implementations behind the traits and `Engine::load`.
//! Layout = Koharu layout-highres split ONNX; OCR routed by source language (D24): ja =
//! charspot-v2, zh = PaddleOCR PP-OCRv4 (4 px crop margin); inpaint = ogkalu LaMa windowed with Liiesl int8
//! fallback; translate = sumi-translate (Fume / Opus / OpenAI-compatible) with depth-1
//! context; letter = sumi-letter; SFX = sumi-sfx.

use std::path::PathBuf;

use anyhow::{Context, Result};
use image::RgbImage;
use sumi_koharu::koharu_layout_highres::Layout;
use sumi_letter::RgbImage as LImage;
use sumi_letter::shape::{Shape, typeset_shape};
use sumi_letter::typeset::{BlockStyle, Font, typeset_block};
use sumi_runtime::runtime::DevicePref;

use crate::inpaint::{Hole, InpaintKind, InpaintMode, Inpainter};
use crate::layout::LayoutModel;
use crate::lite::LiteDetector;
use crate::ocr::Charspot;
use crate::ocr_paddle::Paddle;
use crate::ocr_ppocr::PpOcr;
use crate::pipeline::{Block, Detect, Engine, Finisher, Inpaint, Letter, Ocr, Sfx, Translate};
use crate::runtime::{Runtime, RuntimeConfig};
use crate::tier::Tier;

impl Detect for LayoutModel {
    fn detect(&mut self, page: &RgbImage, pre: Vec<f32>) -> Result<Layout> {
        self.detect_with(page, pre)
    }
    fn input_side(&self) -> usize {
        self.res
    }
    fn device(&self) -> &'static str {
        self.device.as_str()
    }
    fn split(&self) -> Vec<(&'static str, f64)> {
        let s = self.split;
        vec![
            ("detect_pre", s[0]),
            ("detect_main", s[1]),
            ("detect_head", s[2]),
            ("detect_post", s[3]),
        ]
    }
}

impl Detect for LiteDetector {
    fn detect(&mut self, page: &RgbImage, _pre: Vec<f32>) -> Result<Layout> {
        LiteDetector::detect(self, page)
    }
    fn device(&self) -> &'static str {
        self.device.as_str()
    }
    fn split(&self) -> Vec<(&'static str, f64)> {
        let s = self.split;
        vec![
            ("detect_pre", s[0]),
            ("detect_main", s[1]),
            ("detect_head", s[2]),
            ("detect_post", s[3]),
        ]
    }
}

impl Ocr for Charspot {
    fn read(&mut self, crop: &RgbImage) -> Result<String> {
        Charspot::read(self, crop)
    }
    fn device(&self) -> &'static str {
        self.device.as_str()
    }
}

impl Ocr for PpOcr {
    fn read(&mut self, crop: &RgbImage) -> Result<String> {
        PpOcr::read(self, crop)
    }
    fn device(&self) -> &'static str {
        self.device.as_str()
    }
}

impl Ocr for Paddle {
    fn read(&mut self, crop: &RgbImage) -> Result<String> {
        Paddle::read(self, crop)
    }
    fn device(&self) -> &'static str {
        self.device.as_str()
    }
    /// D24/R3-pre: Paddle needs 4 px of page context around the block bbox.
    fn margin(&self) -> i32 {
        4
    }
}

/// OCR model family for a source language (D24/D49): ja charspot, zh PP-OCRv4, ko / es fr pt /
/// ru PP-OCRv5 korean / latin / eslav; anything else reads with charspot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OcrRoute {
    Charspot,
    Paddle,
    Korean,
    Latin,
    Cyrillic,
}

impl OcrRoute {
    pub fn for_lang(lang: &str) -> Self {
        match lang.split(['-', '_']).next().unwrap_or("") {
            "zh" => Self::Paddle,
            "ko" => Self::Korean,
            "es" | "fr" | "pt" => Self::Latin,
            "ru" => Self::Cyrillic,
            _ => Self::Charspot,
        }
    }
    /// The language whose model folder [`crate::models::ocr_dir`] gives for this route.
    pub fn lang(self) -> &'static str {
        match self {
            Self::Charspot => "ja",
            Self::Paddle => "zh",
            Self::Korean => "ko",
            Self::Latin => "es",
            Self::Cyrillic => "ru",
        }
    }
    /// Catalogue id of the route's model (charspot: the base model).
    pub fn model_id(self) -> &'static str {
        match self {
            Self::Charspot => "ocr-charspot-base",
            Self::Paddle => "zh-ocr",
            Self::Korean => "ocr-ppocr-korean",
            Self::Latin => "ocr-ppocr-latin",
            Self::Cyrillic => "ocr-ppocr-eslav",
        }
    }
}

/// Load the OCR model of `route` from `dir`. The Paddle-family recognisers run on CPU (small;
/// R2's zh text is the reference).
fn load_ocr(
    rt: &Runtime,
    route: OcrRoute,
    dir: &std::path::Path,
    gpu: bool,
    mem: usize,
) -> Result<Box<dyn Ocr>> {
    Ok(match route {
        OcrRoute::Charspot => Box::new(Charspot::load(rt, dir, gpu, mem).context("loading OCR")?),
        OcrRoute::Paddle => {
            Box::new(Paddle::load(rt, dir, false, mem).context("loading Chinese OCR")?)
        }
        OcrRoute::Korean | OcrRoute::Latin | OcrRoute::Cyrillic => Box::new(
            PpOcr::load(rt, dir, route.model_id(), false, mem)
                .with_context(|| format!("loading {}", route.model_id()))?,
        ),
    })
}

impl Inpaint for Inpainter {
    fn inpaint(&mut self, page: &RgbImage, holes: &[Hole]) -> Result<RgbImage> {
        Inpainter::inpaint(self, page, holes)
    }
    fn model(&self) -> &'static str {
        self.model_name()
    }
    fn warm(&mut self, page: &RgbImage) -> Result<()> {
        Inpainter::warm(self, page)
    }
}

/// sumi-translate's backends (D17: one app; translation code is shared, not copied).
/// Routed per page language ([`sumi_translate::Router`], `[translate.route]`).
pub struct SumiTranslator(pub sumi_translate::Router);

impl Translate for SumiTranslator {
    fn page(
        &mut self,
        lang: &str,
        lines: &[String],
        previous: &[String],
        extras: &sumi_translate::PageExtras,
    ) -> Result<Vec<Option<String>>> {
        self.0
            .get(lang)?
            .translate_page_ctx(lines, previous, extras)
    }
    fn accepts_image(&mut self, lang: &str) -> bool {
        self.0.get(lang).is_ok_and(|t| t.accepts_image())
    }
    fn sfx(&mut self, lang: &str, lines: &[String]) -> Option<Result<Vec<Option<String>>>> {
        match self.0.get(lang) {
            Ok(t) => t.translate_sfx(lines, lang),
            Err(e) => Some(Err(e)),
        }
    }
}

/// Bubble lettering with sumi-letter: traced interior, inscribed oval, then rectangle.
pub struct SumiLetter {
    pub font: Font,
}

impl Letter for SumiLetter {
    fn letter(
        &mut self,
        page: &mut LImage,
        clean: &LImage,
        b: &Block,
        max_size: u32,
        uppercase: bool,
    ) -> Result<Option<u32>> {
        let Some(text) = b.translation.as_deref() else {
            return Ok(None);
        };
        let style = BlockStyle {
            uppercase,
            max_size,
            ..Default::default()
        };
        let [x1, y1, x2, y2] = b.bbox;
        let fit = match b.bubble {
            Some(bub) => {
                let seed = ((x1 + x2) / 2, (y1 + y2) / 2);
                // E3: a paragraph/lobe of a split balloon letters inside its own room
                let room = b
                    .room
                    .as_ref()
                    .map(|r| {
                        let rb = r.bbox();
                        let m = ((rb[2] - rb[0]).min(rb[3] - rb[1]) as f32 * 0.05).round();
                        r.inset(m.max(2.0) as i32)
                    })
                    .filter(|r| r.rows.iter().any(Option::is_some));
                let clip = |s: Shape| match &room {
                    Some(r) => s.intersect(r),
                    None => Some(s),
                };
                let traced = Shape::from_bubble(clean, bub, seed)
                    .and_then(clip)
                    .and_then(|s| typeset_shape(page, &s, "traced", text, &self.font, &style));
                match traced.or_else(|| {
                    clip(Shape::ellipse(bub))
                        .and_then(|s| typeset_shape(page, &s, "oval", text, &self.font, &style))
                }) {
                    Some(v) => v,
                    None => {
                        let bub = room.as_ref().map_or(bub, Shape::bbox);
                        let (bw, bh) = ((bub[2] - bub[0]) as f32, (bub[3] - bub[1]) as f32);
                        let inset = [
                            bub[0] + (0.05 * bw) as i32,
                            bub[1] + (0.07 * bh) as i32,
                            bub[2] - (0.05 * bw) as i32,
                            bub[3] - (0.07 * bh) as i32,
                        ];
                        typeset_block(page, inset, text, &self.font, &style)?
                    }
                }
            }
            None => {
                // horizontal English needs width: widen tall free text around its centre (<= 2x)
                let (bw, bh) = (x2 - x1, y2 - y1);
                let (mut fx1, mut fx2) = (x1, x2);
                if bh as f32 > bw as f32 * 1.5 {
                    let want = ((bh as f32 * 0.68) as i32).min(bw * 2);
                    let cx = (x1 + x2) / 2;
                    fx1 = (cx - want / 2).max(0);
                    fx2 = (fx1 + want).min(page.w as i32);
                }
                let pad = 2.max((0.04 * (fx2 - fx1).min(bh) as f32) as i32);
                let r = [
                    (fx1 - pad).max(0),
                    (y1 - pad).max(0),
                    (fx2 + pad).min(page.w as i32),
                    (y2 + pad).min(page.h as i32),
                ];
                typeset_block(page, r, text, &self.font, &style)?
            }
        };
        Ok(fit
            .get("font_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32))
    }
}

/// Painted-SFX lettering with sumi-sfx (measured angle/size/colour of the erased original).
pub struct SumiSfx {
    pub font: Font,
}

impl Sfx for SumiSfx {
    fn letter(
        &mut self,
        page: &mut LImage,
        original: &LImage,
        clean: &LImage,
        b: &Block,
        uppercase: bool,
    ) -> Result<()> {
        let Some(text) = b.translation.as_deref() else {
            return Ok(());
        };
        let mut look = sumi_sfx::measure_sfx(original, clean, b.bbox);
        if b.sfx_fallback {
            // romaji fallback: anti-aliased small originals measure mid-grey; snap to the
            // sumi-sfx ink rule (solid black or white, outline added by typeset_sfx)
            if let Some(l) = look.as_mut() {
                let y = image::Rgb(l.fill).0.iter().map(|&v| v as u32).sum::<u32>() / 3;
                l.fill = if y < 128 { [0, 0, 0] } else { [255, 255, 255] };
            }
        }
        sumi_sfx::typeset_sfx(
            page,
            b.bbox,
            look.as_ref(),
            text,
            &self.font,
            uppercase,
            1.15,
        )?;
        Ok(())
    }
}

/// Per-session CUDA arena caps in MiB (0 = none).
#[derive(Debug, Clone, Copy)]
pub struct MemCaps {
    pub layout: usize,
    pub ocr: usize,
    pub inpaint: usize,
}

impl Default for MemCaps {
    fn default() -> Self {
        Self {
            layout: 2048,
            ocr: 1024,
            // whole-page ogkalu needs ~3.9 GB on full-res pages (P1f; 2560 OOMs, I3b)
            inpaint: 4096,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TranslateConfig {
    /// engine source language: auto | ja | zh (OCR routing, D24; the eagerly loaded translator)
    pub lang: String,
    /// models folder, endpoint profiles (keys resolved) and per-language routes
    pub settings: sumi_translate::TranslateSettings,
}

impl TranslateConfig {
    /// The engine language's translator is an endpoint (no local translate model needed).
    pub fn remote(&self) -> bool {
        self.settings
            .endpoint(sumi_translate::primary(&self.lang))
            .is_some()
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub runtime: RuntimeConfig,
    pub gpu: bool,
    pub mem: MemCaps,
    pub layout_main: PathBuf,
    pub layout_head: PathBuf,
    /// D33 model tier; None = auto-pick at load from free VRAM/RAM (logged with the reason)
    pub tier: Option<Tier>,
    /// per-stage model overrides by catalogue id (`[models]` in sumi.toml); absent = preset pick
    pub overrides: crate::catalog::Overrides,
    /// models folder holding the tier model sets (layout-h1272/, layout-h1032/, lglayout/, ...)
    pub models_dir: PathBuf,
    /// OCR model dir for the source language (`translate.lang`, default ja; D24): charspot
    /// (model.onnx, config.json, vocab.json) for ja, the `zh-ocr` folder for zh
    pub ocr_dir: PathBuf,
    pub inpaint: PathBuf,
    pub inpaint_kind: InpaintKind,
    pub inpaint_mode: InpaintMode,
    /// run every session once at load (first page then skips CUDA init)
    pub warm_up: bool,
    pub inpaint_fallback: Option<PathBuf>,
    pub dialogue_font: PathBuf,
    pub sfx_font: PathBuf,
    pub translate: Option<TranslateConfig>,
}

/// Free VRAM (MiB) on GPU 0 via nvidia-smi; None when unavailable (no NVML dep in the tree).
pub fn free_vram_mib() -> Option<u64> {
    nvidia_smi_mib("memory.free")
}

/// Total VRAM (MiB) on GPU 0 via nvidia-smi; None when unavailable.
pub fn total_vram_mib() -> Option<u64> {
    nvidia_smi_mib("memory.total")
}

fn nvidia_smi_mib(field: &str) -> Option<u64> {
    let o = std::process::Command::new("nvidia-smi")
        .args([
            &format!("--query-gpu={field}"),
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

/// D20 inpaint policy from free VRAM. Thresholds = I3b measured process peaks (whole 9679,
/// buckets 8253, Liiesl int8 6385 MiB) plus ~150 MiB margin.
pub fn pick_inpaint(free: Option<u64>, has_fallback: bool) -> (InpaintKind, InpaintMode) {
    match free {
        None => (InpaintKind::Ogkalu, InpaintMode::Whole),
        Some(f) if f >= 9830 => (InpaintKind::Ogkalu, InpaintMode::Whole),
        Some(f) if f >= 8400 || !has_fallback => (InpaintKind::Ogkalu, InpaintMode::Buckets),
        Some(_) => (InpaintKind::Liiesl, InpaintMode::Windows),
    }
}

impl EngineConfig {
    /// Inpaint model, kind and mode for `tier` (E5). An explicit mode is kept as configured.
    /// Auto: mobile-8g / lite-4g run hayai-inpaint-nano windows (0.6 s/page CPU vs 7-8 s for
    /// LaMa, same visual result), else Liiesl int8 when only it is installed; other tiers use the
    /// D20 VRAM policy.
    pub fn inpaint_plan(&self, tier: Tier) -> (PathBuf, InpaintKind, InpaintMode) {
        if self.inpaint_mode != InpaintMode::Auto {
            return (self.inpaint.clone(), self.inpaint_kind, self.inpaint_mode);
        }
        let (cat, _) = self.catalog();
        let pick = crate::catalog::resolve(&cat, tier, &self.overrides, self.source_lang())
            .ok()
            .and_then(|r| r.id(crate::catalog::Stage::Inpaint).map(str::to_string));
        let file = |id: &str| cat.get(id).map(|m| m.file(&self.models_dir, 0));
        match pick.as_deref() {
            Some("inpaint-nano") => {
                if let Some(nano) = file("inpaint-nano").filter(|p| p.is_file()) {
                    return (nano, InpaintKind::Nano, InpaintMode::Windows);
                }
                if let Some(p) = &self.inpaint_fallback {
                    return (p.clone(), InpaintKind::Liiesl, InpaintMode::Windows);
                }
            }
            Some("inpaint-lama-int8") => {
                if let Some(p) = self
                    .inpaint_fallback
                    .clone()
                    .or_else(|| file("inpaint-lama-int8"))
                {
                    return (p, InpaintKind::Liiesl, InpaintMode::Windows);
                }
            }
            _ => {}
        }
        let free = if self.gpu { free_vram_mib() } else { None };
        let (k, m) = pick_inpaint(free, self.inpaint_fallback.is_some());
        match (&self.inpaint_fallback, k) {
            (Some(p), InpaintKind::Liiesl) => (p.clone(), k, m),
            _ => (self.inpaint.clone(), k, m),
        }
    }
}

impl Engine {
    /// Load every stage. Call on the thread that will own the engine (the GPU queue worker).
    /// OCR is routed by `cfg.translate.lang` (D24; ja when no translator is configured).
    pub fn load(cfg: &EngineConfig) -> Result<Self> {
        let (tier, tier_reason) = cfg.resolve_tier();
        tracing::info!(tier = tier.as_str(), reason = %tier_reason, "model tier");
        let (inp_path, inp_kind, inp_mode) = cfg.inpaint_plan(tier);
        tracing::info!(kind = ?inp_kind, mode = ?inp_mode, path = %inp_path.display(), "inpaint model");
        let mut rt = Runtime::init(&cfg.runtime)?;
        rt.low_mem = tier.low_mem();
        let plan = cfg.detect_plan(tier).context("resolving models")?;
        tracing::info!(model = %plan.id, catalogue = %cfg.catalog().1, "detect model");
        let files: Vec<PathBuf> = plan.files.into_iter().map(|(_, p)| p).collect();
        let detect: Box<dyn Detect> = if plan.lite {
            Box::new(
                LiteDetector::load(
                    &rt,
                    &files[0],
                    &files[1],
                    &files[2],
                    cfg.gpu,
                    cfg.mem.layout,
                )
                .context("loading lite detector")?,
            )
        } else {
            let mut l = LayoutModel::load(
                &rt,
                &files[0],
                &files[1],
                plan.side,
                cfg.gpu,
                cfg.mem.layout,
            )
            .context("loading layout")?;
            l.chunk = tier.head_chunk();
            Box::new(l)
        };
        // E9: every stage that asked for CUDA but runs on CPU, with the first reason
        let mut fallbacks: Vec<(&'static str, String)> = Vec::new();
        if let Some(why) = rt.take_fallback() {
            fallbacks.push(("detect", why));
        }
        let lang = cfg.translate.as_ref().map_or("ja", |t| t.lang.as_str());
        let ocr_route = OcrRoute::for_lang(lang);
        let ocr = load_ocr(&rt, ocr_route, &cfg.ocr_dir, cfg.gpu, cfg.mem.ocr)?;
        let mut inp = Inpainter::load(
            &rt,
            &inp_path,
            inp_kind,
            cfg.inpaint_fallback.clone(),
            cfg.gpu,
            cfg.mem.inpaint,
        )
        .context("loading inpainter")?;
        inp.set_mode(inp_mode);
        let ocr_why = rt.take_fallback();
        if let Some(why) = ocr_why {
            // OCR and inpaint load back to back; attribute by the device each ended up on
            if inp.device() == crate::runtime::Device::Cpu {
                fallbacks.push(("inpaint", why.clone()));
            }
            if ocr.device() == "cpu" && cfg.gpu {
                fallbacks.push(("ocr", why));
            }
        }
        let mut devices = vec![
            ("detect", detect.device().to_string()),
            ("ocr", ocr.device().to_string()),
            ("inpaint", inp.device().as_str().to_string()),
        ];
        let translate: Option<Box<dyn Translate + Send>> = match &cfg.translate {
            Some(t) => {
                let pref = if cfg.gpu {
                    DevicePref::Auto
                } else {
                    DevicePref::Cpu
                };
                let tr = sumi_translate::Router::new(&t.lang, pref, t.settings.clone())
                    .context("loading translator")?;
                if cfg.gpu && rt.cuda_requested && tr.device() == "cpu" {
                    fallbacks.push((
                        "translate",
                        "local translator could not start on CUDA (see the log)".into(),
                    ));
                }
                devices.push(("translate", tr.device().to_string()));
                Some(Box::new(SumiTranslator(tr)))
            }
            None => None,
        };
        let ocr_loader: crate::pipeline::OcrLoader = {
            let (rt, models, gpu, mem) = (rt.clone(), cfg.models_dir.clone(), cfg.gpu, cfg.mem.ocr);
            Box::new(move |r| {
                load_ocr(&rt, r, &crate::models::ocr_dir(&models, r.lang()), gpu, mem)
            })
        };
        let mut engine = Engine {
            detect,
            ocr,
            ocr_route,
            ocr_routed: Default::default(),
            ocr_loader: Some(ocr_loader),
            ocr_failed: Default::default(),
            inpaint: Box::new(inp),
            translate,
            finish: Some(Finisher::new(
                Box::new(SumiLetter {
                    font: Font::load(&cfg.dialogue_font)?,
                }),
                Box::new(SumiSfx {
                    font: Font::load(&cfg.sfx_font)?,
                }),
            )),
            stage: None,
            devices,
            interrupt: rt.interrupt.clone(),
            cuda_fallbacks: fallbacks,
            tier,
            tier_reason,
            serial_translate: rt.serial_translate,
        };
        for (stage, why) in &engine.cuda_fallbacks {
            tracing::warn!(stage, reason = %why, "CUDA requested but this stage runs on CPU");
        }
        if cfg.warm_up {
            engine.warm_up().context("warm-up")?;
        }
        Ok(engine)
    }

    /// Dummy page through detect, OCR, inpaint and translate.
    pub fn warm_up(&mut self) -> Result<()> {
        let mut page = RgbImage::from_pixel(1200, 1700, image::Rgb([255, 255, 255]));
        for y in 400..520 {
            for x in 500..560 {
                page.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        let side = self.detect.input_side();
        self.detect
            .detect(&page, Engine::prepare(&page, side).tensor)?;
        self.ocr
            .read(&image::imageops::crop_imm(&page, 480, 380, 100, 160).to_image())?;
        self.inpaint.warm(&page)?;
        if let Some(t) = self.translate.as_mut() {
            t.page(
                "",
                &["テスト".to_string()],
                &[],
                &sumi_translate::PageExtras::default(),
            )?;
        }
        Ok(())
    }
}
