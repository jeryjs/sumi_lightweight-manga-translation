//! Stage implementations behind the traits and `Engine::load`.
//! Layout = Koharu layout-highres split ONNX; OCR = charspot-v2 (Hayai FP32 is a planned
//! second `Ocr` impl, not ported in I3); inpaint = ogkalu LaMa windowed with Liiesl int8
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
use crate::ocr::Charspot;
use crate::pipeline::{Block, Detect, Engine, Inpaint, Letter, Ocr, Sfx, Translate};
use crate::runtime::{Runtime, RuntimeConfig};

impl Detect for LayoutModel {
    fn detect(&mut self, page: &RgbImage) -> Result<Layout> {
        LayoutModel::detect(self, page)
    }
}

impl Ocr for Charspot {
    fn read(&mut self, crop: &RgbImage) -> Result<String> {
        Charspot::read(self, crop)
    }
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
pub struct SumiTranslator(pub sumi_translate::Translator);

impl Translate for SumiTranslator {
    fn page(&mut self, lines: &[String], previous: &[String]) -> Result<Vec<String>> {
        self.0.translate_page_ctx(lines, previous)
    }
    fn sfx(&mut self, lines: &[String]) -> Option<Result<Vec<String>>> {
        self.0.translate_sfx(lines)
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
                let traced = Shape::from_bubble(clean, bub, seed)
                    .and_then(|s| typeset_shape(page, &s, "traced", text, &self.font, &style));
                match traced.or_else(|| {
                    typeset_shape(page, &Shape::ellipse(bub), "oval", text, &self.font, &style)
                }) {
                    Some(v) => v,
                    None => {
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
        let look = sumi_sfx::measure_sfx(original, clean, b.bbox);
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
    /// "local" (Fume / Opus) | "openai"
    pub backend: String,
    /// "ja" | "zh"
    pub lang: String,
    /// models folder + OpenAI-compatible endpoint
    pub settings: sumi_translate::TranslateSettings,
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub runtime: RuntimeConfig,
    pub gpu: bool,
    pub mem: MemCaps,
    pub layout_main: PathBuf,
    pub layout_head: PathBuf,
    /// charspot dir (model.onnx, config.json, vocab.json)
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

impl Engine {
    /// Load every stage. Call on the thread that will own the engine (the GPU queue worker).
    pub fn load(cfg: &EngineConfig) -> Result<Self> {
        let rt = Runtime::init(&cfg.runtime)?;
        let layout = LayoutModel::load(
            &rt,
            &cfg.layout_main,
            &cfg.layout_head,
            cfg.gpu,
            cfg.mem.layout,
        )
        .context("loading layout")?;
        let ocr = Charspot::load(&rt, &cfg.ocr_dir, cfg.gpu, cfg.mem.ocr).context("loading OCR")?;
        let mut inp = Inpainter::load(
            &rt,
            &cfg.inpaint,
            cfg.inpaint_kind,
            cfg.inpaint_fallback.clone(),
            cfg.gpu,
            cfg.mem.inpaint,
        )
        .context("loading inpainter")?;
        inp.set_mode(cfg.inpaint_mode);
        let mut devices = vec![
            ("detect", layout.device.as_str().to_string()),
            ("ocr", ocr.device.as_str().to_string()),
            ("inpaint", inp.device().as_str().to_string()),
        ];
        let translate: Option<Box<dyn Translate + Send>> = match &cfg.translate {
            Some(t) => {
                let pref = if cfg.gpu {
                    DevicePref::Auto
                } else {
                    DevicePref::Cpu
                };
                let tr = sumi_translate::make_translator(&t.backend, &t.lang, pref, &t.settings)
                    .context("loading translator")?;
                devices.push(("translate", tr.device().to_string()));
                Some(Box::new(SumiTranslator(tr)))
            }
            None => None,
        };
        let mut engine = Engine {
            detect: Box::new(layout),
            ocr: Box::new(ocr),
            inpaint: Box::new(inp),
            translate,
            letter: Box::new(SumiLetter {
                font: Font::load(&cfg.dialogue_font)?,
            }),
            sfx: Box::new(SumiSfx {
                font: Font::load(&cfg.sfx_font)?,
            }),
            stage: None,
            devices,
        };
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
        self.detect.detect(&page)?;
        self.ocr
            .read(&image::imageops::crop_imm(&page, 480, 380, 100, 160).to_image())?;
        self.inpaint.warm(&page)?;
        if let Some(t) = self.translate.as_mut() {
            t.page(&["テスト".to_string()], &[])?;
        }
        Ok(())
    }
}
