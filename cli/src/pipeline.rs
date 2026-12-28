//! End-to-end page pipeline: detect -> OCR -> translate -> layout masks -> SFX -> inpaint ->
//! typeset. Models are loaded once (in [`Pipeline::new`]) and reused across pages.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::blocks::{BBox, Block, Kind, build_blocks, has_japanese, reading_order};
use crate::detect::Detector;
use crate::detect_moji::{CLS_SFX, MojiDetector};
use crate::image_util::{RgbImage, save_gray_png};
use crate::inpaint::LaMaInpaint;
use crate::layout_mask::{KoharuLayout, LayoutMasks};
use crate::mask::{BitMask, build_mask, overlaps, py_round};
use crate::ocr_baberu::BaberuOcr;
use crate::ocr_paddle::DialogueOcr;
use crate::runtime::{DevicePref, project_root};
use crate::sfx::{lookup_sfx, typeset_sfx};
use crate::translate::{Translator, make_translator};
use crate::typeset::{
    BlockStyle, Font, TextColors, blit_top_left, render_lines_layer, typeset_block,
};

const DIALOGUE_FONT: &str = "assets/fonts/anime_ace.ttf";
const SFX_FONT: &str = "assets/fonts/Bangers-Regular.ttf";

/// Per-page processing options (the CLI flags).
#[derive(Debug, Clone, Serialize)]
pub struct PipelineOptions {
    /// also write `-01-detect`, `-02-mask`, `-03-clean` debug images
    pub debug: bool,
    /// also write `<stem>.json` page metadata
    pub meta: bool,
    pub backend: String,
    /// source language: ja (manga) | zh (manhua)
    pub lang: String,
    pub conf: f32,
    pub uppercase: bool,
    pub min_ocr_conf: f32,
    pub sfx: bool,
    pub sfx_conf: f32,
    pub layout_mask: bool,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            debug: false,
            meta: false,
            backend: "local".to_string(),
            lang: "ja".to_string(),
            conf: 0.30,
            uppercase: true,
            min_ocr_conf: 0.5,
            sfx: true,
            sfx_conf: 0.25,
            layout_mask: true,
        }
    }
}

/// Text in a source script worth translating: kana/kanji, or Han characters for Chinese.
fn has_source_text(s: &str) -> bool {
    has_japanese(s)
        || s.chars()
            .any(|c| matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF))
}

/// An SFX candidate whose OCR text is mostly the overlapping dialogue's characters (i.e. the
/// dialogue itself was detected as SFX).
fn echoes_dialogue(sfx: &str, dialogue: &str) -> bool {
    let chars: Vec<char> = sfx.chars().filter(|c| c.is_alphanumeric()).collect();
    if chars.is_empty() {
        return true;
    }
    let hit = chars.iter().filter(|c| dialogue.contains(**c)).count();
    hit as f32 >= 0.8 * chars.len() as f32
}

fn verbose() -> bool {
    crate::config::verbose()
}

fn r2(secs: f64) -> Option<f64> {
    Some((secs * 100.0).round() / 100.0)
}

fn median_f64(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n.is_multiple_of(2) {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    } else {
        v[n / 2]
    }
}

/// Mean of a boolean layout mask over `[x1, x2) x [y1, y2)` (clamped).
fn mask_mean(m: &BitMask, x1: i32, y1: i32, x2: i32, y2: i32) -> f64 {
    let wi = m.w as i32;
    let hi = m.h as i32;
    let cx1 = x1.clamp(0, wi) as usize;
    let cy1 = y1.clamp(0, hi) as usize;
    let cx2 = x2.clamp(0, wi) as usize;
    let cy2 = y2.clamp(0, hi) as usize;
    if cx2 <= cx1 || cy2 <= cy1 {
        return 0.0;
    }
    let mut n = 0u64;
    let mut c = 0u64;
    for y in cy1..cy2 {
        for x in cx1..cx2 {
            n += 1;
            if m.data[y * m.w + x] {
                c += 1;
            }
        }
    }
    c as f64 / n as f64
}

#[derive(Debug, Clone, Serialize)]
pub struct Devices {
    pub detect: String,
    pub ocr: String,
    pub inpaint: String,
    pub translate: Option<String>,
    pub layout: Option<String>,
    pub moji: Option<String>,
    pub sfx_ocr: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Timings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detect: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ocr: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_model: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sfx: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inpaint: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub typeset: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlockInfo {
    pub kind: &'static str,
    pub union: [i32; 4],
    pub bubble: Option<[i32; 4]>,
    pub text: String,
    pub ocr_conf: f32,
    pub translation: String,
    pub fit: Option<serde_json::Value>,
}

/// The JSON document written to `<out>/<stem>.json` and returned to the caller.
#[derive(Debug, Clone, Serialize)]
pub struct PageInfo {
    pub input: String,
    pub output: String,
    pub size: [usize; 2],
    pub devices: Devices,
    pub timings_s: Timings,
    pub blocks: Vec<BlockInfo>,
}

/// Draw a 2px outline rectangle (Pillow `ImageDraw.rectangle(..., width=2)`).
fn draw_rect(img: &mut RgbImage, b: BBox, color: [u8; 3], width: i32) {
    let wi = img.w as i32;
    let hi = img.h as i32;
    let x1 = b[0].clamp(0, wi - 1);
    let y1 = b[1].clamp(0, hi - 1);
    let x2 = b[2].clamp(0, wi - 1);
    let y2 = b[3].clamp(0, hi - 1);
    let mut put = |x: i32, y: i32| {
        if x >= 0 && y >= 0 && x < wi && y < hi {
            let i = (y as usize * img.w + x as usize) * 3;
            img.data[i..i + 3].copy_from_slice(&color);
        }
    };
    for t in 0..width {
        for x in x1..=x2 {
            put(x, y1 + t);
            put(x, y2 - t);
        }
        for y in y1..=y2 {
            put(x1 + t, y);
            put(x2 - t, y);
        }
    }
}

/// Debug artifact: detector boxes (bubble blue, text-in-bubble red, free green, other gray)
/// and block unions (magenta) with their index.
fn draw_debug_boxes(
    img: &RgbImage,
    boxes: &[crate::detect::DetBox],
    blocks: &[Block],
    font: &Font,
) -> Result<RgbImage> {
    let mut im = img.clone();
    for b in boxes {
        let color = match b.label {
            crate::detect::LABEL_BUBBLE => [0, 120, 255],
            crate::detect::LABEL_TEXT_BUBBLE => [255, 0, 0],
            crate::detect::LABEL_TEXT_FREE => [0, 180, 0],
            _ => [128, 128, 128],
        };
        draw_rect(&mut im, b.bbox(), color, 2);
    }
    for (i, blk) in blocks.iter().enumerate() {
        draw_rect(&mut im, blk.union, [255, 0, 255], 2);
        let label = format!("#{i}");
        let colors = TextColors {
            fill: [255, 0, 255],
            stroke: None,
        };
        let layer = render_lines_layer(&[label], font, 11.0, 11.0, &colors);
        blit_top_left(
            &mut im,
            &layer,
            blk.union[0] + 2,
            (blk.union[1] - 12).max(0),
        );
    }
    Ok(im)
}

/// Collects raw stage timings and forwards each finished stage to a progress callback.
struct StageLog<'a> {
    items: Vec<(&'static str, f64)>,
    cb: &'a mut dyn FnMut(&'static str, f64),
}

impl StageLog<'_> {
    fn push(&mut self, (stage, secs): (&'static str, f64)) {
        (self.cb)(stage, secs);
        self.items.push((stage, secs));
    }
}

/// Result of [`Pipeline::translate`]: lettered page, clean plate, inpaint mask, optional debug
/// overlay and the page metadata.
pub struct PageOutput {
    pub image: RgbImage,
    pub clean: RgbImage,
    /// 8-bit inpaint mask (`w * h`, 255 = inpainted)
    pub mask: Vec<u8>,
    pub debug: Option<RgbImage>,
    pub info: PageInfo,
}

/// Loaded models + fonts, reused for every page.
pub struct Pipeline {
    detector: Detector,
    ocr: DialogueOcr,
    inpainter: LaMaInpaint,
    translator: Translator,
    moji: Option<MojiDetector>,
    sfx_ocr: Option<BaberuOcr>,
    layout: Option<KoharuLayout>,
    dialogue_font: Font,
    sfx_font: Font,
}

impl Pipeline {
    pub fn new(opts: &PipelineOptions, pref: DevicePref) -> Result<Self> {
        let root = project_root();
        // init ORT + CUDA once up front so the loader threads don't race on it
        crate::runtime::init_runtime()?;
        crate::runtime::cuda_ready();
        // the layout model has a fixed 1920x1920 input: ~1.2 s/page on CUDA but ~19 s/page on CPU.
        // Glyph masks need it; SFX only uses it as a filter and has a box-overlap fallback, so on
        // CPU it loads only when glyph masks are explicitly on.
        let layout_on_gpu = crate::runtime::resolve_device(pref, crate::runtime::Stage::Mask)
            == crate::runtime::Device::Cuda;
        let want_layout =
            (opts.layout_mask || (opts.sfx && layout_on_gpu)) && KoharuLayout::available();
        // models are independent: load them concurrently (~4 s sequential)
        let (detector, ocr, inpainter, translator, moji, sfx_ocr, layout) =
            std::thread::scope(|s| {
                let detector = s.spawn(|| Detector::new(pref).context("loading detector"));
                let ocr = s.spawn(|| DialogueOcr::new(&opts.lang, pref));
                let inpainter = s.spawn(|| LaMaInpaint::new(pref).context("loading inpainter"));
                let translator = s.spawn(|| {
                    make_translator(
                        &opts.backend,
                        &opts.lang,
                        pref,
                        &crate::config::translate_settings(),
                    )
                    .context("loading translator")
                });
                let moji = s.spawn(|| {
                    opts.sfx
                        .then(|| MojiDetector::new(pref).context("loading Moji detector"))
                        .transpose()
                });
                let sfx_ocr = s.spawn(|| {
                    opts.sfx
                        .then(|| BaberuOcr::new(pref).context("loading Baberu OCR"))
                        .transpose()
                });
                let layout = s.spawn(|| {
                    want_layout
                        .then(|| KoharuLayout::new(pref).context("loading Koharu layout model"))
                        .transpose()
                });
                let j = |e: Box<dyn std::any::Any + Send>| {
                    anyhow::anyhow!("model loader panicked: {e:?}")
                };
                anyhow::Ok((
                    detector.join().map_err(j)??,
                    ocr.join().map_err(j)??,
                    inpainter.join().map_err(j)??,
                    translator.join().map_err(j)??,
                    moji.join().map_err(j)??,
                    sfx_ocr.join().map_err(j)??,
                    layout.join().map_err(j)??,
                ))
            })?;
        let dialogue_font = Font::load(&root.join(DIALOGUE_FONT))?;
        let sfx_font = Font::load(&root.join(SFX_FONT))?;
        Ok(Self {
            detector,
            ocr,
            inpainter,
            translator,
            moji,
            sfx_ocr,
            layout,
            dialogue_font,
            sfx_font,
        })
    }

    /// One-line summary of the devices each stage resolved to.
    pub fn device_summary(&self, pref: DevicePref) -> String {
        format!(
            "device[{}]: detect={} ocr={} inpaint={} translate={} layout={} moji={} sfx_ocr={}",
            pref.as_str(),
            self.detector.device,
            self.ocr.device(),
            self.inpainter.device,
            self.translator.device(),
            self.layout.as_ref().map_or("none", |l| l.device.as_str()),
            self.moji.as_ref().map_or("none", |m| m.device.as_str()),
            self.sfx_ocr.as_ref().map_or("none", |o| o.device.as_str()),
        )
    }

    /// Translate one in-memory page. `progress(stage, secs)` fires as each stage finishes.
    pub fn translate(
        &mut self,
        img: &RgbImage,
        stem: &str,
        opts: &PipelineOptions,
        progress: &mut dyn FnMut(&'static str, f64),
    ) -> Result<PageOutput> {
        let (w, h) = (img.w, img.h);
        let mut timings = Timings::default();
        let mut raw = StageLog {
            items: Vec::new(),
            cb: progress,
        };

        // layout masks + Moji SFX detection only need the source image: run them on a side
        // thread (GPU) while detect -> OCR -> translate run here (CPU)
        let want_lm = opts.layout_mask || opts.sfx;
        let layout_m = self.layout.as_mut().filter(|_| want_lm);
        let moji_m = self.moji.as_mut().filter(|_| opts.sfx);
        let sfx_conf = opts.sfx_conf;
        let (boxes, mut blocks, side_lm, side_mo) = std::thread::scope(|s| -> Result<_> {
            let side = s.spawn(move || {
                let lm = layout_m.map(|l| {
                    let t = Instant::now();
                    let r = l.predict(img);
                    (r, t.elapsed().as_secs_f64())
                });
                let mo = moji_m.map(|m| m.detect(img, Some(sfx_conf)));
                (lm, mo)
            });
            // ---- 1. detection
            let t0 = Instant::now();
            let boxes = self.detector.detect(img, opts.conf)?;
            let dt = t0.elapsed().as_secs_f64();
            timings.detect = r2(dt);
            raw.push(("detect", dt));

            let mut blocks = reading_order(build_blocks(&boxes));

            // ---- 2. OCR (manga-ocr, dialogue)
            let t0 = Instant::now();
            let crops: Vec<RgbImage> = blocks
                .iter()
                .map(|b| {
                    let [x1, y1, x2, y2] = b.union;
                    img.crop(
                        (x1 - 4).max(0),
                        (y1 - 4).max(0),
                        (x2 + 4).min(w as i32),
                        (y2 + 4).min(h as i32),
                    )
                })
                .collect();
            let texts = self.ocr.recognize_batch(&crops)?;
            let dt = t0.elapsed().as_secs_f64();
            timings.ocr = r2(dt);
            raw.push(("ocr", dt));
            for (b, o) in blocks.iter_mut().zip(texts.iter()) {
                b.text = o.text.trim().to_string();
                b.ocr_conf = ((o.conf as f64 * 1000.0).round() / 1000.0) as f32;
                // ignore non-Japanese regions (logos, numbers, Latin text) and low-confidence reads
                if !has_source_text(&b.text) || o.conf < opts.min_ocr_conf {
                    b.text.clear();
                }
            }

            // ---- 3. translation (local Fume or OpenAI-compatible endpoint)
            let t0 = Instant::now();
            {
                let to_translate: Vec<usize> = (0..blocks.len())
                    .filter(|&i| !blocks[i].text.is_empty())
                    .collect();
                if !to_translate.is_empty() {
                    let lines: Vec<String> = to_translate
                        .iter()
                        .map(|&i| blocks[i].text.clone())
                        .collect();
                    let en = self.translator.translate_page(&lines)?;
                    for (i, e) in to_translate.into_iter().zip(en) {
                        blocks[i].translation = e.trim().to_string();
                    }
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            timings.translate = r2(dt);
            raw.push(("translate", dt));

            let (side_lm, side_mo) = side
                .join()
                .map_err(|_| anyhow::anyhow!("layout/SFX detection thread panicked"))?;
            Ok((boxes, blocks, side_lm, side_mo))
        })?;

        // ---- 4. glyph-level layout masks (Koharu): SFX filtering + inpaint mask
        let mut lm: Option<LayoutMasks> = None;
        if let Some((res, dt)) = side_lm {
            match res {
                Ok(m) => lm = Some(m),
                Err(e) => {
                    if verbose() {
                        eprintln!("layout predict failed: {e:#}");
                    }
                }
            }
            timings.mask_model = r2(dt);
            raw.push(("mask_model", dt));
        }
        let glyph: Option<&BitMask> = if opts.layout_mask {
            lm.as_ref().map(|m| &m.glyph)
        } else {
            None
        };

        // ---- 5. SFX: Moji `sfx` class + Koharu filter + Baberu OCR + lexicon/LLM
        if opts.sfx {
            let t0 = Instant::now();
            let mo = side_mo.context("SFX enabled but Moji detector not loaded")??;
            // without layout masks: individual dialogue text boxes with their block index. The
            // detector can return one text box spanning a nearby SFX, so overlap alone never drops
            // a candidate; it is dropped after OCR only if its text echoes that dialogue.
            let dialogue_rects: Vec<(BBox, usize)> = blocks
                .iter()
                .enumerate()
                .flat_map(|(i, b)| b.boxes.iter().map(move |&r| (r, i)))
                .collect();
            let mut cands: Vec<(BBox, Option<usize>)> = Vec::new();
            for mb in mo {
                if mb.label != CLS_SFX {
                    continue;
                }
                let box_ = mb.bbox();
                let [x1, y1, x2, y2] = box_;
                let area = (mb.w() * mb.h()).max(1) as f64;
                let cover = if let Some(lm) = lm.as_ref() {
                    // Koharu separates text / onomatopoeia / bubble pixels: skip anything that
                    // is dialogue (text or inside a bubble), keep free-floating SFX.
                    let sub_text = mask_mean(&lm.text, x1, y1, x2, y2);
                    let sub_bub = mask_mean(&lm.bubble, x1, y1, x2, y2);
                    if sub_text > 0.05 || sub_bub > 0.5 {
                        continue;
                    }
                    None
                } else {
                    dialogue_rects
                        .iter()
                        .find(|(ob, _)| {
                            let ox = (x2.min(ob[2]) - x1.max(ob[0])).max(0);
                            let oy = (y2.min(ob[3]) - y1.max(ob[1])).max(0);
                            (ox as i64 * oy as i64) as f64 > 0.6 * area
                        })
                        .map(|&(_, i)| i)
                };
                cands.push((box_, cover));
            }
            let sfx_texts: Vec<String> = if cands.is_empty() {
                Vec::new()
            } else {
                let crops: Vec<RgbImage> = cands
                    .iter()
                    .map(|&([x1, y1, x2, y2], _)| {
                        img.crop(
                            (x1 - 4).max(0),
                            (y1 - 4).max(0),
                            (x2 + 4).min(w as i32),
                            (y2 + 4).min(h as i32),
                        )
                    })
                    .collect();
                let sfx_ocr = self
                    .sfx_ocr
                    .as_mut()
                    .context("SFX enabled but Baberu OCR not loaded")?;
                sfx_ocr.recognize_batch(&crops)?
            };
            let mut sfx_blocks: Vec<Block> = Vec::new();
            for ((box_, cover), t) in cands.into_iter().zip(sfx_texts) {
                let t = t.trim().to_string();
                if cover.is_some_and(|i| echoes_dialogue(&t, &blocks[i].text)) {
                    continue;
                }
                if has_source_text(&t) {
                    let mut b = Block::new(vec![box_], box_, None, Kind::Sfx);
                    b.text = t;
                    sfx_blocks.push(b);
                }
            }
            if !sfx_blocks.is_empty() {
                let lines: Vec<String> = sfx_blocks.iter().map(|b| b.text.clone()).collect();
                let llm: Option<Vec<String>> = match self.translator.translate_sfx(&lines) {
                    Some(Ok(v)) => Some(v),
                    Some(Err(e)) => {
                        if verbose() {
                            eprintln!("SFX LLM translation failed: {e:#}");
                        }
                        None
                    }
                    None => None,
                };
                for (i, b) in sfx_blocks.iter_mut().enumerate() {
                    let mut t = llm
                        .as_ref()
                        .and_then(|v| v.get(i))
                        .map(|s| s.trim().to_string())
                        .unwrap_or_default();
                    if t.is_empty() {
                        t = lookup_sfx(&b.text).unwrap_or_default();
                    }
                    b.translation = t;
                }
                sfx_blocks.retain(|b| !b.translation.is_empty());
                blocks.extend(sfx_blocks);
            }
            let dt = t0.elapsed().as_secs_f64();
            timings.sfx = r2(dt);
            raw.push(("sfx", dt));
        }

        // ---- 6. inpaint mask + LaMa
        let mask = build_mask(
            h,
            w,
            &blocks,
            0.06,
            if glyph.is_some() { 3 } else { 2 },
            glyph,
        );
        let t0 = Instant::now();
        let clean = self.inpainter.inpaint(img, &mask)?;
        let dt = t0.elapsed().as_secs_f64();
        timings.inpaint = r2(dt);
        raw.push(("inpaint", dt));

        // ---- 7. lettering
        let mut final_img = clean.clone();
        // two passes: pass 0 measures the page's typical bubble font size, pass 1 letters with
        // every block capped relative to it so emphatic / roomy blocks don't balloon
        let mut font_cap: Option<f64> = None;
        let t0 = Instant::now();
        let wi = w as i32;
        let hi = h as i32;
        for pass in 0..2 {
            final_img = clean.clone();
            for i in 0..blocks.len() {
                if blocks[i].translation.is_empty() {
                    continue;
                }
                let kind = blocks[i].kind;
                let translation = blocks[i].translation.clone();
                if kind == Kind::Sfx {
                    let look = crate::sfx::measure_sfx(img, &clean, blocks[i].union);
                    let fit = typeset_sfx(
                        &mut final_img,
                        blocks[i].union,
                        look.as_ref(),
                        &translation,
                        &self.sfx_font,
                        opts.uppercase,
                        1.15,
                    )?;
                    blocks[i].fit = Some(fit);
                    continue;
                }
                let union_ = blocks[i].union;
                let bubble = blocks[i].bubble;
                let mut shorts: Vec<f64> = blocks[i]
                    .boxes
                    .iter()
                    .map(|b| (b[2] - b[0]).min(b[3] - b[1]) as f64)
                    .collect();
                // original glyph size (px): median of the short side of the constituent text boxes
                let glyph_px = median_f64(&mut shorts);
                let mut max_size = py_round(glyph_px * 1.10).max(6) as u32;
                if let Some(c) = font_cap {
                    let k = if bubble.is_some() { 1.35 } else { 1.2 };
                    max_size = max_size.min(py_round(c * k).max(6) as u32);
                }
                // neighbour rects: a block's bubble (or union) that must not be overlapped
                let others: Vec<BBox> = blocks
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, ob)| ob.bubble.unwrap_or(ob.union))
                    .collect();
                let free_rect = |r: BBox| !others.iter().any(|&o| overlaps(r, o));

                let mut box_: BBox = if let Some(bub) = bubble {
                    let [mut bx1, by1, mut bx2, by2] = bub;
                    let mut bw = bx2 - bx1;
                    let bh = by2 - by1;
                    // horizontal English needs width: reflow tall narrow bubbles, never spilling
                    // into a neighbour block
                    if (bh as f64) > bw as f64 * 1.5 {
                        let want = wi.min(bw.max((bh as f64 * 0.68) as i32));
                        let cx = (bx1 + bx2) / 2;
                        let mut chosen = bw;
                        let mut cand = want;
                        while cand > bw {
                            let nx1 = 0.max(cx - cand / 2);
                            let nx2 = wi.min(nx1 + cand);
                            if free_rect([nx1, by1, nx2, by2]) {
                                chosen = cand;
                                break;
                            }
                            cand -= 4;
                        }
                        if chosen > bw {
                            bx1 = 0.max(cx - chosen / 2);
                            bx2 = wi.min(bx1 + chosen);
                            bw = bx2 - bx1;
                        }
                    }
                    let (insx, insy) = (0.05f64, 0.07f64);
                    [
                        (bx1 as f64 + insx * bw as f64) as i32,
                        (by1 as f64 + insy * bh as f64) as i32,
                        (bx2 as f64 - insx * bw as f64) as i32,
                        (by2 as f64 - insy * bh as f64) as i32,
                    ]
                } else {
                    let [mut x1, y1, mut x2, y2] = union_;
                    let bw0 = x2 - x1;
                    let bh0 = y2 - y1;
                    if (bh0 as f64) > bw0 as f64 * 1.5 {
                        let want = wi.min((bh0 as f64 * 0.68) as i32);
                        let cx = (x1 + x2) / 2;
                        let mut chosen = bw0;
                        let mut cand = want;
                        while cand > bw0 {
                            let nx1 = 0.max(cx - cand / 2);
                            let nx2 = wi.min(nx1 + cand);
                            if free_rect([nx1, y1, nx2, y2]) {
                                chosen = cand;
                                break;
                            }
                            cand -= 4;
                        }
                        if chosen > bw0 {
                            x1 = 0.max(cx - chosen / 2);
                            x2 = wi.min(x1 + chosen);
                        }
                    }
                    let pad = 2.max((0.04 * ((x2 - x1).min(y2 - y1) as f64)) as i32);
                    [
                        0.max(x1 - pad),
                        0.max(y1 - pad),
                        wi.min(x2 + pad),
                        hi.min(y2 + pad),
                    ]
                };
                // keep dialogue text out of SFX lettering boxes
                for ob in blocks.iter() {
                    if ob.kind != Kind::Sfx {
                        continue;
                    }
                    let sr = ob.union;
                    if box_[0] < sr[2] && sr[0] < box_[2] && box_[1] < sr[3] && sr[1] < box_[3] {
                        if ((box_[1] + box_[3]) as f64) / 2.0 < ((sr[1] + sr[3]) as f64) / 2.0
                            && sr[1] - box_[1] >= 10
                        {
                            box_[3] = sr[1] - 1;
                        } else if box_[3] - sr[3] >= 10 {
                            box_[1] = sr[3] + 1;
                        }
                    }
                }
                let style = BlockStyle {
                    uppercase: opts.uppercase,
                    max_size,
                    ..Default::default()
                };
                // bubbles: fit to the real interior shape; widened (reflowed) or unmeasurable
                // bubbles fall back to the rectangle
                let seed = ((union_[0] + union_[2]) / 2, (union_[1] + union_[3]) / 2);
                // bubbles: traced interior, else an inscribed oval; rectangle only for free text
                let traced = bubble.and_then(|b| crate::shape::Shape::from_bubble(&clean, b, seed));
                if verbose() && bubble.is_some() && traced.is_none() {
                    eprintln!("[{stem}] block #{i}: bubble outline not traceable, using oval");
                }
                // traced interior first; bubbles that cannot take the text fall back to an oval
                let attempt = |img: &mut RgbImage, sh: &crate::shape::Shape, kind: &str| {
                    crate::shape::typeset_shape(
                        img,
                        sh,
                        kind,
                        &translation,
                        &self.dialogue_font,
                        &style,
                    )
                };
                let mut shaped = traced.and_then(|sh| attempt(&mut final_img, &sh, "traced"));
                if shaped.is_none()
                    && let Some(b) = bubble
                {
                    shaped = attempt(&mut final_img, &crate::shape::Shape::ellipse(b), "oval");
                }
                let fit = match shaped {
                    Some(f) => f,
                    None => typeset_block(
                        &mut final_img,
                        box_,
                        &translation,
                        &self.dialogue_font,
                        &style,
                    )?,
                };
                blocks[i].fit = Some(fit);
            }
            if pass == 0 {
                let mut sizes: Vec<f64> = blocks
                    .iter()
                    .filter(|b| b.kind != Kind::Sfx && b.bubble.is_some())
                    .filter_map(|b| b.fit.as_ref()?.get("font_size")?.as_f64())
                    .collect();
                if sizes.is_empty() {
                    break;
                }
                font_cap = Some(median_f64(&mut sizes));
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        timings.typeset = r2(dt);
        raw.push(("typeset", dt));

        if verbose() {
            let parts: Vec<String> = raw
                .items
                .iter()
                .map(|(k, v)| format!("{k}={v:.4}"))
                .collect();
            eprintln!("[{stem}] raw timings: {}", parts.join(" "));
        }

        // ---- 8. result
        let debug = if opts.debug {
            Some(draw_debug_boxes(img, &boxes, &blocks, &self.dialogue_font)?)
        } else {
            None
        };

        let devices = Devices {
            detect: self.detector.device.as_str().to_string(),
            ocr: self.ocr.device().as_str().to_string(),
            inpaint: self.inpainter.device.as_str().to_string(),
            translate: Some(self.translator.device().to_string()),
            layout: if glyph.is_some() {
                self.layout.as_ref().map(|l| l.device.as_str().to_string())
            } else {
                None
            },
            moji: self.moji.as_ref().map(|m| m.device.as_str().to_string()),
            sfx_ocr: self.sfx_ocr.as_ref().map(|o| o.device.as_str().to_string()),
        };
        let info = PageInfo {
            input: stem.to_string(),
            output: String::new(),
            size: [w, h],
            devices,
            timings_s: timings,
            blocks: blocks
                .iter()
                .map(|b| BlockInfo {
                    kind: b.kind.as_str(),
                    union: b.union,
                    bubble: b.bubble,
                    text: b.text.clone(),
                    ocr_conf: b.ocr_conf,
                    translation: b.translation.clone(),
                    fit: b.fit.clone(),
                })
                .collect(),
        };
        Ok(PageOutput {
            image: final_img,
            clean,
            mask,
            debug,
            info,
        })
    }

    /// Process one page file: writes `<out>/<stem>-translated.png`, plus debug images when
    /// `opts.debug` and `<out>/<stem>.json` when `opts.meta`.
    pub fn process_page(
        &mut self,
        img_path: &Path,
        out_dir: &Path,
        opts: &PipelineOptions,
    ) -> Result<PageInfo> {
        self.process_page_with(img_path, out_dir, opts, &mut |_, _| {})
    }

    /// [`Self::process_page`] with a per-stage progress callback.
    pub fn process_page_with(
        &mut self,
        img_path: &Path,
        out_dir: &Path,
        opts: &PipelineOptions,
        progress: &mut dyn FnMut(&'static str, f64),
    ) -> Result<PageInfo> {
        std::fs::create_dir_all(out_dir)
            .with_context(|| format!("creating output dir {}", out_dir.display()))?;
        let stem = img_path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("input path has no file stem")?
            .to_string();
        let img = RgbImage::load(img_path)?;
        let mut out = self.translate(&img, &stem, opts, progress)?;
        let final_path = out_dir.join(format!("{stem}-translated.png"));
        out.image.save_png(&final_path)?;
        if let Some(dbg) = &out.debug {
            dbg.save_png(&out_dir.join(format!("{stem}-01-detect.png")))?;
            save_gray_png(
                &out_dir.join(format!("{stem}-02-mask.png")),
                img.w,
                img.h,
                &out.mask,
            )?;
            out.clean
                .save_png(&out_dir.join(format!("{stem}-03-clean.png")))?;
        }
        out.info.input = img_path.display().to_string();
        out.info.output = final_path.display().to_string();
        if opts.meta {
            std::fs::write(
                out_dir.join(format!("{stem}.json")),
                serde_json::to_string_pretty(&out.info)?,
            )?;
        }
        Ok(out.info)
    }
}

/// Default output directory (`<project>/outputs`).
pub fn default_out_dir() -> PathBuf {
    project_root().join("outputs")
}
