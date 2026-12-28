//! Stage traits and the page job API. `Engine::gpu` + `Finisher::finish` process one page and emit
//! [`Event`]s with PROTOCOL.md semantics: `stage`, `blocks` (after detect, re-sent with
//! `source` after OCR and `translation` after translate), one `patch` per block
//! (`plate` erases, `text`/`sfx` letters; compose in `seq` order), then `done`.
//! The engine renders everything (D5); patches carry pixels, the server encodes them.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use image::{RgbImage, imageops};
use serde::Serialize;
use sumi_koharu::koharu_layout_highres::{Kind as LKind, Layout};
use sumi_letter::RgbImage as LImage;
use sumi_text::blocks::has_japanese;

use crate::inpaint::{Hole, holes};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Detect,
    Ocr,
    Translate,
    Inpaint,
    Letter,
    Sfx,
}

impl Stage {
    pub const ALL: [Stage; 6] = [
        Stage::Detect,
        Stage::Ocr,
        Stage::Translate,
        Stage::Inpaint,
        Stage::Letter,
        Stage::Sfx,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Detect => "detect",
            Stage::Ocr => "ocr",
            Stage::Translate => "translate",
            Stage::Inpaint => "inpaint",
            Stage::Letter => "letter",
            Stage::Sfx => "sfx",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockKind {
    Dialogue,
    Caption,
    Sfx,
}

/// A block as the protocol sends it (`rect` = [x, y, w, h] in source pixels).
#[derive(Debug, Clone, Serialize)]
pub struct Block {
    pub id: usize,
    pub kind: BlockKind,
    pub rect: [i32; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub translation: Option<String>,
    /// [x1, y1, x2, y2]
    #[serde(skip)]
    pub bbox: [i32; 4],
    #[serde(skip)]
    pub bubble: Option<[i32; 4]>,
    /// index into the layout's lettering
    #[serde(skip)]
    pub lettering: usize,
    /// SFX text came from the romaji fallback (no lexicon/LLM meaning)
    #[serde(skip)]
    pub sfx_fallback: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Layer {
    Plate,
    Text,
    Sfx,
}

/// One patch: draw `image` at `rect` ([x, y, w, h]) in `seq` order.
#[derive(Debug, Clone)]
pub struct Patch {
    pub seq: u32,
    pub rect: [u32; 4],
    pub layer: Layer,
    pub image: RgbImage,
}

#[derive(Debug, Clone)]
pub struct PageResult {
    pub image: RgbImage,
    pub plate: RgbImage,
    pub blocks: Vec<Block>,
    pub timings_ms: BTreeMap<&'static str, f64>,
    /// this page's dialogue source lines: the next page's depth-1 context (D19)
    pub source_lines: Vec<String>,
    pub patches: u32,
    pub inpaint_model: &'static str,
}

#[derive(Debug, Clone)]
pub enum Event {
    Stage(Stage),
    Blocks(Vec<Block>),
    Patch(Patch),
    Done(Box<PageResult>),
    Failed {
        stage: Option<Stage>,
        message: String,
    },
}

/// Cooperative cancellation of one page job (E1). Delivery ([`Cancel::send`]) and
/// [`Cancel::cancel`] share a lock, so once `cancel` returns no further event of the job is
/// delivered. Stages call [`Cancel::check`] at boundaries to stop early and free the GPU.
#[derive(Debug, Clone, Default)]
pub struct Cancel(Arc<(AtomicBool, Mutex<()>)>);

/// Error returned by [`Cancel::check`] once cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

impl Cancel {
    pub fn cancel(&self) {
        let _g = self.0.1.lock().unwrap_or_else(|e| e.into_inner());
        self.0.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.0.load(Ordering::SeqCst)
    }

    /// `Err(Cancelled)` once cancelled; call at stage boundaries.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            return Err(Cancelled.into());
        }
        Ok(())
    }

    /// Deliver `e` unless cancelled (atomic with respect to [`Cancel::cancel`]).
    pub fn send(&self, tx: &Sender<Event>, e: Event) {
        let _g = self.0.1.lock().unwrap_or_else(|e| e.into_inner());
        if !self.0.0.load(Ordering::SeqCst) {
            let _ = tx.send(e);
        }
    }
}

#[derive(Debug, Clone)]
pub struct PageOptions {
    pub stages: Vec<Stage>,
    /// BCP-47; "ja" filters OCR noise (no kana/kanji -> not translated)
    pub source_lang: String,
    pub uppercase: bool,
    /// previous page's source lines (depth 1, source only; D19/P1g)
    pub previous_source: Vec<String>,
}

impl Default for PageOptions {
    fn default() -> Self {
        Self {
            stages: Stage::ALL.to_vec(),
            source_lang: "ja".into(),
            uppercase: true,
            previous_source: Vec::new(),
        }
    }
}

impl PageOptions {
    pub fn has(&self, s: Stage) -> bool {
        self.stages.contains(&s)
    }
}

pub trait Detect {
    /// `pre` = [`Engine::prepare`]`(page)` (run ahead on the queue's prep thread).
    fn detect(&mut self, page: &RgbImage, pre: Vec<f32>) -> Result<Layout>;
    /// sub-timings of the last call (name, ms)
    fn split(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
}

pub trait Ocr {
    fn read(&mut self, crop: &RgbImage) -> Result<String>;
    /// Device the OCR session actually runs on (for diagnostics).
    fn device(&self) -> &'static str {
        "cpu"
    }
    /// Extra pixels of page context around a block's bbox (D24: Paddle zh needs 4 px).
    fn margin(&self) -> i32 {
        0
    }
}

pub trait Inpaint {
    fn inpaint(&mut self, page: &RgbImage, holes: &[Hole]) -> Result<RgbImage>;
    fn model(&self) -> &'static str;
    /// Run once at load so the first real page skips CUDA/cuDNN init and plan building.
    fn warm(&mut self, _page: &RgbImage) -> Result<()> {
        Ok(())
    }
}

pub trait Translate {
    /// Dialogue lines of one page in reading order, with depth-1 previous-page source context.
    fn page(&mut self, lines: &[String], previous: &[String]) -> Result<Vec<String>>;
    /// SFX lines; None = backend has no SFX path (the lexicon is used instead).
    fn sfx(&mut self, lines: &[String]) -> Option<Result<Vec<String>>>;
}

pub trait Letter {
    /// Letter one dialogue/caption block; returns the font size used.
    fn letter(
        &mut self,
        page: &mut LImage,
        clean: &LImage,
        block: &Block,
        max_size: u32,
        uppercase: bool,
    ) -> Result<Option<u32>>;
}

pub trait Sfx {
    fn letter(
        &mut self,
        page: &mut LImage,
        original: &LImage,
        clean: &LImage,
        block: &Block,
        uppercase: bool,
    ) -> Result<()>;
}

/// Loaded stages; owned by exactly one thread (the GPU queue worker).
pub struct Engine {
    pub detect: Box<dyn Detect>,
    pub ocr: Box<dyn Ocr>,
    pub inpaint: Box<dyn Inpaint>,
    pub translate: Option<Box<dyn Translate + Send>>,
    /// CPU post phase; the queue moves it to its post thread
    pub finish: Option<Finisher>,
    /// stage currently running (for `failed` events)
    pub stage: Option<Stage>,
    /// (stage, device) as loaded
    pub devices: Vec<(&'static str, String)>,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn bbox_of(b: [f32; 4], w: u32, h: u32) -> [i32; 4] {
    let c = |v: f32, m: u32| (v.max(0.0) as i32).min(m as i32);
    [
        c(b[0].floor(), w),
        c(b[1].floor(), h),
        c(b[2].ceil(), w),
        c(b[3].ceil(), h),
    ]
}

fn xywh(b: [i32; 4]) -> [i32; 4] {
    [b[0], b[1], b[2] - b[0], b[3] - b[1]]
}

fn grow(b: [i32; 4], by: i32, w: usize, h: usize) -> [i32; 4] {
    [
        (b[0] - by).max(0),
        (b[1] - by).max(0),
        (b[2] + by).min(w as i32),
        (b[3] + by).min(h as i32),
    ]
}

fn crop(img: &RgbImage, b: [i32; 4]) -> RgbImage {
    if b[2] <= b[0] || b[3] <= b[1] {
        return RgbImage::new(0, 0);
    }
    imageops::crop_imm(
        img,
        b[0] as u32,
        b[1] as u32,
        (b[2] - b[0]) as u32,
        (b[3] - b[1]) as u32,
    )
    .to_image()
}

pub fn to_l(i: &RgbImage) -> LImage {
    LImage::new(i.width() as usize, i.height() as usize, i.as_raw().clone())
}

pub fn from_l(i: &LImage) -> RgbImage {
    RgbImage::from_raw(i.w as u32, i.h as u32, i.data.clone()).expect("RGB buffer size")
}

/// Bounding box ([x1,y1,x2,y2], page pixels) of pixels in `win` that differ from `before`.
fn changed(before: &LImage, after: &LImage, win: [i32; 4]) -> Option<[i32; 4]> {
    let mut r = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for y in 0..before.h {
        for x in 0..before.w {
            let (px, py) = (win[0] as usize + x, win[1] as usize + y);
            if before.pixel(x, y) != after.pixel(px, py) {
                r = [
                    r[0].min(px as i32),
                    r[1].min(py as i32),
                    r[2].max(px as i32 + 1),
                    r[3].max(py as i32 + 1),
                ];
            }
        }
    }
    (r[0] < r[2]).then_some(r)
}

fn wanted(lang: &str, s: &str) -> bool {
    !s.is_empty() && (lang != "ja" || has_japanese(s))
}

/// Blocks from the layout, in Koharu reading order.
pub fn blocks_from(layout: &Layout) -> Vec<Block> {
    let (w, h) = (layout.width, layout.height);
    layout
        .lettering
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let bbox = bbox_of(l.bbox, w, h);
            let bubble = l
                .bubble
                .and_then(|b| layout.bubbles.get(b))
                .map(|b| bbox_of(b.bbox, w, h));
            let kind = match (l.kind, bubble) {
                (LKind::Onomatopoeia, _) => BlockKind::Sfx,
                (LKind::Text, Some(_)) => BlockKind::Dialogue,
                (LKind::Text, None) => BlockKind::Caption,
            };
            Block {
                id: i,
                kind,
                rect: xywh(bbox),
                source: None,
                translation: None,
                bbox,
                bubble,
                lettering: i,
                sfx_fallback: false,
            }
        })
        .collect()
}

/// Dialogue + SFX translations as (block index, text); runs on the translate thread.
fn translate_blocks(
    tr: &mut (dyn Translate + Send),
    lines: &[String],
    dialogue: &[usize],
    previous: &[String],
    sfx: &[usize],
    sfx_lines: &[String],
) -> Result<Vec<(usize, String, bool)>> {
    let mut out = Vec::new();
    if !dialogue.is_empty() {
        let r = tr.page(lines, previous)?;
        out.extend(
            dialogue
                .iter()
                .zip(r)
                .map(|(&i, e)| (i, e.trim().to_string(), false)),
        );
    }
    if !sfx.is_empty() {
        let llm = match tr.sfx(sfx_lines) {
            Some(Ok(v)) => Some(v),
            Some(Err(e)) => {
                eprintln!("warning: SFX translation failed: {e:#}");
                None
            }
            None => None,
        };
        for (k, &i) in sfx.iter().enumerate() {
            let mut t = llm
                .as_ref()
                .and_then(|v| v.get(k))
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            let mut fallback = false;
            if t.is_empty() {
                // lexicon first, then romaji only when it reads as a real sound (I3c)
                t = match sumi_sfx::lookup_sfx(&sfx_lines[k]) {
                    Some(v) => v,
                    None => {
                        fallback = true;
                        crate::romaji::sfx_fallback(&sfx_lines[k]).unwrap_or_default()
                    }
                };
            }
            out.push((i, t, fallback));
        }
    }
    Ok(out)
}

/// GPU-phase output handed to the post thread.
pub struct Mid {
    blocks: Vec<Block>,
    timings: BTreeMap<&'static str, f64>,
    source_lines: Vec<String>,
    /// inpainted page and the speculative holes it was run on
    inpainted: Option<(RgbImage, Vec<Hole>)>,
    inpaint_model: &'static str,
    t_all: Instant,
}

impl Engine {
    fn enter(&mut self, s: Stage, emit: &mut dyn FnMut(Event)) {
        self.stage = Some(s);
        emit(Event::Stage(s));
    }

    /// Process one page synchronously (no queue): GPU phase then post phase on this thread.
    pub fn run(
        &mut self,
        page: &RgbImage,
        opts: &PageOptions,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let cancel = Cancel::default();
        let mid = self.gpu(page, Self::prepare(page), opts, &cancel, emit)?;
        let f = self
            .finish
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("finisher moved to the queue"))?;
        f.finish(page, opts, mid, &cancel, emit)
    }

    /// CPU layout preprocess; the queue runs it on its prep thread while the GPU is busy.
    pub fn prepare(page: &RgbImage) -> Vec<f32> {
        crate::layout::preprocess(page)
    }

    /// GPU phase of one page (detect, OCR, translate ∥ inpaint); `pre` = [`Engine::prepare`].
    /// Emits `stage`/`blocks`; [`Finisher::finish`] does the rest.
    pub fn gpu(
        &mut self,
        page: &RgbImage,
        pre: Vec<f32>,
        opts: &PageOptions,
        cancel: &Cancel,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Mid> {
        cancel.check()?;
        let mut timings = BTreeMap::new();
        let t_all = Instant::now();

        self.enter(Stage::Detect, emit);
        let t = Instant::now();
        let layout = self.detect.detect(page, pre)?;
        timings.insert("detect", ms(t));
        for (k, v) in self.detect.split() {
            timings.insert(k, v);
        }
        let mut blocks = blocks_from(&layout);
        emit(Event::Blocks(blocks.clone()));

        cancel.check()?;
        if opts.has(Stage::Ocr) {
            self.enter(Stage::Ocr, emit);
            let t = Instant::now();
            let margin = self.ocr.margin();
            let (pw, ph) = (page.width() as usize, page.height() as usize);
            for b in &mut blocks {
                cancel.check()?;
                let c = crop(page, grow(b.bbox, margin, pw, ph));
                b.source = Some(self.ocr.read(&c)?.trim().to_string());
            }
            timings.insert("ocr", ms(t));
            emit(Event::Blocks(blocks.clone()));
        }
        let lang = opts.source_lang.as_str();
        let src = |b: &Block| b.source.clone().unwrap_or_default();
        let dialogue: Vec<usize> = (0..blocks.len())
            .filter(|&i| blocks[i].kind != BlockKind::Sfx && wanted(lang, &src(&blocks[i])))
            .collect();
        let source_lines: Vec<String> = dialogue.iter().map(|&i| src(&blocks[i])).collect();

        let do_tr = opts.has(Stage::Translate) && opts.has(Stage::Ocr) && self.translate.is_some();
        let sfx_idx: Vec<usize> = if do_tr && opts.has(Stage::Sfx) {
            (0..blocks.len())
                .filter(|&i| blocks[i].kind == BlockKind::Sfx && has_japanese(&src(&blocks[i])))
                .collect()
        } else {
            Vec::new()
        };
        let sfx_lines: Vec<String> = sfx_idx.iter().map(|&i| src(&blocks[i])).collect();
        // I3b: inpaint (GPU) runs while translate (network/CPU or a small GPU model) runs.
        // Holes are speculative: every block that may get a translation. A block whose
        // translation comes back empty keeps its original pixels in the plate.
        let cand: Vec<usize> = dialogue
            .iter()
            .chain(&sfx_idx)
            .map(|&i| blocks[i].lettering)
            .collect();
        let do_inp = do_tr && opts.has(Stage::Inpaint) && !cand.is_empty();
        let mut inpainted = None;
        cancel.check()?;
        if do_tr {
            self.enter(Stage::Translate, emit);
            if do_inp {
                self.enter(Stage::Inpaint, emit);
            }
            let tr = self.translate.as_deref_mut().expect("checked");
            let inp = &mut self.inpaint;
            let (lines, previous, dl, sl, si) = (
                &source_lines,
                &opts.previous_source,
                &dialogue,
                &sfx_lines,
                &sfx_idx,
            );
            let (tres, ires) = std::thread::scope(|s| {
                let h = s.spawn(move || {
                    let t = Instant::now();
                    let r = translate_blocks(tr, lines, dl, previous, si, sl);
                    (r, ms(t))
                });
                let ires = do_inp.then(|| {
                    let t = Instant::now();
                    let hs = holes(&layout, &cand);
                    let r = inp.inpaint(page, &hs).map(|c| (c, hs));
                    (r, ms(t))
                });
                (h.join(), ires)
            });
            let (tr_res, tr_ms) = tres.map_err(|_| anyhow::anyhow!("translate thread panicked"))?;
            timings.insert("translate", tr_ms);
            let translated = match tr_res {
                Ok(v) => v,
                Err(e) => {
                    self.stage = Some(Stage::Translate);
                    return Err(e);
                }
            };
            for (i, t, fb) in translated {
                blocks[i].sfx_fallback = fb;
                blocks[i].translation = (!t.is_empty()).then_some(t);
            }
            emit(Event::Blocks(blocks.clone()));
            if let Some((ir, inp_ms)) = ires {
                self.stage = Some(Stage::Inpaint);
                inpainted = Some(ir?);
                timings.insert("inpaint", inp_ms);
            }
        }
        self.stage = None;
        timings.insert("gpu", ms(t_all));
        Ok(Mid {
            blocks,
            timings,
            source_lines,
            inpainted,
            inpaint_model: self.inpaint.model(),
            t_all,
        })
    }
}

/// CPU post phase (plate compose, lettering, SFX). The queue runs it on its post thread so it
/// overlaps the next page's GPU phase (I3c).
pub struct Finisher {
    pub letter: Box<dyn Letter + Send>,
    pub sfx: Box<dyn Sfx + Send>,
    stage: Option<Stage>,
}

impl Finisher {
    pub fn new(letter: Box<dyn Letter + Send>, sfx: Box<dyn Sfx + Send>) -> Self {
        Self {
            letter,
            sfx,
            stage: None,
        }
    }

    /// stage currently running (for `failed` events)
    pub fn stage(&self) -> Option<Stage> {
        self.stage
    }

    /// Compose the plate, letter and SFX one page; emits patches, then `Done`.
    pub fn finish(
        &mut self,
        page: &RgbImage,
        opts: &PageOptions,
        mid: Mid,
        cancel: &Cancel,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        cancel.check()?;
        let Mid {
            blocks,
            mut timings,
            source_lines,
            inpainted,
            inpaint_model,
            t_all,
        } = mid;
        let t_post = Instant::now();
        let mut seq = 0u32;
        let mut plate = page.clone();
        if let Some((clean, hs)) = inpainted {
            self.stage = Some(Stage::Inpaint);
            let keep: HashSet<usize> = blocks
                .iter()
                .filter(|b| {
                    b.translation.is_some() && (b.kind != BlockKind::Sfx || opts.has(Stage::Sfx))
                })
                .map(|b| b.lettering)
                .collect();
            let kept: Vec<&Hole> = hs.iter().filter(|h| keep.contains(&h.lettering)).collect();
            for hole in &kept {
                let r = hole.rect;
                let (x0, y0) = (r.x as u32, r.y as u32);
                for y in y0..y0 + r.height {
                    for x in x0..x0 + r.width {
                        if hole.mask.get_pixel(x, y).0[0] != 0 {
                            plate.put_pixel(x, y, *clean.get_pixel(x, y));
                        }
                    }
                }
            }
            for hole in kept {
                let r = hole.rect;
                let b = [r.x, r.y, r.x + r.width as i32, r.y + r.height as i32];
                emit(Event::Patch(Patch {
                    seq,
                    rect: [r.x as u32, r.y as u32, r.width, r.height],
                    layer: Layer::Plate,
                    image: crop(&plate, b),
                }));
                seq += 1;
            }
        }

        let orig_l = to_l(page);
        let clean_l = to_l(&plate);
        let mut fin = clean_l.clone();
        let (pw, ph) = (fin.w, fin.h);
        let mut patch = |fin: &LImage,
                         before: &LImage,
                         win: [i32; 4],
                         layer: Layer,
                         emit: &mut dyn FnMut(Event)| {
            if let Some(r) = changed(before, fin, win) {
                emit(Event::Patch(Patch {
                    seq,
                    rect: [
                        r[0] as u32,
                        r[1] as u32,
                        (r[2] - r[0]) as u32,
                        (r[3] - r[1]) as u32,
                    ],
                    layer,
                    image: from_l(&fin.crop(r[0], r[1], r[2], r[3])),
                }));
                seq += 1;
            }
        };

        if opts.has(Stage::Letter) {
            self.stage = Some(Stage::Letter);
            emit(Event::Stage(Stage::Letter));
            let t = Instant::now();
            // pass 0 measures the page's bubble font size; pass 1 letters with a cap relative to it
            let mut cap: Option<f64> = None;
            for pass in 0..2 {
                fin = clean_l.clone();
                let mut sizes = Vec::new();
                for b in blocks
                    .iter()
                    .filter(|b| b.kind != BlockKind::Sfx && b.translation.is_some())
                {
                    cancel.check()?;
                    let [x1, y1, x2, y2] = b.bbox;
                    let mut max = (((x2 - x1).min(y2 - y1) as f64) * 1.1).round().max(6.0);
                    if let Some(c) = cap {
                        max = max.min(
                            (c * if b.bubble.is_some() { 1.35 } else { 1.2 })
                                .round()
                                .max(6.0),
                        );
                    }
                    let area = b.bubble.unwrap_or(b.bbox);
                    let win = grow(area, (area[2] - area[0]).max(area[3] - area[1]) / 2, pw, ph);
                    let before = (pass == 1).then(|| fin.crop(win[0], win[1], win[2], win[3]));
                    let size =
                        self.letter
                            .letter(&mut fin, &clean_l, b, max as u32, opts.uppercase)?;
                    if let (Some(s), Some(_)) = (size, b.bubble) {
                        sizes.push(s as f64);
                    }
                    if let Some(before) = before {
                        patch(&fin, &before, win, Layer::Text, emit);
                    }
                }
                if pass == 0 && !sizes.is_empty() {
                    sizes.sort_by(f64::total_cmp);
                    let n = sizes.len();
                    cap = Some(if n % 2 == 1 {
                        sizes[n / 2]
                    } else {
                        (sizes[n / 2 - 1] + sizes[n / 2]) / 2.0
                    });
                }
            }
            timings.insert("letter", ms(t));
        }

        if opts.has(Stage::Sfx) {
            self.stage = Some(Stage::Sfx);
            emit(Event::Stage(Stage::Sfx));
            let t = Instant::now();
            for b in blocks
                .iter()
                .filter(|b| b.kind == BlockKind::Sfx && b.translation.is_some())
            {
                cancel.check()?;
                let [x1, y1, x2, y2] = b.bbox;
                let win = grow(b.bbox, (x2 - x1).max(y2 - y1), pw, ph);
                let before = fin.crop(win[0], win[1], win[2], win[3]);
                self.sfx
                    .letter(&mut fin, &orig_l, &clean_l, b, opts.uppercase)?;
                patch(&fin, &before, win, Layer::Sfx, emit);
            }
            timings.insert("sfx", ms(t));
        }
        timings.insert("post", ms(t_post));
        timings.insert("total", ms(t_all));
        self.stage = None;
        emit(Event::Done(Box::new(PageResult {
            image: from_l(&fin),
            plate,
            blocks,
            timings_ms: timings,
            source_lines,
            patches: seq,
            inpaint_model,
        })));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_finds_the_edited_pixels() {
        let before = LImage::new(10, 10, vec![0; 300]);
        let mut after = before.clone();
        after.data[(3 * 10 + 4) * 3] = 9;
        after.data[(6 * 10 + 7) * 3 + 1] = 9;
        let win = [2, 2, 9, 9];
        let snap = before.crop(win[0], win[1], win[2], win[3]);
        assert_eq!(changed(&snap, &after, win), Some([4, 3, 8, 7]));
        assert_eq!(changed(&snap, &before, win), None);
    }

    #[test]
    fn ja_filter_drops_latin_noise() {
        assert!(wanted("ja", "よつば"));
        assert!(!wanted("ja", "ISBN 978"));
        assert!(wanted("en", "ISBN 978"));
        assert!(!wanted("ja", ""));
    }
}
