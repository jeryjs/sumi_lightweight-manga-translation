//! Stage traits and the page job API. `Engine::gpu` + `Finisher::finish` process one page and emit
//! [`Event`]s with PROTOCOL.md semantics: `stage`, `blocks` (after detect, re-sent with
//! `source` after OCR and `translation` after translate), one `patch` per block
//! (`plate` erases, `text`/`sfx` letters; compose in `seq` order), then `done`.
//! The engine renders everything (D5); patches carry pixels, the server encodes them.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use image::{RgbImage, imageops};
use serde::Serialize;
use sumi_koharu::koharu_layout_highres::{Kind as LKind, Layout};
use sumi_letter::RgbImage as LImage;
use sumi_letter::shape::Shape;
use sumi_text::lang::{Lang, Script, mixed_kana, page_script, script, stray_kana};

use crate::inpaint::{Hole, cover_bubble_ink, holes};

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
    /// index into the layout's lettering (the first of `parts`)
    #[serde(skip)]
    pub lettering: usize,
    /// (lettering index, bbox) of every lettering this block covers, in reading order: one for
    /// free text and SFX, all of a bubble's text letterings for a grouped bubble (E3)
    #[serde(skip)]
    pub parts: Vec<(usize, [i32; 4])>,
    /// E3: this unit's room in a balloon split into several units (Koharu `rooms`, as row spans);
    /// None = letter into the whole bubble
    #[serde(skip)]
    pub room: Option<Shape>,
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
    /// dialogue lines the translator gave no usable reply for (left untranslated): a page with
    /// any is not a good result and must not be cached as one (T3)
    pub untranslated: usize,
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
pub struct Cancel(Arc<(AtomicBool, Mutex<Option<Arc<crate::runtime::Interrupt>>>)>);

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
        let g = self.0.1.lock().unwrap_or_else(|e| e.into_inner());
        self.0.0.store(true, Ordering::SeqCst);
        // stop the model call that is running now instead of waiting for it (E9)
        if let Some(i) = g.as_ref() {
            i.terminate();
        }
    }

    /// While attached, [`Cancel::cancel`] also interrupts the running ORT call. Already
    /// cancelled: interrupts at once, so the first call of the job fails fast.
    pub fn attach(&self, i: Arc<crate::runtime::Interrupt>) {
        let mut g = self.0.1.lock().unwrap_or_else(|e| e.into_inner());
        if self.0.0.load(Ordering::SeqCst) {
            i.terminate();
        }
        *g = Some(i);
    }

    /// End of the job's GPU phase: a later cancel must not touch the next job's calls.
    pub fn detach(&self) {
        *self.0.1.lock().unwrap_or_else(|e| e.into_inner()) = None;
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
    /// BCP-47 or "auto" (the page language is the majority script of its blocks, see
    /// [`page_language`]); only blocks in the page language are translated
    pub source_lang: String,
    pub uppercase: bool,
    /// previous page's source lines (depth 1, source only; D19/P1g)
    pub previous_source: Vec<String>,
    /// custom instructions for prompt-taking translators (D43; local translators ignore them)
    pub instructions: String,
    /// send the current page image to a translator that accepts images (D44)
    pub vision: bool,
    /// asked for the context lines when translate starts; replaces `previous_source` (the server
    /// picks cross-page context at translate time and records what it gave, PROTOCOL.md)
    pub context: Option<ContextSource>,
}

/// Supplies the previous pages' source lines at translate start.
#[derive(Clone)]
pub struct ContextSource(pub std::sync::Arc<dyn Fn() -> Vec<String> + Send + Sync>);

impl std::fmt::Debug for ContextSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ContextSource")
    }
}

impl Default for PageOptions {
    fn default() -> Self {
        Self {
            stages: Stage::ALL.to_vec(),
            source_lang: "auto".into(),
            uppercase: true,
            previous_source: Vec::new(),
            instructions: String::new(),
            vision: false,
            context: None,
        }
    }
}

/// Long side of the page image sent to a vision translator (D44).
pub const PAGE_IMAGE_SIDE: u32 = 1024;

/// The current page for a vision translator: long side at most [`PAGE_IMAGE_SIDE`], JPEG q85,
/// as a `data:` URI. Encoded once per page.
pub fn page_image(page: &RgbImage) -> Result<String> {
    let (w, h) = page.dimensions();
    let long = w.max(h);
    let small;
    let img = if long > PAGE_IMAGE_SIDE {
        let s = PAGE_IMAGE_SIDE as f64 / long as f64;
        let (nw, nh) = (
            ((w as f64 * s).round() as u32).max(1),
            ((h as f64 * s).round() as u32).max(1),
        );
        small = image::imageops::resize(page, nw, nh, image::imageops::FilterType::Triangle);
        &small
    } else {
        page
    };
    let mut buf = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 85).encode_image(img)?;
    Ok(sumi_translate::data_uri("image/jpeg", &buf))
}

impl PageOptions {
    pub fn has(&self, s: Stage) -> bool {
        self.stages.contains(&s)
    }
}

pub trait Detect {
    /// `pre` = the [`Engine::prepare`]`(page)` tensor (run ahead on the queue's prep thread).
    fn detect(&mut self, page: &RgbImage, pre: Vec<f32>) -> Result<Layout>;
    /// Square side of the [`Engine::prepare`] tensor this detector takes (1920/1272/1032, D33);
    /// 0 = nothing is prepared ahead (`pre` is empty).
    fn input_side(&self) -> usize {
        0
    }
    /// Device the detector's sessions run on (for diagnostics).
    fn device(&self) -> &'static str {
        "cpu"
    }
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
    /// `lang` is the page language (D39: `ja`, `zh`, …; "" = undecided), which routes the call.
    /// `None` = that line got no usable translation (left untranslated, page marked).
    fn page(
        &mut self,
        lang: &str,
        lines: &[String],
        previous: &[String],
        extras: &sumi_translate::PageExtras,
    ) -> Result<Vec<Option<String>>>;
    /// The translator for `lang` would use a page image (so it is encoded only then).
    fn accepts_image(&mut self, _lang: &str) -> bool {
        false
    }
    /// SFX lines; None = backend has no SFX path (the lexicon is used instead).
    fn sfx(&mut self, lang: &str, lines: &[String]) -> Option<Result<Vec<Option<String>>>>;
}

/// Language code of a decided page language, for translator routing ("" = undecided).
fn lang_code(l: Option<Lang>) -> &'static str {
    l.map_or("", Lang::code)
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

/// Loads the OCR model of a route (D24/D49) when a page needs one the engine did not load.
pub type OcrLoader = Box<dyn FnMut(crate::OcrRoute) -> Result<Box<dyn Ocr>>>;

/// Loaded stages; owned by exactly one thread (the GPU queue worker).
pub struct Engine {
    pub detect: Box<dyn Detect>,
    pub ocr: Box<dyn Ocr>,
    /// route of `ocr` (the engine language's OCR)
    pub ocr_route: crate::OcrRoute,
    /// OCR models of other routes, loaded on first use for a page language the client gave
    pub ocr_routed: HashMap<crate::OcrRoute, Box<dyn Ocr>>,
    pub ocr_loader: Option<OcrLoader>,
    /// routes whose model failed to load (warned once; the language check skips them)
    pub ocr_failed: std::collections::HashSet<crate::OcrRoute>,
    pub inpaint: Box<dyn Inpaint>,
    pub translate: Option<Box<dyn Translate + Send>>,
    /// CPU post phase; the queue moves it to its post thread
    pub finish: Option<Finisher>,
    /// stage currently running (for `failed` events)
    pub stage: Option<Stage>,
    /// (stage, device) as loaded
    pub devices: Vec<(&'static str, String)>,
    /// interrupts the running model call on cancel (shared by every session)
    pub interrupt: Arc<crate::runtime::Interrupt>,
    /// (stage, reason) for stages that asked for CUDA but run on CPU; empty when none did
    pub cuda_fallbacks: Vec<(&'static str, String)>,
    /// D33 model tier and why it was chosen
    pub tier: crate::Tier,
    pub tier_reason: String,
    /// translate before inpaint instead of side by side ([`crate::RuntimeConfig::serial_translate`])
    pub serial_translate: bool,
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

/// Script every translator writes (English): blocks already in it are never translated.
const TARGET: Script = Script::Latin;

/// The page language: the given source language, or for "auto" the script with the most
/// blocks among `sources` (target-script blocks do not vote; ties ja > zh > ko > the rest).
/// An auto page voted Japanese whose Japanese blocks are mostly [`stray_kana`] (OCR noise on a
/// Korean/Latin/Cyrillic page) has no language: nothing on it is translated (D49). Latin and
/// unsupported scripts decide no language here (see [`routed_vote`]).
pub fn page_language<'a>(lang: &str, sources: impl IntoIterator<Item = &'a str>) -> Option<Lang> {
    if lang != "auto" {
        return Lang::parse(lang);
    }
    let texts: Vec<&str> = sources.into_iter().collect();
    let page = page_script(
        texts
            .iter()
            .filter_map(|t| script(t))
            .filter(|&s| s != TARGET),
    );
    if page == Some(Script::Ja) {
        let ja: Vec<&&str> = texts
            .iter()
            .filter(|t| script(t) == Some(Script::Ja))
            .collect();
        if ja.iter().filter(|t| stray_kana(t)).count() * 2 > ja.len() {
            return None;
        }
    }
    page.and_then(Lang::of_script)
}

/// D49: an auto page read again with a routed OCR model has that model's language when most
/// blocks with letters are in its script (Korean, Cyrillic), or, for Latin, when the language
/// check names es/fr/pt (English = already the target).
fn routed_vote(route: crate::OcrRoute, texts: &[String]) -> Option<Lang> {
    let majority = |s: Script| {
        let lettered: Vec<Script> = texts.iter().filter_map(|t| script(t)).collect();
        let n = lettered.iter().filter(|&&x| x == s).count();
        n >= 1 && n * 2 > lettered.len()
    };
    match route {
        crate::OcrRoute::Korean => majority(Script::Ko).then_some(Lang::Ko),
        crate::OcrRoute::Cyrillic => majority(Script::Cyrillic).then_some(Lang::Ru),
        crate::OcrRoute::Latin => sumi_text::lang::latin_lang(&texts.join(" ")),
        crate::OcrRoute::Charspot | crate::OcrRoute::Paddle => None,
    }
}

/// A block is translated when its script is the page language's. Han-only text (kanji titles,
/// 第101話) counts as Japanese on a Japanese page; text without letters never is. Latin text is
/// translated only on an es/fr/pt page (English is the target and never a page language).
fn wanted(page: Option<Lang>, s: &str) -> bool {
    match (page.map(Lang::script), script(s)) {
        (Some(p), Some(b)) => b == p || (p == Script::Ja && b == Script::Zh),
        _ => false,
    }
}

/// `idx` in the page language's reading order: Koharu's (right to left) for ja/zh, left to
/// right for es/fr/pt/ru/ko (D49).
fn read_order(blocks: &[Block], idx: Vec<usize>, page: Option<Lang>) -> Vec<usize> {
    if matches!(page, None | Some(Lang::Ja | Lang::Zh)) {
        return idx;
    }
    let boxes: Vec<[i32; 4]> = idx.iter().map(|&i| blocks[i].bbox).collect();
    crate::order::ltr(&boxes)
        .into_iter()
        .map(|k| idx[k])
        .collect()
}

fn dialogue_idx(blocks: &[Block], page: Option<Lang>) -> Vec<usize> {
    let idx = (0..blocks.len())
        .filter(|&i| {
            blocks[i].kind != BlockKind::Sfx
                && wanted(page, blocks[i].source.as_deref().unwrap_or(""))
        })
        .collect();
    read_order(blocks, idx, page)
}

/// Dialogue lines a page sends to the translator, in reading order (also the next page's
/// context).
pub fn dialogue_lines(blocks: &[Block], lang: &str) -> Vec<String> {
    let page = page_language(lang, blocks.iter().filter_map(|b| b.source.as_deref()));
    dialogue_idx(blocks, page)
        .into_iter()
        .map(|i| blocks[i].source.clone().unwrap_or_default())
        .collect()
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
                parts: vec![(i, bbox)],
                room: bubble
                    .and(l.room.as_ref())
                    .and_then(sumi_koharu::raster::row_spans)
                    .map(|(y0, rows)| Shape { y0, rows }),
                sfx_fallback: false,
            }
        })
        .collect()
}

fn union4(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// Text letterings of one balloon are columns of one paragraph when they share at least half
/// the shorter one's height (side by side); stacked or offset texts are separate lines or lobes.
fn same_paragraph(a: [i32; 4], b: [i32; 4]) -> bool {
    let overlap = a[3].min(b[3]) - a[1].max(b[1]);
    overlap * 2 >= (a[3] - a[1]).min(b[3] - b[1])
}

/// E3: one unit per paragraph of a speech bubble. `bubbles` = each bubble's lettering indices in
/// reading order (Koharu's `Bubble::lettering`). Consecutive text letterings that are columns of
/// one paragraph become one block (OCR'd per part, translated once, erased and lettered as a
/// unit). A balloon holding several units (conjoined lobes, stacked remarks) keeps each unit's
/// room so it is lettered there, not across the whole balloon; a balloon with one unit letters
/// into the whole bubble as before. Free text and SFX stay one block per lettering. `blocks` =
/// [`blocks_from`] output; a merged block takes its first member's slot, ids are renumbered.
pub fn group_bubbles(blocks: Vec<Block>, bubbles: &[Vec<usize>]) -> Vec<Block> {
    // lettering -> (bubble, unit, rank in reading order)
    let mut owner: Vec<Option<(usize, usize, usize)>> = vec![None; blocks.len()];
    let mut units_in = vec![0usize; bubbles.len()];
    for (bi, members) in bubbles.iter().enumerate() {
        let mut units: Vec<Vec<usize>> = Vec::new();
        for &i in members {
            if !blocks
                .get(i)
                .is_some_and(|b| b.kind != BlockKind::Sfx && b.bubble.is_some())
            {
                continue;
            }
            match units.last_mut() {
                Some(u)
                    if u.iter()
                        .any(|&j| same_paragraph(blocks[j].bbox, blocks[i].bbox)) =>
                {
                    u.push(i)
                }
                _ => units.push(vec![i]),
            }
        }
        units_in[bi] = units.len();
        for (ui, u) in units.iter().enumerate() {
            for (rank, &i) in u.iter().enumerate() {
                owner[i] = Some((bi, ui, rank));
            }
        }
    }
    let rank = |l: usize| owner.get(l).copied().flatten().map_or(0, |o| o.2);
    let mut out: Vec<Block> = Vec::with_capacity(blocks.len());
    let mut keep_room = Vec::with_capacity(blocks.len());
    let mut slot: HashMap<(usize, usize), usize> = HashMap::new();
    for b in blocks {
        let Some((bi, ui, _)) = owner.get(b.lettering).copied().flatten() else {
            keep_room.push(false);
            out.push(b);
            continue;
        };
        match slot.get(&(bi, ui)) {
            Some(&k) => {
                let g = &mut out[k];
                g.parts.extend(b.parts);
                g.bbox = union4(g.bbox, b.bbox);
                g.room = match (g.room.take(), b.room) {
                    (Some(x), Some(y)) => Some(x.union(&y)),
                    _ => None,
                };
            }
            None => {
                slot.insert((bi, ui), out.len());
                keep_room.push(units_in[bi] > 1);
                out.push(b);
            }
        }
    }
    for ((id, b), keep) in out.iter_mut().enumerate().zip(keep_room) {
        b.id = id;
        b.parts.sort_by_key(|p| rank(p.0));
        b.lettering = b.parts[0].0;
        b.rect = xywh(b.bbox);
        if !keep {
            b.room = None;
        }
    }
    out
}

/// Dialogue + SFX translations as (block index, text, romaji fallback), and the number of
/// dialogue lines left untranslated by a failed reply; runs on the translate thread.
#[allow(clippy::too_many_arguments)]
fn translate_blocks(
    tr: &mut (dyn Translate + Send),
    lang: &str,
    lines: &[String],
    dialogue: &[usize],
    previous: &[String],
    extras: &sumi_translate::PageExtras,
    sfx: &[usize],
    sfx_lines: &[String],
) -> (Vec<(usize, String, bool)>, usize) {
    let mut out = Vec::new();
    let mut untranslated = 0;
    if !dialogue.is_empty() {
        // a failed reply leaves the dialogue untranslated (original pixels); the page completes
        match tr.page(lang, lines, previous, extras) {
            Ok(r) => {
                for (&i, e) in dialogue.iter().zip(r) {
                    match e {
                        Some(e) => out.push((i, e.trim().to_string(), false)),
                        None => untranslated += 1,
                    }
                }
                if untranslated > 0 {
                    tracing::warn!(
                        stage = "translate",
                        lines = untranslated,
                        "translator gave no usable reply for some lines, left untranslated"
                    );
                }
            }
            Err(e) => {
                untranslated = dialogue.len();
                tracing::warn!(
                    stage = "translate",
                    error = %format!("{e:#}"),
                    "dialogue translation failed, left untranslated"
                )
            }
        }
    }
    if !sfx.is_empty() {
        let llm = match tr.sfx(lang, sfx_lines) {
            Some(Ok(v)) => Some(v),
            Some(Err(e)) => {
                tracing::warn!(stage = "sfx", error = %format!("{e:#}"), "SFX translation failed");
                None
            }
            None => None,
        };
        for (k, &i) in sfx.iter().enumerate() {
            let mut t = llm
                .as_ref()
                .and_then(|v| v.get(k).cloned().flatten())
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
    (out, untranslated)
}

/// Layout input prepared ahead of the detector, with the time the preparation took (ms).
pub struct Prepared {
    pub tensor: Vec<f32>,
    pub ms: f64,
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
    untranslated: usize,
}

impl Engine {
    /// The OCR for `route`: the loaded one, or another loaded once on first use.
    fn ocr_for(&mut self, route: crate::OcrRoute) -> Result<&mut dyn Ocr> {
        if route == self.ocr_route {
            return Ok(self.ocr.as_mut());
        }
        if !self.ocr_routed.contains_key(&route) {
            let load = self
                .ocr_loader
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("no OCR model for {route:?}"))?;
            let o = load(route)?;
            tracing::info!(route = ?route, device = o.device(), "OCR loaded for the page language");
            self.ocr_routed.insert(route, o);
        }
        Ok(self.ocr_routed.get_mut(&route).expect("inserted").as_mut())
    }

    /// Every block read again with the OCR of `route`, parts joined with a space; None when its
    /// model is not available (the language check then keeps the first reading).
    fn reread(
        &mut self,
        route: crate::OcrRoute,
        page: &RgbImage,
        blocks: &[Block],
        cancel: &Cancel,
    ) -> Result<Option<Vec<String>>> {
        if self.ocr_failed.contains(&route) {
            return Ok(None);
        }
        let ocr = match self.ocr_for(route) {
            Ok(o) => o,
            Err(e) => {
                tracing::warn!(route = ?route, error = %format!("{e:#}"), "page language check without this OCR model");
                self.ocr_failed.insert(route);
                return Ok(None);
            }
        };
        let margin = ocr.margin();
        let (pw, ph) = (page.width() as usize, page.height() as usize);
        let mut out = Vec::with_capacity(blocks.len());
        for b in blocks {
            let mut texts = Vec::with_capacity(b.parts.len());
            for &(_, bb) in &b.parts {
                cancel.check()?;
                let t = ocr.read(&crop(page, grow(bb, margin, pw, ph)))?;
                let t = t.trim();
                if !t.is_empty() {
                    texts.push(t.to_string());
                }
            }
            out.push(texts.join(" "));
        }
        Ok(Some(out))
    }

    /// D49 auto pages read by charspot: a Korean, Cyrillic or Latin page is read again with its
    /// routed model and voted on that script. Korean is checked when a block mixes kana with
    /// ASCII (charspot's Hangul noise) or stray kana left no language; Cyrillic and Latin when
    /// the charspot vote found no language. Returns the new language and the re-read texts.
    fn routed_check(
        &mut self,
        page: &RgbImage,
        blocks: &[Block],
        cancel: &Cancel,
    ) -> Result<Option<(Lang, Vec<String>)>> {
        let texts: Vec<&str> = blocks.iter().filter_map(|b| b.source.as_deref()).collect();
        let vote = page_language("auto", texts.iter().copied());
        let kana = texts.iter().any(|t| script(t) == Some(Script::Ja));
        let mut routes = Vec::new();
        if texts.iter().any(|t| mixed_kana(t)) || (vote.is_none() && kana) {
            routes.push(crate::OcrRoute::Korean);
        }
        if vote.is_none() && !texts.iter().all(|t| script(t).is_none()) {
            routes.extend([crate::OcrRoute::Cyrillic, crate::OcrRoute::Latin]);
        }
        for r in routes {
            if let Some(read) = self.reread(r, page, blocks, cancel)?
                && let Some(l) = routed_vote(r, &read)
            {
                return Ok(Some((l, read)));
            }
        }
        Ok(None)
    }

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
        let side = self.detect.input_side();
        let mid = self.gpu(page, Self::prepare(page, side), opts, &cancel, emit)?;
        let f = self
            .finish
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("finisher moved to the queue"))?;
        f.finish(page, opts, mid, &cancel, emit)
    }

    /// CPU layout preprocess, timed; the queue runs it on its prep thread while the GPU is busy.
    pub fn prepare(page: &RgbImage, side: usize) -> Prepared {
        let t = Instant::now();
        let tensor = if side == 0 {
            Vec::new()
        } else {
            crate::layout::preprocess(page, side)
        };
        Prepared { tensor, ms: ms(t) }
    }

    /// GPU phase of one page (detect, OCR, translate ∥ inpaint); `pre` = [`Engine::prepare`].
    /// Emits `stage`/`blocks`; [`Finisher::finish`] does the rest.
    pub fn gpu(
        &mut self,
        page: &RgbImage,
        pre: Prepared,
        opts: &PageOptions,
        cancel: &Cancel,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Mid> {
        cancel.check()?;
        self.interrupt.reset();
        cancel.attach(self.interrupt.clone());
        struct Detach<'a>(&'a Cancel);
        impl Drop for Detach<'_> {
            fn drop(&mut self) {
                self.0.detach();
            }
        }
        let _detach = Detach(cancel);
        let mut timings = BTreeMap::new();
        timings.insert("prepare", pre.ms);
        let t_all = Instant::now();

        self.enter(Stage::Detect, emit);
        let t = Instant::now();
        let layout = self.detect.detect(page, pre.tensor)?;
        timings.insert("detect", ms(t));
        for (k, v) in self.detect.split() {
            timings.insert(k, v);
        }
        let bubbles: Vec<Vec<usize>> = layout.bubbles.iter().map(|b| b.lettering.clone()).collect();
        let mut blocks = group_bubbles(blocks_from(&layout), &bubbles);
        emit(Event::Blocks(blocks.clone()));

        cancel.check()?;
        if opts.has(Stage::Ocr) {
            self.enter(Stage::Ocr, emit);
            let t = Instant::now();
            // D24/D49: a given language reads with its own model; auto uses the engine's
            let route = match opts.source_lang.as_str() {
                "auto" => self.ocr_route,
                l => crate::OcrRoute::for_lang(l),
            };
            let ocr = self.ocr_for(route)?;
            let margin = ocr.margin();
            let (pw, ph) = (page.width() as usize, page.height() as usize);
            // a grouped bubble is read per part (one column/line each) and joined in reading
            // order; parts without letters or in the target script are OCR noise
            let given = (opts.source_lang != "auto").then(|| Lang::parse(&opts.source_lang));
            let keep = |t: &str| match given {
                Some(page) => wanted(page, t),
                None => script(t).is_some_and(|s| s != TARGET),
            };
            for b in &mut blocks {
                let mut texts = Vec::with_capacity(b.parts.len());
                for &(_, bb) in &b.parts {
                    cancel.check()?;
                    let c = crop(page, grow(bb, margin, pw, ph));
                    let t = ocr.read(&c)?.trim().to_string();
                    if b.parts.len() == 1 || keep(&t) {
                        texts.push(t);
                    }
                }
                let cjk = matches!(script(&texts.concat()), Some(Script::Ja | Script::Zh));
                b.source = Some(texts.join(if cjk { "" } else { " " }));
            }
            timings.insert("ocr", ms(t));
            emit(Event::Blocks(blocks.clone()));
        }
        // D49: an auto page charspot cannot place is read again with the routed model
        let mut routed = None;
        if opts.has(Stage::Ocr)
            && opts.source_lang == "auto"
            && self.ocr_route == crate::OcrRoute::Charspot
        {
            let t = Instant::now();
            if let Some((l, read)) = self.routed_check(page, &blocks, cancel)? {
                tracing::info!(lang = l.code(), "page language from the routed OCR");
                for (b, t) in blocks.iter_mut().zip(read) {
                    b.source = Some(t);
                }
                routed = Some(l);
                emit(Event::Blocks(blocks.clone()));
            }
            timings.insert("ocr_check", ms(t));
        }
        // the page language: given, routed, else a script count of the OCR text
        let page_lang = routed.or_else(|| {
            page_language(
                &opts.source_lang,
                blocks.iter().filter_map(|b| b.source.as_deref()),
            )
        });
        let src = |b: &Block| b.source.clone().unwrap_or_default();
        let dialogue = dialogue_idx(&blocks, page_lang);
        let source_lines: Vec<String> = dialogue.iter().map(|&i| src(&blocks[i])).collect();

        let do_tr = opts.has(Stage::Translate) && opts.has(Stage::Ocr) && self.translate.is_some();
        let sfx_idx: Vec<usize> = if do_tr && opts.has(Stage::Sfx) {
            let idx = (0..blocks.len())
                .filter(|&i| {
                    blocks[i].kind == BlockKind::Sfx && wanted(page_lang, &src(&blocks[i]))
                })
                .collect();
            read_order(&blocks, idx, page_lang)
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
            .flat_map(|&i| blocks[i].parts.iter().map(|p| p.0))
            .collect();
        let do_inp = do_tr && opts.has(Stage::Inpaint) && !cand.is_empty();
        let mut inpainted = None;
        let mut untranslated = 0;
        cancel.check()?;
        if do_tr {
            self.enter(Stage::Translate, emit);
            if do_inp {
                self.enter(Stage::Inpaint, emit);
            }
            let previous_now = match &opts.context {
                Some(c) => (c.0)(),
                None => opts.previous_source.clone(),
            };
            let tr = self.translate.as_deref_mut().expect("checked");
            let inp = &mut self.inpaint;
            let (lines, previous, dl, sl, si) = (
                &source_lines,
                &previous_now,
                &dialogue,
                &sfx_lines,
                &sfx_idx,
            );
            // the translate thread logs under the current job span too
            let span = tracing::Span::current();
            let lang = lang_code(page_lang);
            let image = if opts.vision && !dl.is_empty() && tr.accepts_image(lang) {
                let t = Instant::now();
                let img = page_image(page);
                timings.insert("page_image", ms(t));
                match img {
                    Ok(u) => Some(u),
                    Err(e) => {
                        tracing::warn!(error = %format!("{e:#}"), "page image not encoded, translating without it");
                        None
                    }
                }
            } else {
                None
            };
            let extras = sumi_translate::PageExtras {
                instructions: opts.instructions.clone(),
                image,
                source_lang: lang.to_string(),
            };
            let extras = &extras;
            let serial = self.serial_translate;
            let (tres, ires) = std::thread::scope(|s| {
                let mut h = Some(s.spawn(move || {
                    let _job = span.enter();
                    let t = Instant::now();
                    let r = translate_blocks(tr, lang, lines, dl, previous, extras, si, sl);
                    (r, ms(t))
                }));
                // small CPUs: translate first, then inpaint gets every core
                let early = if serial {
                    h.take().map(|h| h.join())
                } else {
                    None
                };
                let ires = do_inp.then(|| {
                    let t = Instant::now();
                    let mut hs = holes(&layout, &cand);
                    cover_bubble_ink(&mut hs, &layout, page);
                    let r = inp.inpaint(page, &hs).map(|c| (c, hs));
                    (r, ms(t))
                });
                let tres = match early {
                    Some(r) => r,
                    None => h.take().expect("translate thread spawned").join(),
                };
                (tres, ires)
            });
            let ((tr_res, missed), tr_ms) =
                tres.map_err(|_| anyhow::anyhow!("translate thread panicked"))?;
            untranslated = missed;
            timings.insert("translate", tr_ms);
            for (i, t, fb) in tr_res {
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
            untranslated,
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
            untranslated,
        } = mid;
        let t_post = Instant::now();
        let mut seq = 0u32;
        let mut plate = page.clone();
        if let Some((clean, hs)) = inpainted {
            self.stage = Some(Stage::Inpaint);
            // one plate patch per kept block: a grouped bubble's holes share one patch (E3)
            let by_l: HashMap<usize, &Hole> = hs.iter().map(|h| (h.lettering, h)).collect();
            let mut rects = Vec::new();
            for b in blocks.iter().filter(|b| {
                b.translation.is_some() && (b.kind != BlockKind::Sfx || opts.has(Stage::Sfx))
            }) {
                let mut u: Option<[i32; 4]> = None;
                for hole in b.parts.iter().filter_map(|p| by_l.get(&p.0)) {
                    let r = hole.rect;
                    let (x0, y0) = (r.x as u32, r.y as u32);
                    for y in y0..y0 + r.height {
                        for x in x0..x0 + r.width {
                            if hole.mask.get_pixel(x, y).0[0] != 0 {
                                plate.put_pixel(x, y, *clean.get_pixel(x, y));
                            }
                        }
                    }
                    let hb = [r.x, r.y, r.x + r.width as i32, r.y + r.height as i32];
                    u = Some(u.map_or(hb, |a| union4(a, hb)));
                }
                rects.extend(u);
            }
            for b in rects {
                emit(Event::Patch(Patch {
                    seq,
                    rect: [
                        b[0] as u32,
                        b[1] as u32,
                        (b[2] - b[0]) as u32,
                        (b[3] - b[1]) as u32,
                    ],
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
        // prepare ran before t_all (on the prep thread or inline): total is the page's whole work
        let prepare = timings.get("prepare").copied().unwrap_or(0.0);
        timings.insert("total", ms(t_all) + prepare);
        self.stage = None;
        emit(Event::Done(Box::new(PageResult {
            image: from_l(&fin),
            plate,
            blocks,
            timings_ms: timings,
            source_lines,
            patches: seq,
            inpaint_model,
            untranslated,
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

    fn blk(i: usize, kind: BlockKind, bbox: [i32; 4], bubble: Option<[i32; 4]>) -> Block {
        Block {
            id: i,
            kind,
            rect: xywh(bbox),
            source: None,
            translation: None,
            bbox,
            bubble,
            lettering: i,
            parts: vec![(i, bbox)],
            room: bubble.map(|_| Shape::rect(bbox)),
            sfx_fallback: false,
        }
    }

    #[test]
    fn bubble_columns_merge_and_lobes_keep_their_rooms() {
        let a = Some([100, 0, 400, 600]);
        let b = Some([500, 0, 600, 100]);
        let blocks = vec![
            blk(0, BlockKind::Dialogue, [300, 10, 350, 200], a), // right column
            blk(1, BlockKind::Dialogue, [150, 20, 200, 250], a), // left column, same paragraph
            blk(2, BlockKind::Caption, [0, 400, 50, 500], None), // free text
            blk(3, BlockKind::Sfx, [220, 100, 260, 140], a),     // SFX inside the bubble
            blk(4, BlockKind::Dialogue, [520, 10, 560, 90], b),  // single-text bubble
            blk(5, BlockKind::Dialogue, [200, 400, 260, 550], a), // lower lobe of bubble A
        ];
        // bubble A reads left column first: parts follow the bubble's reading order
        let g = group_bubbles(blocks, &[vec![1, 0, 3, 5], vec![4]]);
        assert_eq!(g.iter().map(|b| b.id).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        let parts: Vec<Vec<usize>> = g
            .iter()
            .map(|b| b.parts.iter().map(|p| p.0).collect())
            .collect();
        assert_eq!(parts, [vec![1, 0], vec![2], vec![3], vec![4], vec![5]]);
        assert_eq!(g[0].lettering, 1);
        assert_eq!(g[0].bbox, [150, 10, 350, 250]);
        assert_eq!(g[0].rect, [150, 10, 200, 240]);
        // bubble A has two units: each keeps its room (the columns' rooms joined)
        assert_eq!(
            g[0].room.as_ref().map(Shape::bbox),
            Some([150, 10, 350, 250])
        );
        assert_eq!(
            g[4].room.as_ref().map(Shape::bbox),
            Some([200, 400, 260, 550])
        );
        // one-unit bubble, free text and SFX letter as before
        assert!(g[1].room.is_none() && g[2].room.is_none() && g[3].room.is_none());
        assert_eq!(g[2].kind, BlockKind::Sfx);
    }

    fn src(kind: BlockKind, s: &str) -> Block {
        let mut b = blk(0, kind, [0, 0, 10, 10], None);
        b.source = Some(s.to_string());
        b
    }

    #[test]
    fn page_language_vote() {
        let ja = |v: &[&str]| page_language("auto", v.iter().copied());
        assert_eq!(ja(&["よつば", "ゴミ箱", "ISBN 978"]), Some(Lang::Ja)); // 2 ja + 1 latin
        assert_eq!(ja(&["你好", "谢谢", "よつば"]), Some(Lang::Zh));
        assert_eq!(ja(&["你好", "よつば"]), Some(Lang::Ja)); // tie: ja > zh
        assert_eq!(ja(&["안녕", "你好"]), Some(Lang::Zh)); // tie: zh > ko
        assert_eq!(ja(&["안녕", "Привет"]), Some(Lang::Ko)); // tie: ko > rest
        assert_eq!(ja(&["HELLO", "…"]), None); // the target script does not vote
        assert_eq!(page_language("ja", ["你好", "你好"]), Some(Lang::Ja)); // given wins
    }

    #[test]
    fn ltr_languages_read_left_to_right() {
        let b = |x: i32, s: &str| {
            let mut k = blk(0, BlockKind::Dialogue, [x, 0, x + 100, 50], None);
            k.bbox = [x, 0, x + 100, 50];
            k.source = Some(s.to_string());
            k
        };
        // detected right to left (Koharu order)
        let es = [b(500, "Segundo"), b(0, "Primero")];
        assert_eq!(dialogue_lines(&es, "es"), ["Primero", "Segundo"]);
        let ja = [b(500, "いち"), b(0, "に")];
        assert_eq!(dialogue_lines(&ja, "ja"), ["いち", "に"]); // ja keeps Koharu's order
    }

    #[test]
    fn routed_votes() {
        use crate::OcrRoute::*;
        let v =
            |r, t: &[&str]| routed_vote(r, &t.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(
            v(Korean, &["완벽해", "안돼!", "꿈도 꾸지 마!", "•"]),
            Some(Lang::Ko)
        );
        assert_eq!(v(Korean, &["ISBN 978", "안"]), None); // half is not a majority
        assert_eq!(
            v(Cyrillic, &["Даже не думай об этом", " aх… идеально"]),
            Some(Lang::Ru)
        );
        assert_eq!(v(Cyrillic, &["Ah parfait"]), None);
        let es = [
            "iDibs!",
            "No, mami! mami!",
            "iSe puede saber que estas haciendo aqui?",
            "Hemos estado meses buscandote.",
        ];
        assert_eq!(v(Latin, &es), Some(Lang::Es));
        assert_eq!(v(Latin, &["9dIHSScaSiTE(AN7)"]), None); // yotsuba ch102_p013 label
        assert_eq!(
            v(
                Latin,
                &[
                    "Oh, you're here already?",
                    "Come on, let's go get some lunch."
                ]
            ),
            None
        );
    }

    #[test]
    fn latin_pages_translate_only_as_a_latin_language() {
        assert!(wanted(Some(Lang::Es), "Hola"));
        assert!(!wanted(Some(Lang::Ja), "Hola"));
        assert!(wanted(Some(Lang::Ru), "Привет"));
        assert!(!wanted(None, "Hello"));
        assert_eq!(page_language("en", ["Hello"]), None); // English source = already target
        assert_eq!(
            page_language("auto", ["Привет", "Как дела"]),
            Some(Lang::Ru)
        );
    }

    #[test]
    fn stray_kana_pages_are_skipped() {
        let auto = |v: &[&str]| page_language("auto", v.iter().copied());
        // LS1 es_ep38_P03 / ru_ep32_P04: one stray kana block on a Latin/Cyrillic page
        let es = [
            "と?",
            "iDibs!",
            "No,iami!iami!",
            "Hemosestadomesesbuscandote.",
        ];
        assert_eq!(auto(&es), None);
        assert_eq!(
            auto(&["", "MOPKOBMK!!", "ッ!!", "NoTOMyyTO9HeBbIrA9"]),
            None
        );
        // LS1 ko_ep03_P05: charspot garbage on a Korean page
        assert_eq!(
            auto(&[
                "2t,01ラテのI11スレoト7Hスコ01…",
                "スイチUre2!そalイ1urE7トは1そ15そnルト1…"
            ]),
            None
        );
        // real one-letter Japanese blocks do not sink a Japanese page
        assert_eq!(
            auto(&["お", "お!?", "なにしてんの?", "よつばだよ"]),
            Some(Lang::Ja)
        );
        // a given language is never second-guessed
        assert_eq!(page_language("ja", ["と?"]), Some(Lang::Ja));
    }

    #[test]
    fn given_language_skips_target_and_noise() {
        let ja = Some(Lang::Ja);
        assert!(wanted(ja, "よつば"));
        assert!(wanted(ja, "最終兵器登場!")); // kanji-only title on a ja page
        assert!(!wanted(ja, "ISBN 978"));
        assert!(!wanted(ja, "ッシャaebaッi")); // Latin label with stray kana
        assert!(!wanted(ja, "…"));
        assert!(!wanted(ja, ""));
        assert!(!wanted(Some(Lang::Zh), "よつば"));
        assert!(!wanted(None, "よつば"));
    }

    #[test]
    fn t1_corpus_pages() {
        use BlockKind::{Caption, Dialogue, Sfx};
        // page02-toradora (gpu-8g block sources): all Japanese and the kanji title translated
        let page02: Vec<Block> = [
            (Dialogue, "げ。"),
            (Caption, "とらドラ〜"),
            (Dialogue, "アンタ一人じゃなかったの?"),
            (Caption, "最終兵器登場!"),
            (Caption, "わかってないんだから。"),
            (Dialogue, "誰が…"),
            (Sfx, "ひそ♡"),
            (Dialogue, "…"),
            (
                Caption,
                "原作☆竹宮ゆゆこ作画☆絶叫キャラクターデザイン・ヤス",
            ),
        ]
        .iter()
        .map(|&(k, s)| src(k, s))
        .collect();
        let lines = dialogue_lines(&page02, "auto");
        assert_eq!(lines.len(), 7);
        assert!(lines.iter().any(|l| l == "最終兵器登場!") && !lines.iter().any(|l| l == "…"));
        assert_eq!(lines, dialogue_lines(&page02, "ja"));
        // ch102_p013: only the OCR'd HI-LAC BRUSH package label -> nothing to translate
        let p013 = [src(Caption, "9dIHSScaSiTE(AN7)")];
        assert!(dialogue_lines(&p013, "auto").is_empty() && dialogue_lines(&p013, "ja").is_empty());
        // ch103_p011: bread packaging read as SFX -> Latin, not translated either way
        let page = page_language("auto", ["ッシャaebaッi"]);
        assert_eq!(page, None);
        assert!(!wanted(page, "ッシャaebaッi") && !wanted(Some(Lang::Ja), "ッシャaebaッi"));
    }
}
