//! Engine runner for the GPU queue. Delegates to [`sumi_engine::Engine`] for every stage set it
//! supports, and adds the protocol's `inpaint`-without-`translate` subset (raw cleaned page:
//! erase every detected block), which the engine only runs speculatively alongside translate.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use image::{RgbImage, imageops};
use sumi_engine::inpaint::{cover_bubble_ink, holes};
use sumi_engine::pipeline::{blocks_from, group_bubbles};
use sumi_engine::queue::{Finish, JobInput, Runner};
use sumi_engine::{Block, Engine, Event, Finisher, Layer, Mid, PageResult, Patch, Stage};

use crate::hooks::Hold;

pub struct ServerRunner {
    engine: Engine,
    /// `--test-hooks --hold-stage`: block the worker after announcing that stage
    hold: Option<Arc<Hold>>,
}

pub enum ServerMid {
    Std(Mid),
    /// `done` was already emitted by the gpu phase (inpaint-only subset).
    InpaintOnly,
}

pub struct ServerFinisher {
    inner: Option<Finisher>,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

fn crop(img: &RgbImage, b: [i32; 4]) -> RgbImage {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let x0 = b[0].clamp(0, w);
    let y0 = b[1].clamp(0, h);
    let x1 = b[2].clamp(x0, w);
    let y1 = b[3].clamp(y0, h);
    if x1 <= x0 || y1 <= y0 {
        return RgbImage::new(0, 0);
    }
    imageops::crop_imm(
        img,
        x0 as u32,
        y0 as u32,
        (x1 - x0) as u32,
        (y1 - y0) as u32,
    )
    .to_image()
}

impl ServerRunner {
    pub fn new(engine: Engine, hold: Option<Arc<Hold>>) -> Self {
        Self { engine, hold }
    }
}

impl Runner for ServerRunner {
    type Pre = sumi_engine::Prepared;
    type Mid = ServerMid;
    type Fin = ServerFinisher;

    type PrepCfg = usize;
    fn prep_cfg(&self) -> usize {
        self.engine.detect.input_side()
    }
    fn prepare(side: &usize, input: &JobInput) -> sumi_engine::Prepared {
        Engine::prepare(&input.image, *side)
    }

    fn gpu(
        &mut self,
        input: &JobInput,
        pre: sumi_engine::Prepared,
        emit_raw: &mut dyn FnMut(Event),
    ) -> Result<ServerMid> {
        let hold = self.hold.clone();
        let engine_id = input.id;
        let mut wrapped = |e: Event| {
            let hit = match (&e, &hold) {
                (Event::Stage(s), Some(h)) => h.stage == s.as_str(),
                _ => false,
            };
            emit_raw(e);
            if hit && let Some(h) = &hold {
                h.reached(engine_id);
            }
        };
        let emit: &mut dyn FnMut(Event) = &mut wrapped;
        let opts = &input.options;
        if !(opts.has(Stage::Inpaint) && !opts.has(Stage::Translate)) {
            let mid = Engine::gpu(
                &mut self.engine,
                &input.image,
                pre,
                opts,
                &input.cancel,
                emit,
            )?;
            return Ok(ServerMid::Std(mid));
        }
        // inpaint-only subset: detect -> erase every detected block -> cleaned page
        let cancel = &input.cancel;
        cancel.check()?;
        let t_all = Instant::now();
        let mut timings: BTreeMap<&'static str, f64> = BTreeMap::new();
        timings.insert("prepare", pre.ms);
        self.engine.stage = Some(Stage::Detect);
        emit(Event::Stage(Stage::Detect));
        let t = Instant::now();
        let layout = self.engine.detect.detect(&input.image, pre.tensor)?;
        timings.insert("detect", ms(t));
        // E3 bubble units, as the full pipeline: side-by-side columns of one paragraph are one block
        let bubbles: Vec<Vec<usize>> = layout.bubbles.iter().map(|b| b.lettering.clone()).collect();
        let blocks: Vec<Block> = group_bubbles(blocks_from(&layout), &bubbles);
        emit(Event::Blocks(blocks.clone()));

        cancel.check()?;
        self.engine.stage = Some(Stage::Inpaint);
        emit(Event::Stage(Stage::Inpaint));
        let t = Instant::now();
        // every part of a unit is erased; missed glyph ink inside a bubble joins the nearest hole
        let keep: Vec<usize> = blocks
            .iter()
            .flat_map(|b| b.parts.iter().map(|p| p.0))
            .collect();
        let mut hs = holes(&layout, &keep);
        cover_bubble_ink(&mut hs, &layout, &input.image);
        let mut plate = input.image.clone();
        let mut seq = 0u32;
        if !hs.is_empty() {
            let clean = self.engine.inpaint.inpaint(&input.image, &hs)?;
            for hole in &hs {
                let r = hole.rect;
                let (x0, y0) = (r.x.max(0) as u32, r.y.max(0) as u32);
                for y in y0..(y0 + r.height).min(plate.height()) {
                    for x in x0..(x0 + r.width).min(plate.width()) {
                        if hole.mask.get_pixel(x, y).0[0] != 0 {
                            plate.put_pixel(x, y, *clean.get_pixel(x, y));
                        }
                    }
                }
            }
            // one plate patch per unit: the union of its parts' holes
            for blk in &blocks {
                let mut u: Option<[i32; 4]> = None;
                for hole in hs
                    .iter()
                    .filter(|h| blk.parts.iter().any(|p| p.0 == h.lettering))
                {
                    let r = hole.rect;
                    let b = [r.x, r.y, r.x + r.width as i32, r.y + r.height as i32];
                    u = Some(u.map_or(b, |a| {
                        [
                            a[0].min(b[0]),
                            a[1].min(b[1]),
                            a[2].max(b[2]),
                            a[3].max(b[3]),
                        ]
                    }));
                }
                let Some(b) = u else { continue };
                let (x0, y0) = (b[0].max(0), b[1].max(0));
                emit(Event::Patch(Patch {
                    seq,
                    rect: [x0 as u32, y0 as u32, (b[2] - x0) as u32, (b[3] - y0) as u32],
                    layer: Layer::Plate,
                    image: crop(&plate, [x0, y0, b[2], b[3]]),
                }));
                seq += 1;
            }
        }
        timings.insert("inpaint", ms(t));
        cancel.check()?;
        self.engine.stage = None;
        timings.insert("gpu", ms(t_all));
        timings.insert("total", ms(t_all) + pre.ms);
        let model = self.engine.inpaint.model();
        emit(Event::Done(Box::new(PageResult {
            image: plate.clone(),
            plate,
            blocks,
            timings_ms: timings,
            source_lines: Vec::new(),
            patches: seq,
            inpaint_model: model,
            untranslated: 0,
        })));
        Ok(ServerMid::InpaintOnly)
    }

    fn stage(&self) -> Option<Stage> {
        self.engine.stage
    }

    fn finisher(&mut self) -> Self::Fin {
        ServerFinisher {
            inner: Some(self.engine.finish.take().expect("finisher is taken once")),
        }
    }
}

impl Finish<ServerMid> for ServerFinisher {
    fn finish(
        &mut self,
        input: &JobInput,
        mid: ServerMid,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        match mid {
            ServerMid::Std(m) => {
                if let Some(f) = self.inner.as_mut() {
                    Finisher::finish(f, &input.image, &input.options, m, &input.cancel, emit)?;
                }
                Ok(())
            }
            ServerMid::InpaintOnly => Ok(()),
        }
    }

    fn stage(&self) -> Option<Stage> {
        self.inner.as_ref().and_then(|f| f.stage())
    }
}

/// Decode image bytes into the RGB page the engine works on.
pub fn decode_page(bytes: &[u8]) -> Result<RgbImage> {
    let img = image::load_from_memory(bytes).map_err(|e| anyhow::anyhow!("decode image: {e}"))?;
    Ok(img.to_rgb8())
}

/// Header-only image size (no full decode), used to validate uploads cheaply.
pub fn image_size(bytes: &[u8]) -> Option<[u32; 2]> {
    let r = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let (w, h) = r.into_dimensions().ok()?;
    (w > 0 && h > 0).then_some([w, h])
}
