//! Koharu Layout HighRes pure-Rust layout post-processing, compiled from
//! koharu-ml's torch-free files (config/layout/measure/order/outlined/rooms/
//! suppress) plus a pure-Rust port of the RF-DETR post-process.
//!
//! The vendored files live under `src/koharu_layout_highres/` (generated from
//! `upstream/` + `patches/koharu.patch`); this file and `processor.rs` are
//! Sumi's glue replacing the torch-dependent parts of Koharu's module.

#[allow(dead_code)]
mod config;
mod layout;
mod measure;
mod order;
mod outlined;
mod processor;
mod rooms;
mod suppress;

use image::RgbImage;
use rayon::prelude::*;

pub use self::{
    layout::{Bubble, Kind, Layout, Lettering, Panel},
    measure::{Outline, Typography},
    processor::Mask,
    rooms::{Split, split, straddles},
};

use self::{processor::Detection, suppress as sup};

/// The model's class thresholds, as Koharu's `Options` defaults override the
/// checkpoint's recommended thresholds.
#[derive(Clone, Copy, Debug)]
pub struct Thresholds {
    pub text: f32,
    pub onomatopoeia: f32,
    pub bubble: f32,
    pub panel: f32,
}

impl Default for Thresholds {
    fn default() -> Self {
        // koharu-ml mod.rs: ONOMATOPOEIA_THRESHOLD 0.4, BUBBLE_THRESHOLD 0.4;
        // config recommended: text 0.25, panel 0.4.
        Self {
            text: 0.25,
            onomatopoeia: 0.4,
            bubble: 0.4,
            panel: 0.4,
        }
    }
}

/// One kept detection after RF-DETR top-k + thresholds + one-label-per-query.
#[derive(Debug, Clone)]
pub struct Sel {
    pub query: usize,
    pub label: usize,
    pub score: f32,
    pub bbox: [f32; 4],
}

impl Sel {
    pub fn label_name(&self) -> &'static str {
        processor::CLASS_NAMES[self.label.min(4)]
    }
}

pub fn select(dets: &[f32], labels: &[f32], width: u32, height: u32, t: Thresholds) -> Vec<Sel> {
    processor::select(
        dets,
        labels,
        width,
        height,
        [t.text, t.onomatopoeia, t.bubble, t.panel],
    )
    .into_iter()
    .map(|s| Sel {
        query: s.query,
        label: s.label,
        score: s.score,
        bbox: s.bbox,
    })
    .collect()
}

pub fn mask_at(plane: &[f32], width: u32, height: u32) -> Mask {
    processor::mask_at(plane, 480, width, height)
}

/// [`mask_at`] for a `side` x `side` plane (re-exports at other input sizes, E4/D33).
pub fn mask_at_side(plane: &[f32], side: usize, width: u32, height: u32) -> Mask {
    processor::mask_at(plane, side, width, height)
}

/// Build the layout from postprocessed selections + page-space masks.
/// Runs exactly `Detected::layout`'s work: glyph-mask measure, merge, disjoint,
/// order, build.
pub fn layout_from(sels: Vec<Sel>, masks: Vec<Mask>, page: &RgbImage) -> Layout {
    let (w, h) = (page.width(), page.height());
    let mut detections: Vec<Detection> = sels
        .into_iter()
        .zip(masks)
        .map(|(s, mask)| Detection {
            label: processor::CLASS_NAMES[s.label.min(4)].to_owned(),
            score: s.score,
            bbox: s.bbox,
            mask,
        })
        .collect();
    sup::suppress(&mut detections);
    detections
        .par_iter_mut()
        .filter(|d| matches!(d.label.as_str(), "text" | "onomatopoeia"))
        .for_each(|d| {
            (d.mask, d.bbox) = measure::glyph_mask(&d.mask, d.bbox, page);
        });
    sup::merge(&mut detections);
    sup::disjoint(&mut detections);
    order::sort(&mut detections);
    layout::build(detections, w, h)
}

/// Old single-graph path: raw `labels` [1,300,5], `dets` [1,300,4],
/// `masks` [1,300,480,480] logits.
pub fn detect_layout(
    dets: &[f32],
    labels: &[f32],
    masks: &[f32],
    page: &RgbImage,
    t: Thresholds,
) -> Layout {
    let (w, h) = (page.width(), page.height());
    let sels = select(dets, labels, w, h, t);
    let planes: Vec<Mask> = sels
        .iter()
        .map(|s| {
            let at = s.query * 480 * 480;
            let plane = masks.get(at..at + 480 * 480).unwrap_or(&[]);
            mask_at(plane, w, h)
        })
        .collect();
    layout_from(sels, planes, page)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_at_crops_to_its_nonzero_bounding_box() {
        // A 480x480 plane with positive logits only in a small block near the
        // top-left; on a 480x480 page the mask is cropped to that block.
        let mut plane = vec![-1.0f32; 480 * 480];
        for y in 10..20 {
            for x in 30..40 {
                plane[y * 480 + x] = 1.0;
            }
        }
        let mask = mask_at(&plane, 480, 480);
        assert_eq!((mask.x, mask.y, mask.width, mask.height), (30, 10, 10, 10));
        assert!(mask.contains(35, 15));
        assert!(!mask.contains(29, 15));
        assert_eq!(mask.pixels.iter().filter(|&&p| p != 0).count(), 100);
    }

    #[test]
    fn layout_from_empty_detections_is_empty() {
        let page = RgbImage::new(32, 48);
        let layout = layout_from(Vec::new(), Vec::new(), &page);
        assert_eq!((layout.width, layout.height), (32, 48));
        assert!(layout.lettering.is_empty());
        assert!(layout.bubbles.is_empty());
        assert!(layout.panels.is_empty());
    }
}
