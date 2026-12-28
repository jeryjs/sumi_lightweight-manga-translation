//! Pure-Rust port of koharu-ml's RF-DETR postprocessing (the torch ops
//! replaced with plain loops; the logic follows koharu_layout_highres/processor.rs).
//! Reused from the P1d/P1f ORT harness; `mask_at` keeps the P1f bbox-limited
//! upsample.

const NUM_SELECT: usize = 160;
const NQ: usize = 300;
const NCLS: usize = 5;
const MASK_SIDE: usize = 480;
const TEXT: usize = 0;

pub(super) const CLASS_NAMES: [&str; NCLS] =
    ["text", "onomatopoeia", "bubble", "panel", "__background__"];

/// One query's detection, before `layout` relates them.
#[derive(Debug, Clone)]
pub(super) struct Detection {
    pub(super) label: String,
    pub(super) score: f32,
    pub(super) bbox: [f32; 4],
    pub(super) mask: Mask,
}

#[derive(Debug, Clone)]
pub struct Mask {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Mask {
    #[must_use]
    pub fn contains(&self, x: u32, y: u32) -> bool {
        let Some(local_x) = x.checked_sub(self.x) else {
            return false;
        };
        let Some(local_y) = y.checked_sub(self.y) else {
            return false;
        };
        if local_x >= self.width || local_y >= self.height {
            return false;
        }
        self.pixels
            .get(local_y as usize * self.width as usize + local_x as usize)
            .is_some_and(|value| *value != 0)
    }
}

fn one_label_per_query(queries: &[i64], labels: &[i64]) -> Vec<usize> {
    let mut chosen = std::collections::HashMap::new();
    for (index, (&query, &label)) in queries.iter().zip(labels).enumerate() {
        chosen
            .entry(query)
            .and_modify(|kept| {
                if label as usize == TEXT {
                    *kept = index;
                }
            })
            .or_insert(index);
    }
    let mut kept: Vec<usize> = chosen.into_values().collect();
    kept.sort_unstable();
    kept
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One kept detection after RF-DETR top-k + thresholds + one-label-per-query.
#[derive(Debug, Clone)]
pub(super) struct Selection {
    pub(super) query: usize,
    pub(super) label: usize,
    pub(super) score: f32,
    pub(super) bbox: [f32; 4],
}

/// Top 160 query/class pairs over all 5 classes, threshold, one label per query.
/// `dets`: [1,300,4] cxcywh normalised; `labels`: [1,300,5] logits.
pub(super) fn select(
    dets: &[f32],
    labels: &[f32],
    width: u32,
    height: u32,
    thresholds: [f32; 4],
) -> Vec<Selection> {
    let thr = [
        thresholds[0],
        thresholds[1],
        thresholds[2],
        thresholds[3],
        f32::INFINITY,
    ];
    let square = width.max(height) as f32;
    let mut scores = vec![0f32; NQ * NCLS];
    for (dst, &v) in scores.iter_mut().zip(labels.iter().take(NQ * NCLS)) {
        *dst = sigmoid(v);
    }
    let mut order: Vec<usize> = (0..NQ * NCLS).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(NUM_SELECT);

    let mut sel_scores = Vec::new();
    let mut sel_labels = Vec::new();
    let mut sel_queries = Vec::new();
    for &i in &order {
        let label = i % NCLS;
        if scores[i] > thr[label] {
            sel_scores.push(scores[i]);
            sel_labels.push(label as i64);
            sel_queries.push((i / NCLS) as i64);
        }
    }
    if sel_scores.is_empty() {
        return Vec::new();
    }
    let kept = one_label_per_query(&sel_queries, &sel_labels);
    let mut out = Vec::with_capacity(kept.len());
    for index in kept {
        let query = sel_queries[index] as usize;
        let label = sel_labels[index] as usize;
        let b = &dets[query * 4..query * 4 + 4];
        let (cx, cy, w, h) = (b[0], b[1], b[2], b[3]);
        let bbox = [
            (cx - w / 2.0) * square,
            (cy - h / 2.0) * square,
            (cx + w / 2.0) * square,
            (cy + h / 2.0) * square,
        ];
        out.push(Selection {
            query,
            label,
            score: sel_scores[index],
            bbox,
        });
    }
    out
}

/// Bilinear upsample of one 480x480 mask logit plane to the page's long-side
/// square, cropped to the page, `> 0`; returns the page-space mask cropped to
/// its non-zero bounding box.
pub(super) fn mask_at(plane: &[f32], width: u32, height: u32) -> Mask {
    let (w, h) = (width as usize, height as usize);
    let square = w.max(h);
    let scale = MASK_SIDE as f64 / square as f64;

    let sample = |dst: usize, len: usize| -> (usize, usize, f64) {
        let real = (scale * (dst as f64 + 0.5) - 0.5).max(0.0);
        let i0 = (real.floor() as usize).min(len - 1);
        let (i1, frac) = if i0 < len - 1 {
            (i0 + 1, real - i0 as f64)
        } else {
            (i0, 0.0)
        };
        (i0, i1, frac)
    };

    let empty = Mask {
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        pixels: Vec::new(),
    };
    if plane.len() < MASK_SIDE * MASK_SIDE {
        return empty;
    }
    let (mut area, mut minx, mut miny, mut maxx, mut maxy) =
        (0u32, usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        let (y0, y1, wy) = sample(y, MASK_SIDE);
        for x in 0..w {
            let (x0, x1, wx) = sample(x, MASK_SIDE);
            let v00 = plane[y0 * MASK_SIDE + x0] as f64;
            let v01 = plane[y0 * MASK_SIDE + x1] as f64;
            let v10 = plane[y1 * MASK_SIDE + x0] as f64;
            let v11 = plane[y1 * MASK_SIDE + x1] as f64;
            let top = v00 + (v01 - v00) * wx;
            let bot = v10 + (v11 - v10) * wx;
            let v = top + (bot - top) * wy;
            if v > 0.0 {
                area += 1;
                minx = minx.min(x);
                miny = miny.min(y);
                maxx = maxx.max(x);
                maxy = maxy.max(y);
            }
        }
    }
    if area == 0 {
        return empty;
    }
    let (x, y, right, bottom) = (minx as u32, miny as u32, maxx as u32 + 1, maxy as u32 + 1);
    let bw = right - x;
    let bh = bottom - y;
    let mut pixels = vec![0u8; (bw * bh) as usize];
    for yy in y..bottom {
        let (y0, y1, wy) = sample(yy as usize, MASK_SIDE);
        for xx in x..right {
            let (x0, x1, wx) = sample(xx as usize, MASK_SIDE);
            let v00 = plane[y0 * MASK_SIDE + x0] as f64;
            let v01 = plane[y0 * MASK_SIDE + x1] as f64;
            let v10 = plane[y1 * MASK_SIDE + x0] as f64;
            let v11 = plane[y1 * MASK_SIDE + x1] as f64;
            let top = v00 + (v01 - v00) * wx;
            let bot = v10 + (v11 - v10) * wx;
            let v = top + (bot - top) * wy;
            if v > 0.0 {
                pixels[((yy - y) * bw + (xx - x)) as usize] = 255;
            }
        }
    }
    Mask {
        x,
        y,
        width: bw,
        height: bh,
        pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::one_label_per_query;

    #[test]
    fn each_query_keeps_its_text_or_else_its_best_class() {
        // Selections by score: query 3 as onomatopoeia then text, query 5 as
        // a bubble, query 7 as a bubble then a panel.
        let queries = [3, 3, 5, 7, 7];
        let labels = [1, 0, 2, 2, 3];

        assert_eq!(one_label_per_query(&queries, &labels), [1, 2, 3]);
    }
}
