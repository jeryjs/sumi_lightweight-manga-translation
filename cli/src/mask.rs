//! Inpaint masks: glyph-level (from the Koharu layout model) with a padded-rectangle
//! fallback, then morphological dilation with OpenCV's 3x3 ellipse (cross) kernel.

use crate::blocks::{BBox, Block};

/// A page-sized boolean mask.
#[derive(Debug, Clone)]
pub struct BitMask {
    pub w: usize,
    pub h: usize,
    pub data: Vec<bool>,
}

impl BitMask {
    pub fn new_false(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![false; w * h],
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> bool {
        self.data[y * self.w + x]
    }
}

/// Python's `round()`: round half to even.
pub fn py_round(x: f64) -> i64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        f as i64 + 1
    } else if d < 0.5 {
        f as i64
    } else {
        let fi = f as i64;
        if fi % 2 == 0 { fi } else { fi + 1 }
    }
}

/// Inpaint mask (0 or 255) for every translated block.
///
/// With `glyph_mask` (Koharu text|onomatopoeia pixel mask) only the glyph pixels inside each
/// translated block's padded bbox are erased, so artwork behind free text / SFX survives.
/// Blocks where the glyph mask has fewer than 8 pixels fall back to padded rectangles.
pub fn build_mask(
    h: usize,
    w: usize,
    blocks: &[Block],
    pad_ratio: f64,
    dilate_iters: u32,
    glyph_mask: Option<&BitMask>,
) -> Vec<u8> {
    let mut mask = vec![0u8; h * w];
    let wi = w as i32;
    let hi = h as i32;
    for b in blocks {
        if b.translation.is_empty() {
            continue;
        }
        if let Some(gm) = glyph_mask {
            let (x1, y1, x2, y2) = (
                b.boxes.iter().map(|bx| bx[0]).min().unwrap_or(0),
                b.boxes.iter().map(|bx| bx[1]).min().unwrap_or(0),
                b.boxes.iter().map(|bx| bx[2]).max().unwrap_or(0),
                b.boxes.iter().map(|bx| bx[3]).max().unwrap_or(0),
            );
            let p = pad_ratio * (x2 - x1).max(y2 - y1) as f64;
            let p = py_round(p).max(3) as i32;
            let rx1 = (x1 - p).max(0).min(wi) as usize;
            let ry1 = (y1 - p).max(0).min(hi) as usize;
            let rx2 = (x2 + p).max(0).min(wi) as usize;
            let ry2 = (y2 + p).max(0).min(hi) as usize;
            let mut count = 0usize;
            for y in ry1..ry2 {
                for x in rx1..rx2 {
                    if gm.get(x, y) {
                        count += 1;
                    }
                }
            }
            if count >= 8 {
                for y in ry1..ry2 {
                    for x in rx1..rx2 {
                        if gm.get(x, y) {
                            mask[y * w + x] = 255;
                        }
                    }
                }
                continue;
            }
        }
        for bx in &b.boxes {
            let p = pad_ratio * bx[2].saturating_sub(bx[0]).max(bx[3].saturating_sub(bx[1])) as f64;
            let p = py_round(p).max(3) as i32;
            let x1 = (bx[0] - p).clamp(0, wi) as usize;
            let y1 = (bx[1] - p).clamp(0, hi) as usize;
            let x2 = (bx[2] + p).clamp(0, wi) as usize;
            let y2 = (bx[3] + p).clamp(0, hi) as usize;
            for y in y1..y2 {
                let row = &mut mask[y * w + x1..y * w + x2];
                row.fill(255);
            }
        }
    }
    for _ in 0..dilate_iters {
        dilate_cross(&mut mask, w, h);
    }
    mask
}

/// One iteration of `cv2.dilate(mask, ellipse_3x3)` — a plus-shaped structuring element.
pub fn dilate_cross(mask: &mut [u8], w: usize, h: usize) {
    let src = mask.to_vec();
    for y in 0..h {
        for x in 0..w {
            if src[y * w + x] == 0 {
                continue;
            }
            let set = |m: &mut [u8], yy: usize, xx: usize| m[yy * w + xx] = 255;
            if y > 0 {
                set(mask, y - 1, x);
            }
            if y + 1 < h {
                set(mask, y + 1, x);
            }
            if x > 0 {
                set(mask, y, x - 1);
            }
            if x + 1 < w {
                set(mask, y, x + 1);
            }
        }
    }
}

/// Whether two boxes overlap at all.
#[inline]
pub fn overlaps(a: BBox, b: BBox) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::{Block, Kind};

    fn blk(union: BBox, tr: &str) -> Block {
        let mut b = Block::new(vec![union], union, None, Kind::Free);
        b.translation = tr.to_string();
        b
    }

    #[test]
    fn py_round_bankers() {
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
        assert_eq!(py_round(2.6), 3);
    }

    #[test]
    fn rect_fallback_and_dilate() {
        let b = blk([5, 5, 10, 10], "hi");
        let m = build_mask(20, 20, &[b], 0.06, 1, None);
        // pad = max(3, round(0.06*5)) = 3 -> [2,2,13,13) + 1px cross dilation
        assert_eq!(m[2 * 20 + 2], 255);
        assert_eq!(m[1 * 20 + 2], 255);
        assert_eq!(m[0 * 20 + 0], 0);
    }

    #[test]
    fn glyph_mask_only_erases_glyphs() {
        let b = blk([0, 0, 10, 10], "hi");
        let mut gm = BitMask::new_false(20, 20);
        for x in 4..8 {
            for y in 4..8 {
                gm.data[y * 20 + x] = true;
            }
        }
        let m = build_mask(20, 20, &[b], 0.06, 0, Some(&gm));
        let lit: Vec<(usize, usize)> = (0..20)
            .flat_map(|y| (0..20).map(move |x| (x, y)))
            .filter(|&(x, y)| m[y * 20 + x] != 0)
            .collect();
        // >= 8 glyph pixels -> only those pixels are erased, the box rectangle is not filled
        assert_eq!(lit.len(), 16);
        assert!(lit.contains(&(7, 7)) && lit.contains(&(4, 4)));
        assert!(!lit.contains(&(3, 3)));
    }

    #[test]
    fn untranslated_blocks_are_not_masked() {
        let b = blk([0, 0, 10, 10], "");
        let m = build_mask(20, 20, &[b], 0.06, 2, None);
        assert!(m.iter().all(|&v| v == 0));
    }
}
