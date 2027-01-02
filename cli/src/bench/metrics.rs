//! Pure bench metrics: box matching (IoU), detection counts with merges/splits, CER,
//! percentiles, and the pixel measures (changed mask, mean abs diff, lettered line heights,
//! source-ink residue). No I/O, so every one is unit-tested on synthetic data.

use image::RgbImage;
use serde::{Deserialize, Serialize};

/// [x, y, w, h] in page pixels.
pub type Rect = [i32; 4];

fn area(r: Rect) -> f64 {
    r[2].max(0) as f64 * r[3].max(0) as f64
}

fn inter(a: Rect, b: Rect) -> f64 {
    let iw = ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0) as f64;
    let ih = ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0) as f64;
    iw * ih
}

/// Intersection over union.
pub fn iou(a: Rect, b: Rect) -> f64 {
    let i = inter(a, b);
    let u = area(a) + area(b) - i;
    if u <= 0.0 { 0.0 } else { i / u }
}

/// Share of \`a\` that lies inside \`b\`.
pub fn ioa(a: Rect, b: Rect) -> f64 {
    let s = area(a);
    if s <= 0.0 { 0.0 } else { inter(a, b) / s }
}

/// One-to-one greedy matching by IoU (highest first, ties by index) at IoU >= \`thr\`:
/// (pred index, truth index) pairs sorted by pred index.
pub fn match_greedy(pred: &[Rect], truth: &[Rect], thr: f64) -> Vec<(usize, usize)> {
    let mut cand = Vec::new();
    for (i, p) in pred.iter().enumerate() {
        for (j, t) in truth.iter().enumerate() {
            let v = iou(*p, *t);
            if v >= thr {
                cand.push((v, i, j));
            }
        }
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let (mut up, mut ut) = (vec![false; pred.len()], vec![false; truth.len()]);
    let mut out = Vec::new();
    for (_, i, j) in cand {
        if !up[i] && !ut[j] {
            up[i] = true;
            ut[j] = true;
            out.push((i, j));
        }
    }
    out.sort_unstable();
    out
}

/// Detection counts at IoU >= 0.5. A merge is one prediction holding >= 2 truth boxes (each at
/// least half inside it); a split is one truth box holding >= 2 predictions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Det {
    pub tp: usize,
    pub fp: usize,
    #[serde(rename = "fn")]
    pub fn_: usize,
    pub merges: usize,
    pub splits: usize,
}

impl Det {
    pub fn add(&mut self, o: &Det) {
        self.tp += o.tp;
        self.fp += o.fp;
        self.fn_ += o.fn_;
        self.merges += o.merges;
        self.splits += o.splits;
    }
    pub fn precision(&self) -> Option<f64> {
        let d = self.tp + self.fp;
        (d > 0).then_some(self.tp as f64 / d as f64)
    }
    pub fn recall(&self) -> Option<f64> {
        let d = self.tp + self.fn_;
        (d > 0).then_some(self.tp as f64 / d as f64)
    }
    pub fn f1(&self) -> Option<f64> {
        let d = 2 * self.tp + self.fp + self.fn_;
        (d > 0).then_some(2.0 * self.tp as f64 / d as f64)
    }
}

pub fn detection(pred: &[Rect], truth: &[Rect]) -> Det {
    let tp = match_greedy(pred, truth, 0.5).len();
    let merges = pred
        .iter()
        .filter(|p| truth.iter().filter(|t| ioa(**t, **p) >= 0.5).count() >= 2)
        .count();
    let splits = truth
        .iter()
        .filter(|t| pred.iter().filter(|p| ioa(**p, **t) >= 0.5).count() >= 2)
        .count();
    Det {
        tp,
        fp: pred.len() - tp,
        fn_: truth.len() - tp,
        merges,
        splits,
    }
}

fn chars_no_ws(s: &str) -> Vec<char> {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

pub fn levenshtein(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Character error rate of \`hyp\` against \`reference\` (whitespace ignored); None for an empty
/// reference.
pub fn cer(hyp: &str, reference: &str) -> Option<f64> {
    let r = chars_no_ws(reference);
    if r.is_empty() {
        return None;
    }
    Some(levenshtein(&chars_no_ws(hyp), &r) as f64 / r.len() as f64)
}

/// Linear-interpolated percentile (p in 0..=100); None when empty.
pub fn percentile(v: &[f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let pos = (p / 100.0).clamp(0.0, 1.0) * (s.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    Some(s[lo] + (s[hi] - s[lo]) * (pos - lo as f64))
}

pub fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

fn luma(p: &[u8; 3]) -> u32 {
    (299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32) / 1000
}

/// Pixels whose summed channel difference exceeds \`thr\` (row-major w*h). Both images must have
/// the same size.
pub fn changed_mask(a: &RgbImage, b: &RgbImage, thr: u32) -> Vec<bool> {
    a.pixels()
        .zip(b.pixels())
        .map(|(p, q)| (0..3).map(|k| p.0[k].abs_diff(q.0[k]) as u32).sum::<u32>() > thr)
        .collect()
}

/// Mean absolute difference per channel (0..255).
pub fn mean_abs_diff(a: &RgbImage, b: &RgbImage) -> f64 {
    let n = a.as_raw().len().max(1) as f64;
    let s: u64 = a
        .as_raw()
        .iter()
        .zip(b.as_raw())
        .map(|(x, y)| x.abs_diff(*y) as u64)
        .sum();
    s as f64 / n
}

/// Clip [x, y, w, h] to a w x h image as (x0, y0, x1, y1).
pub fn clip(r: Rect, w: u32, h: u32) -> (usize, usize, usize, usize) {
    let x0 = r[0].clamp(0, w as i32) as usize;
    let y0 = r[1].clamp(0, h as i32) as usize;
    let x1 = (r[0] + r[2]).clamp(0, w as i32) as usize;
    let y1 = (r[1] + r[3]).clamp(0, h as i32) as usize;
    (x0, y0, x1, y1)
}

/// Grow a rect by \`f\` of its size on every side (at least \`min\` px).
pub fn grow(r: Rect, f: f64, min: i32) -> Rect {
    let dx = ((r[2] as f64 * f) as i32).max(min);
    let dy = ((r[3] as f64 * f) as i32).max(min);
    [r[0] - dx, r[1] - dy, r[2] + 2 * dx, r[3] + 2 * dy]
}

/// Heights of the text lines lettered in \`region\`: runs of rows holding >= 2 ink pixels, runs
/// shorter than 3 px dropped (noise). \`ink\` is the page's w*h lettering mask (final vs plate).
/// With upper-case lettering a run is close to the cap height (plus the outline stroke).
pub fn line_heights(ink: &[bool], w: u32, h: u32, region: Rect) -> Vec<u32> {
    let (x0, y0, x1, y1) = clip(region, w, h);
    let mut out = Vec::new();
    let mut run = 0u32;
    for y in y0..y1 {
        let row = &ink[y * w as usize + x0..y * w as usize + x1];
        if row.iter().filter(|b| **b).count() >= 2 {
            run += 1;
        } else {
            if run >= 3 {
                out.push(run);
            }
            run = 0;
        }
    }
    if run >= 3 {
        out.push(run);
    }
    out
}

/// Source-ink residue in \`r\`: (dark pixels of the original, of those still dark on the plate).
/// Dark = luma < 90. The rect also holds some line art, so this is a proxy, comparable between
/// runs of the same page.
pub fn residue(orig: &RgbImage, plate: &RgbImage, r: Rect) -> (usize, usize) {
    let (x0, y0, x1, y1) = clip(r, orig.width(), orig.height());
    let (mut dark, mut left) = (0, 0);
    for y in y0..y1 {
        for x in x0..x1 {
            if luma(&orig.get_pixel(x as u32, y as u32).0) < 90 {
                dark += 1;
                if luma(&plate.get_pixel(x as u32, y as u32).0) < 90 {
                    left += 1;
                }
            }
        }
    }
    (dark, left)
}

/// Wilson 95% interval of k successes in n.
pub fn wilson(k: usize, n: usize) -> Option<(f64, f64)> {
    if n == 0 {
        return None;
    }
    let (z, nf) = (1.96f64, n as f64);
    let p = k as f64 / nf;
    let d = 1.0 + z * z / nf;
    let c = (p + z * z / (2.0 * nf)) / d;
    let m = z * ((p * (1.0 - p) + z * z / (4.0 * nf)) / nf).sqrt() / d;
    Some(((c - m).max(0.0), (c + m).min(1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn iou_and_ioa() {
        assert_eq!(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0);
        assert_eq!(iou([0, 0, 10, 10], [20, 0, 10, 10]), 0.0);
        assert!((iou([0, 0, 10, 10], [5, 0, 10, 10]) - 50.0 / 150.0).abs() < 1e-9);
        assert_eq!(ioa([2, 2, 2, 2], [0, 0, 10, 10]), 1.0);
    }

    #[test]
    fn greedy_match_is_one_to_one() {
        let pred = [[0, 0, 10, 10], [1, 0, 10, 10]];
        let truth = [[0, 0, 10, 10]];
        assert_eq!(match_greedy(&pred, &truth, 0.5), vec![(0, 0)]);
    }

    #[test]
    fn detection_counts_merges_and_splits() {
        // two truth bubbles merged into one prediction, one truth split in two
        let truth = [[0, 0, 10, 10], [12, 0, 10, 10], [100, 0, 30, 10]];
        let pred = [[0, 0, 22, 10], [100, 0, 12, 10], [115, 0, 12, 10]];
        let d = detection(&pred, &truth);
        assert_eq!((d.tp, d.fp, d.fn_), (0, 3, 3));
        assert_eq!((d.merges, d.splits), (1, 1));
        let ok = detection(&truth, &truth);
        assert_eq!(ok.f1(), Some(1.0));
        assert_eq!(Det::default().f1(), None);
    }

    #[test]
    fn cer_ignores_whitespace() {
        assert_eq!(cer("あい う", "あいう"), Some(0.0));
        assert_eq!(cer("あいx", "あいう"), Some(1.0 / 3.0));
        assert_eq!(cer("x", " "), None);
    }

    #[test]
    fn percentiles_interpolate() {
        let v = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(percentile(&v, 50.0), Some(2.5));
        assert_eq!(percentile(&v, 100.0), Some(4.0));
        assert_eq!(percentile(&[], 50.0), None);
    }

    #[test]
    fn line_heights_find_rows() {
        let (w, h) = (20u32, 30u32);
        let mut ink = vec![false; (w * h) as usize];
        for y in (2..12).chain(16..20).chain(25..26) {
            for x in 3..8 {
                ink[(y * w + x) as usize] = true;
            }
        }
        assert_eq!(line_heights(&ink, w, h, [0, 0, 20, 30]), vec![10, 4]);
        // clipped region
        assert_eq!(line_heights(&ink, w, h, [0, 5, 20, 10]), vec![7]);
    }

    #[test]
    fn pixel_measures() {
        let a = RgbImage::from_pixel(4, 4, Rgb([0, 0, 0]));
        let mut b = a.clone();
        b.put_pixel(1, 1, Rgb([255, 255, 255]));
        assert_eq!(changed_mask(&a, &b, 30).iter().filter(|x| **x).count(), 1);
        assert!((mean_abs_diff(&a, &b) - 255.0 / 16.0).abs() < 1e-9);
        assert_eq!(residue(&a, &b, [0, 0, 4, 4]), (16, 15));
    }

    #[test]
    fn wilson_bounds() {
        let (lo, hi) = wilson(50, 100).unwrap();
        assert!(lo > 0.40 && lo < 0.41 && hi > 0.59 && hi < 0.60);
        assert_eq!(wilson(0, 0), None);
    }
}
