//! Shape-aware lettering. A bubble's real interior is flood-filled on the clean plate (bounded
//! by its detector box), eroded by a margin, and stored as one horizontal span per row. The
//! fitter gives every text line the width of the rows it actually covers, so text follows
//! ovals, bursts, clouds, tails and panel-clipped bubbles instead of a rectangle.
//!
//! Fitting order: plain word wrap -> hyphenation -> the shape widened around each row's centre
//! (for bubbles drawn for vertical Japanese that are narrower than an English word).

use std::collections::VecDeque;

use serde_json::{Value, json};

use crate::image::RgbImage;
use crate::typeset::{
    BlockStyle, Font, TextColors, blit_centered, ink_for_region, render_lines_layer, soft_breaks,
};

/// Usable interior: row `y0 + i` may hold text in `[l, r)`; `None` = unusable row.
#[derive(Debug, Clone)]
pub struct Shape {
    /// y coordinate of `rows[0]`.
    pub y0: i32,
    /// Per-row usable span `[l, r)`; `None` = unusable row.
    pub rows: Vec<Option<(i32, i32)>>,
}

/// Luma distance from the bubble background that still counts as "inside".
const TOL: i32 = 48;
/// Edge margin as a fraction of the bubble's short side.
const MARGIN: f32 = 0.05;

impl Shape {
    /// Oval inscribed in `bubble`, inset by the same margin as a traced shape.
    pub fn ellipse([x1, y1, x2, y2]: [i32; 4]) -> Self {
        let (w, h) = ((x2 - x1) as f32, (y2 - y1) as f32);
        let m = (w.min(h) * MARGIN).round().max(2.0);
        let (cx, cy) = ((x1 + x2) as f32 / 2.0, (y1 + y2) as f32 / 2.0);
        let (rx, ry) = ((w / 2.0 - m).max(1.0), (h / 2.0 - m).max(1.0));
        let rows = (y1..y2)
            .map(|y| {
                // the narrower edge of the row decides its usable width
                let dy = ((y as f32 + 0.5 - cy).abs() + 0.5) / ry;
                (dy < 1.0).then(|| {
                    let half = rx * (1.0 - dy * dy).sqrt();
                    ((cx - half).ceil() as i32, (cx + half).floor() as i32)
                })
            })
            .collect();
        Self { y0: y1, rows }
    }

    /// Full rectangle interior spanning `[x1, x2)` on every row in `[y1, y2)`.
    pub fn rect([x1, y1, x2, y2]: [i32; 4]) -> Self {
        Self {
            y0: y1,
            rows: (y1..y2).map(|_| Some((x1, x2))).collect(),
        }
    }

    /// Interior of the bubble around `seed` (a point inside it, e.g. the text centre).
    pub fn from_bubble(img: &RgbImage, bubble: [i32; 4], seed: (i32, i32)) -> Option<Self> {
        let (iw, ih) = (img.w as i32, img.h as i32);
        let (x1, y1) = (bubble[0].clamp(0, iw), bubble[1].clamp(0, ih));
        let (x2, y2) = (bubble[2].clamp(0, iw), bubble[3].clamp(0, ih));
        let (w, h) = (x2 - x1, y2 - y1);
        if w < 12 || h < 12 {
            return None;
        }
        let luma = |x: i32, y: i32| {
            let p = img.pixel(x as usize, y as usize);
            RgbImage::luma(p[0], p[1], p[2]) as i32
        };
        let (sx, sy) = (seed.0.clamp(x1, x2 - 1), seed.1.clamp(y1, y2 - 1));
        let win: Vec<(i32, i32)> = (-3..=3)
            .flat_map(|dy| (-3..=3).map(move |dx| (sx + dx, sy + dy)))
            .filter(|&(x, y)| x >= x1 && x < x2 && y >= y1 && y < y2)
            .collect();
        let mut ls: Vec<i32> = win.iter().map(|&(x, y)| luma(x, y)).collect();
        ls.sort_unstable();
        let bg = ls[ls.len() / 2];
        let ok = |x: i32, y: i32| (luma(x, y) - bg).abs() <= TOL;
        let start = win.into_iter().find(|&(x, y)| ok(x, y))?;

        // 4-connected flood fill inside the detector box
        let idx = |x: i32, y: i32| ((y - y1) * w + (x - x1)) as usize;
        let mut inside = vec![false; (w * h) as usize];
        let mut stack = vec![start];
        inside[idx(start.0, start.1)] = true;
        let mut area = 0usize;
        while let Some((x, y)) = stack.pop() {
            area += 1;
            for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
                if nx >= x1 && nx < x2 && ny >= y1 && ny < y2 && !inside[idx(nx, ny)] && ok(nx, ny)
                {
                    inside[idx(nx, ny)] = true;
                    stack.push((nx, ny));
                }
            }
        }
        if (area as f64) < 0.25 * (w * h) as f64 {
            return None; // seed landed on art / a tiny pocket
        }

        // longest inside run per row
        let spans: Vec<Option<(i32, i32)>> = (y1..y2)
            .map(|y| {
                let (mut best, mut cur) = (None::<(i32, i32)>, None::<i32>);
                for x in x1..=x2 {
                    let on = x < x2 && inside[idx(x, y)];
                    match (on, cur) {
                        (true, None) => cur = Some(x),
                        (false, Some(s)) => {
                            if best.is_none_or(|(a, b)| x - s > b - a) {
                                best = Some((s, x));
                            }
                            cur = None;
                        }
                        _ => {}
                    }
                }
                best
            })
            .collect();

        // square erosion by r: a row is usable where the 2r+1 rows around it overlap
        let r = ((w.min(h) as f32 * MARGIN).round() as i32).max(2);
        let rows = (0..h)
            .map(|i| {
                if i < r || i >= h - r {
                    return None;
                }
                let (mut l, mut rr) = (i32::MIN, i32::MAX);
                for j in (i - r)..=(i + r) {
                    let (a, b) = spans[j as usize]?;
                    l = l.max(a);
                    rr = rr.min(b);
                }
                (rr - l > 2 * r).then_some((l + r, rr - r))
            })
            .collect();
        Some(Self { y0: y1, rows })
    }

    /// Every row widened by `f` around its own centre.
    pub fn widened(&self, f: f32) -> Self {
        let rows = self
            .rows
            .iter()
            .map(|s| {
                s.map(|(l, r)| {
                    let (c, h) = ((l + r) as f32 / 2.0, (r - l) as f32 * f / 2.0);
                    ((c - h).floor() as i32, (c + h).ceil() as i32)
                })
            })
            .collect();
        Self { y0: self.y0, rows }
    }

    /// Bounding box covering every usable row.
    pub fn bbox(&self) -> [i32; 4] {
        let mut b = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
        for (i, s) in self.rows.iter().enumerate() {
            if let Some((l, r)) = *s {
                let y = self.y0 + i as i32;
                b = [b[0].min(l), b[1].min(y), b[2].max(r), b[3].max(y + 1)];
            }
        }
        b
    }

    /// Rows usable in both shapes, each the overlap of the two spans; `None` when nothing is left.
    pub fn intersect(&self, o: &Self) -> Option<Self> {
        let y0 = self.y0.max(o.y0);
        let y1 = (self.y0 + self.rows.len() as i32).min(o.y0 + o.rows.len() as i32);
        let rows: Vec<_> = (y0..y1)
            .map(|y| {
                let a = self.rows[(y - self.y0) as usize]?;
                let b = o.rows[(y - o.y0) as usize]?;
                let (l, r) = (a.0.max(b.0), a.1.min(b.1));
                (r > l).then_some((l, r))
            })
            .collect();
        rows.iter()
            .any(Option::is_some)
            .then_some(Self { y0, rows })
    }

    /// Per row, the span covering both shapes' spans (adjacent rooms of one balloon).
    pub fn union(&self, o: &Self) -> Self {
        let y0 = self.y0.min(o.y0);
        let y1 = (self.y0 + self.rows.len() as i32).max(o.y0 + o.rows.len() as i32);
        let at = |s: &Self, y: i32| {
            usize::try_from(y - s.y0)
                .ok()
                .and_then(|i| s.rows.get(i).copied().flatten())
        };
        let rows = (y0..y1)
            .map(|y| match (at(self, y), at(o, y)) {
                (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
                (a, b) => a.or(b),
            })
            .collect();
        Self { y0, rows }
    }

    /// Eroded by a square of radius `r` (the traced interior's edge-margin rule).
    pub fn inset(&self, r: i32) -> Self {
        let h = self.rows.len() as i32;
        let rows = (0..h)
            .map(|i| {
                if i < r || i >= h - r {
                    return None;
                }
                let (mut l, mut rr) = (i32::MIN, i32::MAX);
                for j in (i - r)..=(i + r) {
                    let (a, b) = self.rows[j as usize]?;
                    l = l.max(a);
                    rr = rr.min(b);
                }
                (rr - l > 2 * r).then_some((l + r, rr - r))
            })
            .collect();
        Self { y0: self.y0, rows }
    }

    /// Horizontal span shared by every row in `[top, top + lh)`.
    fn band(&self, top: f32, lh: f32) -> Option<(i32, i32)> {
        let a = top.floor() as i32 - self.y0;
        let b = (top + lh).ceil() as i32 - self.y0;
        if a < 0 || b as usize > self.rows.len() || b <= a {
            return None;
        }
        let (mut l, mut r) = (i32::MIN, i32::MAX);
        for s in &self.rows[a as usize..b as usize] {
            let (x, y) = (*s)?;
            l = l.max(x);
            r = r.min(y);
        }
        (r > l).then_some((l, r))
    }
}

/// One placed line: text and the centre it is drawn at.
pub type Placed = (String, i32, i32);

fn fits(font: &Font, size: f32, s: &str, (l, r): (i32, i32)) -> bool {
    // leave room for the outline stroke on both sides
    font.width(size, s) + size * 0.15 <= (r - l) as f32
}

/// Split an over-long word as `HEAD-` + tail so the head fits `band`. Letterer rules: only
/// words of 6+ letters, 3+ letters on each side, never next to an apostrophe.
fn split_word(w: &str, font: &Font, size: f32, band: (i32, i32)) -> Option<(String, String)> {
    let ch: Vec<char> = w.chars().collect();
    let letters = |c: &[char]| c.iter().filter(|c| c.is_alphabetic()).count();
    if letters(&ch) < 6 {
        return None;
    }
    let near_apos = |k: usize| ch[k.saturating_sub(2)..(k + 2).min(ch.len())].contains(&'\'');
    let vowel = |c: char| matches!(c.to_ascii_uppercase(), 'A' | 'E' | 'I' | 'O' | 'U');
    // syllable-like cut first: consonant|consonant (DECEM-BER), then vowel|consonant
    // (CARE-LESS), then any; the longest head that fits within the best class (E9)
    let rank = |k: usize| -> Option<u8> {
        Some(match (vowel(ch[k - 1]), vowel(ch[k])) {
            (false, false) => 0,
            // the next syllable must start with a single consonant: CARE-LESS, not TWE-LVE
            (true, false) if ch.get(k + 1).is_some_and(|&c| vowel(c)) => 1,
            // any other cut reads as a typo (TWE-LVE): leave the word whole
            _ => return None,
        })
    };
    let mut best: Option<(u8, usize)> = None;
    for k in (3..ch.len().saturating_sub(2)).rev() {
        if !(ch[k - 1].is_alphabetic() && ch[k].is_alphabetic())
            || letters(&ch[..k]) < 3
            || letters(&ch[k..]) < 3
            || near_apos(k)
            // never inside a vowel group (THO-UGHT) or a digraph (NOT-HING)
            || (vowel(ch[k - 1]) && vowel(ch[k]))
            || matches!(
                (ch[k - 1].to_ascii_uppercase(), ch[k].to_ascii_uppercase()),
                ('T' | 'C' | 'S' | 'P' | 'W', 'H') | ('C', 'K') | ('N', 'G')
            )
        {
            continue;
        }
        let head = format!("{}-", ch[..k].iter().collect::<String>());
        let Some(r) = rank(k) else { continue };
        if fits(font, size, &head, band) && best.is_none_or(|(b, _)| r < b) {
            best = Some((r, k));
        }
    }
    best.map(|(_, k)| {
        (
            format!("{}-", ch[..k].iter().collect::<String>()),
            ch[k..].iter().collect(),
        )
    })
}

/// Greedy-wrap `words` into the given per-line spans; every span must get at least one word.
/// With `hyph`, a word that cannot fit an empty line is hyphenated.
fn fill(
    words: &[&str],
    font: &Font,
    size: f32,
    bands: &[(i32, i32)],
    hyph: bool,
) -> Option<Vec<String>> {
    let mut queue: VecDeque<String> = words.iter().map(|w| w.to_string()).collect();
    let mut out = Vec::with_capacity(bands.len());
    for &band in bands {
        let mut cur = String::new();
        while let Some(w) = queue.front() {
            let trial = if cur.is_empty() {
                w.clone()
            } else {
                format!("{cur} {w}")
            };
            if fits(font, size, &trial, band) {
                cur = trial;
                queue.pop_front();
                continue;
            }
            if hyph
                && cur.is_empty()
                && let Some((head, tail)) = split_word(w, font, size, band)
            {
                cur = head;
                queue.pop_front();
                queue.push_front(tail);
            }
            break;
        }
        if cur.is_empty() {
            return None;
        }
        out.push(cur);
    }
    queue.is_empty().then_some(out)
}

/// Lay out `words` at `size`: fewest lines that fit, vertically centred on the shape.
fn layout(
    shape: &Shape,
    words: &[&str],
    font: &Font,
    size: f32,
    lh: f32,
    hyph: bool,
) -> Option<Vec<Placed>> {
    let first = shape.rows.iter().position(Option::is_some)?;
    let last = shape.rows.iter().rposition(Option::is_some)?;
    let cy = shape.y0 as f32 + (first + last + 1) as f32 / 2.0;
    let max_n = (((last - first + 1) as f32) / lh).floor() as usize;
    let cap = if hyph { max_n } else { max_n.min(words.len()) };
    for n in 1..=cap {
        // centre first; further shifts only when no near-centre position fits, so lines can
        // sit in one lobe of a multi-lobed balloon instead of shrinking onto its neck (E3)
        let slack = ((last - first + 1) as f32 / lh - n as f32) / 2.0;
        let mut shifts = vec![0.0, -0.5, 0.5, -1.0, 1.0];
        let mut s = 1.5;
        while s <= slack {
            shifts.extend([-s, s]);
            s += 0.5;
        }
        for shift in shifts {
            let top = cy - n as f32 * lh / 2.0 + shift * lh;
            let Some(bands) = (0..n)
                .map(|i| shape.band(top + i as f32 * lh, lh))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            if let Some(lines) = fill(words, font, size, &bands, hyph) {
                return Some(
                    lines
                        .into_iter()
                        .zip(bands)
                        .enumerate()
                        .map(|(i, (s, (l, r)))| {
                            (s, (l + r) / 2, (top + (i as f32 + 0.5) * lh).round() as i32)
                        })
                        .collect(),
                );
            }
        }
    }
    None
}

fn search(
    words: &[&str],
    font: &Font,
    shape: &Shape,
    style: &BlockStyle,
    hyph: bool,
) -> Option<(u32, Vec<Placed>, f32)> {
    let (mut lo, mut hi) = (style.min_size as i32, style.max_size as i32);
    let mut best = None;
    while lo <= hi {
        let size = (lo + hi) / 2;
        let lh = size as f32 * style.line_spacing;
        match layout(shape, words, font, size as f32, lh, hyph) {
            Some(p) => {
                best = Some((size as u32, p, lh));
                lo = size + 1;
            }
            None => hi = size - 1,
        }
    }
    best
}

/// A hyphenated layout replaces a plain one only when its font is this much larger.
/// Micro-text cases gain 1.7-2.8x; a well-fitting block gains ~1.3x and must stay whole (E9).
const HYPHEN_GAIN: f32 = 1.5;

/// Largest size that lays out inside the shape: plain wrap, then hyphenation, then the shape
/// widened around each row's centre (text keeps the bubble's curve, spilling only slightly).
/// Hyphenation also wins over a plain fit whose size it beats by [`HYPHEN_GAIN`]: one long
/// word used to shrink the whole block to micro text while a broken word fit far larger (E9).
pub fn fit_shape(
    text: &str,
    font: &Font,
    shape: &Shape,
    style: &BlockStyle,
) -> Option<(u32, Vec<Placed>, f32)> {
    let text = soft_breaks(text);
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }
    // a few pixels of spill reads better than a broken word, so widen slightly first
    let plain = search(&words, font, shape, style, false)
        .or_else(|| search(&words, font, &shape.widened(1.15), style, false));
    let hyph = search(&words, font, shape, style, true);
    match (plain, hyph) {
        (Some(p), Some(h)) if h.0 as f32 >= p.0 as f32 * HYPHEN_GAIN => Some(h),
        (Some(p), _) => Some(p),
        (None, h) => h,
    }
    .or_else(|| {
        [1.15, 1.3, 1.5]
            .into_iter()
            .find_map(|f| search(&words, font, &shape.widened(f), style, true))
    })
}

/// Letter `text` inside `shape`. `None` when it cannot fit even widened at `style.min_size`.
pub fn typeset_shape(
    img: &mut RgbImage,
    shape: &Shape,
    kind: &str,
    text: &str,
    font: &Font,
    style: &BlockStyle,
) -> Option<Value> {
    let t = if style.uppercase {
        text.to_uppercase()
    } else {
        text.to_string()
    };
    let (size, placed, lh) = fit_shape(&t, font, shape, style)?;
    let (fill, stroke, wants_stroke) = ink_for_region(img, shape.bbox());
    let sw = if wants_stroke {
        ((size as f32 * 0.07).round() as u32).max(1)
    } else {
        0
    };
    let colors = TextColors {
        fill,
        stroke: stroke.map(|c| (c, sw)),
    };
    for (s, cx, cy) in &placed {
        let layer = render_lines_layer(std::slice::from_ref(s), font, size as f32, lh, &colors);
        blit_centered(img, &layer, *cx, *cy);
    }
    let lines: Vec<&str> = placed.iter().map(|(s, _, _)| s.as_str()).collect();
    Some(json!({ "font_size": size, "lines": lines, "shape": kind }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// white ellipse on black: rows near the poles must be narrower than the equator
    #[test]
    fn ellipse_spans_follow_the_outline() {
        let (w, h) = (120usize, 80usize);
        let mut data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = ((x as f32 - 60.0) / 58.0, (y as f32 - 40.0) / 38.0);
                if dx * dx + dy * dy <= 1.0 {
                    data[(y * w + x) * 3..][..3].copy_from_slice(&[255, 255, 255]);
                }
            }
        }
        let img = RgbImage::new(w, h, data);
        let s = Shape::from_bubble(&img, [0, 0, w as i32, h as i32], (60, 40)).unwrap();
        let width = |y: usize| s.rows[y].map_or(0, |(l, r)| r - l);
        assert!(width(40) > 80);
        assert!(width(15) < width(40));
        assert!(s.rows[0].is_none() && s.rows[h - 1].is_none());
        let [l, _, r, _] = s.bbox();
        assert!(l > 0 && r < w as i32);
    }

    #[test]
    fn fallback_oval_is_narrow_at_the_poles() {
        let s = Shape::ellipse([0, 0, 100, 60]);
        let width = |y: usize| s.rows[y].map_or(0, |(l, r)| r - l);
        assert!(width(30) > 80 && width(6) < width(30));
        assert!(s.rows[0].is_none() && s.rows[59].is_none());
    }

    #[test]
    fn long_words_hyphenate_in_narrow_bands() {
        // The CLI fonts live in the CLI crate; tests read the shared sample font from there.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let font = Font::load(&root.join("../../cli/assets/fonts/anime_ace.ttf")).unwrap();
        let w = font.width(8.0, "DEFINITELY");
        let band = (0, (w * 0.7) as i32);
        let (head, tail) = split_word("DEFINITELY", &font, 8.0, band).unwrap();
        assert!(head.ends_with('-') && tail.chars().filter(|c| c.is_alphabetic()).count() >= 3);
        assert!(fill(&["DEFINITELY"], &font, 8.0, &[band, band], false).is_none());
        assert!(fill(&["DEFINITELY"], &font, 8.0, &[band, band], true).is_some());
        // short words and apostrophe words never break
        assert!(split_word("CAN'T", &font, 8.0, (0, 5)).is_none());
        assert!(split_word("THEN.", &font, 8.0, (0, 5)).is_none());
    }

    #[test]
    fn hyphenation_cuts_only_at_syllable_like_points() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let font = Font::load(&root.join("../../cli/assets/fonts/anime_ace.ttf")).unwrap();
        let wide = (0, 10_000);
        assert_eq!(split_word("CARELESS", &font, 8.0, wide).unwrap().0, "CARE-");
        assert_eq!(
            split_word("DECEMBER", &font, 8.0, wide).unwrap().0,
            "DECEM-"
        );
        // no cut before a consonant cluster or inside a vowel group
        assert!(split_word("TWELVE", &font, 8.0, wide).is_none());
        assert!(split_word("NOTHING", &font, 8.0, wide).is_none_or(|(h, _)| h != "NOT-"));
        let t = split_word("THOUGHT", &font, 8.0, wide);
        assert!(t.is_none_or(|(h, _)| h != "THO-"));
    }

    #[test]
    fn ellipsis_inside_a_word_becomes_a_break() {
        assert_eq!(soft_breaks("MODELS...LIMITED...?"), "MODELS... LIMITED...?");
        assert_eq!(soft_breaks("WAIT…WHAT"), "WAIT… WHAT");
        assert_eq!(soft_breaks("...YEAH."), "...YEAH.");
        assert_eq!(soft_breaks("3.14"), "3.14");
    }

    #[test]
    fn hyphenation_beats_micro_text() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let font = Font::load(&root.join("../../cli/assets/fonts/anime_ace.ttf")).unwrap();
        let style = BlockStyle {
            max_size: 77,
            ..Default::default()
        };
        let (size, _, _) = fit_shape(
            "POPULAR MODELS...LIMITED...?",
            &font,
            &Shape::ellipse([0, 0, 70, 200]),
            &style,
        )
        .unwrap();
        // before E9 the ellipsis-joined run forced 5 px (min_size)
        assert!(size >= 8, "got {size}");
    }

    #[test]
    fn room_ops_union_intersect_inset() {
        let a = Shape {
            y0: 0,
            rows: vec![Some((0, 10)); 4],
        };
        let b = Shape {
            y0: 2,
            rows: vec![Some((5, 20)); 4],
        };
        let u = a.union(&b);
        assert_eq!((u.y0, u.rows.len()), (0, 6));
        assert_eq!(u.rows[0], Some((0, 10)));
        assert_eq!(u.rows[2], Some((0, 20)));
        assert_eq!(u.rows[5], Some((5, 20)));
        let i = a.intersect(&b).unwrap();
        assert_eq!((i.y0, i.rows.clone()), (2, vec![Some((5, 10)); 2]));
        assert!(
            a.intersect(&Shape {
                y0: 9,
                rows: vec![Some((0, 9))]
            })
            .is_none()
        );
        let s = Shape {
            y0: 0,
            rows: vec![Some((0, 20)); 9],
        }
        .inset(2);
        assert_eq!(s.rows[1], None);
        assert_eq!(s.rows[4], Some((2, 18)));
    }

    #[test]
    fn widened_keeps_row_centres() {
        let s = Shape::rect([10, 0, 30, 4]).widened(1.5);
        assert_eq!(s.rows[0], Some((5, 35)));
    }
}
