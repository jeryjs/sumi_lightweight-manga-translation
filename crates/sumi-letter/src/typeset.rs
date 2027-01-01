//! Our lettering engine: word wrap (never split a word), binary-search font fit, ink colour
//! picked from the cleaned background, glyph rasterisation via `ab_glyph` with optional
//! outline stroke.
//!
//! Font sizes follow Pillow's convention (font size = em size in px) by converting EM px ->
//! `ab_glyph::PxScale`.

use std::path::Path;

use ab_glyph::{Font as AbFont, FontArc, PxScale, ScaleFont, point};
use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};

use crate::image::RgbImage;

/// A loaded font plus its EM-to-`PxScale` ratio (Pillow-compatible sizing).
pub struct Font {
    arc: FontArc,
    em_ratio: f32,
}

impl Font {
    /// Load a font file (`.ttf` / `.otf`).
    pub fn load(path: &Path) -> Result<Self> {
        let data =
            std::fs::read(path).with_context(|| format!("reading font {}", path.display()))?;
        let arc = FontArc::try_from_vec(data)
            .map_err(|e| anyhow!("invalid font {}: {e:?}", path.display()))?;
        let upem = arc.units_per_em().unwrap_or(1000.0);
        let em_ratio = arc.height_unscaled() / upem;
        Ok(Self { arc, em_ratio })
    }

    fn px_scale(&self, size: f32) -> PxScale {
        PxScale::from(size * self.em_ratio)
    }

    /// Advance width of a single line. Like Pillow/FreeType basic layout (no kerning), each
    /// glyph's advance is hinted to whole pixels (`round(advance)`).
    pub fn width(&self, size: f32, text: &str) -> f32 {
        let sf = self.arc.as_scaled(self.px_scale(size));
        text.chars()
            .map(|ch| sf.h_advance(sf.glyph_id(ch)).round())
            .sum()
    }

    /// Tight ink bounding box (width, height) of a single line, from glyph outline bounds
    /// (the equivalent of Pillow's `font.getbbox`), with hinted advances.
    pub fn ink_size(&self, size: f32, text: &str) -> (f32, f32) {
        let sf = self.arc.as_scaled(self.px_scale(size));
        let sfac = sf.scale_factor();
        let mut pen = 0.0f32;
        let mut minx = f32::INFINITY;
        let mut maxx = f32::NEG_INFINITY;
        let mut miny = f32::INFINITY;
        let mut maxy = f32::NEG_INFINITY;
        for ch in text.chars() {
            let gid = sf.glyph_id(ch);
            if let Some(outline) = self.arc.outline(gid) {
                let b = outline.bounds;
                // whole-pixel bounds, rounded outward (like Pillow's hinted integer bbox)
                let x0 = (pen + b.min.x * sfac.horizontal).floor();
                let x1 = (pen + b.max.x * sfac.horizontal).ceil();
                // unscaled bounds hold the top in `min.y`; screen y grows downward from baseline
                let y0 = (-b.min.y * sfac.vertical).floor();
                let y1 = (-b.max.y * sfac.vertical).ceil();
                minx = minx.min(x0);
                maxx = maxx.max(x1);
                miny = miny.min(y0);
                maxy = maxy.max(y1);
            }
            pen += sf.h_advance(gid).round();
        }
        if !minx.is_finite() {
            return (0.0, 0.0);
        }
        (maxx - minx, maxy - miny)
    }

    /// Scaled ascent (positive up) and descent (negative down) for an em size in px.
    pub fn ascent_descent(&self, size: f32) -> (f32, f32) {
        let sf = self.arc.as_scaled(self.px_scale(size));
        (sf.ascent(), sf.descent())
    }
}

/// A space after an ellipsis or em dash that runs straight into the next word
/// ("MODELS...LIMITED" -> "MODELS... LIMITED"), so the line may break there. Translators
/// often write these without spaces; as one word they forced the whole block down to the
/// size at which the joined run fits one line (E9).
pub fn soft_breaks(text: &str) -> String {
    let ch: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 4);
    for (i, &c) in ch.iter().enumerate() {
        out.push(c);
        let next_word = ch.get(i + 1).is_some_and(|n| n.is_alphanumeric());
        let ends_mark =
            c == '…' || c == '—' || (c == '.' && i >= 2 && ch[i - 1] == '.' && ch[i - 2] == '.');
        // only inside a word run: something before the mark must be a letter or digit
        let after_word = ch[..i]
            .iter()
            .rev()
            .find(|p| !matches!(p, '.' | '…' | '—'))
            .is_some_and(|p| p.is_alphanumeric());
        if ends_mark && next_word && after_word {
            out.push(' ');
        }
    }
    out
}

/// Greedy word wrap; `None` when a single word is wider than `max_width`.
pub fn wrap_words(text: &str, font: &Font, size: f32, max_width: f32) -> Option<Vec<String>> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Some(Vec::new());
    }
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    for w in words {
        let trial = if cur.is_empty() {
            w.to_string()
        } else {
            format!("{cur} {w}")
        };
        if font.width(size, &trial) <= max_width {
            cur = trial;
        } else {
            if cur.is_empty() {
                return None;
            }
            lines.push(std::mem::take(&mut cur));
            cur = w.to_string();
            if font.width(size, w) > max_width {
                return None;
            }
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    Some(lines)
}

/// Largest font size (binary search) whose greedy-wrapped text fits `box_w x box_h`.
/// Returns `(size, lines, line_height)`.
pub fn fit_text(
    text: &str,
    box_w: f32,
    box_h: f32,
    font: &Font,
    min_size: u32,
    max_size: u32,
    line_spacing: f32,
) -> Option<(u32, Vec<String>, f32)> {
    let mut lo = min_size as i32;
    let mut hi = max_size as i32;
    let mut best = None;
    while lo <= hi {
        let size = (lo + hi) / 2;
        match wrap_words(text, font, size as f32, box_w) {
            None => hi = size - 1,
            Some(lines) => {
                let lh = size as f32 * line_spacing;
                if lh * lines.len() as f32 <= box_h {
                    best = Some((size as u32, lines, lh));
                    lo = size + 1;
                } else {
                    hi = size - 1;
                }
            }
        }
    }
    best
}

/// Fill and optional outline colours for a rendered text block.
pub struct TextColors {
    /// Fill colour (RGB).
    pub fill: [u8; 3],
    /// (stroke colour, stroke width in px)
    pub stroke: Option<([u8; 3], u32)>,
}

/// A rendered text block as a straight-alpha RGBA layer.
pub struct TextLayer {
    /// Layer width in pixels.
    pub w: usize,
    /// Layer height in pixels.
    pub h: usize,
    /// Straight-alpha RGBA pixels, row-major (`w * h`).
    pub rgba: Vec<[u8; 4]>,
}

fn hex(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// Ink colour (+ optional stroke) from the (already cleaned) background inside the box:
/// mean luma > 140 with low variance -> plain black ink; dark / busy art -> white ink + black
/// stroke.
pub fn ink_for_region(
    img: &RgbImage,
    box_: [i32; 4],
) -> ([u8; 3], Option<[u8; 3]>, bool /* wants_stroke */) {
    let x1 = box_[0].max(0) as usize;
    let y1 = box_[1].max(0) as usize;
    let x2 = box_[2].max(0) as usize;
    let y2 = box_[3].max(0) as usize;
    let (mean, std) = img.luma_stats(x1, y1, x2, y2);
    if mean > 140.0 {
        if std < 45.0 {
            ([0, 0, 0], None, false)
        } else {
            ([0, 0, 0], Some([255, 255, 255]), true)
        }
    } else {
        ([255, 255, 255], Some([0, 0, 0]), true)
    }
}

/// Render centred lines into a fresh layer. All lines share the same font size and line pitch.
pub fn render_lines_layer(
    lines: &[String],
    font: &Font,
    size: f32,
    lh: f32,
    colors: &TextColors,
) -> TextLayer {
    let sw = colors.stroke.map(|(_, w)| w).unwrap_or(0);
    let pad = sw as f32 + 2.0;
    let wmax = lines
        .iter()
        .map(|ln| font.width(size, ln))
        .fold(0.0f32, f32::max);
    let (asc, desc) = font.ascent_descent(size);
    let body_h = asc - desc;
    let total_h = lh * (lines.len().saturating_sub(1) as f32) + body_h;
    let lw = (wmax.ceil() as usize) + 2 * pad as usize;
    let lh_px = (total_h.ceil() as usize) + 2 * pad as usize;
    let mut cov = vec![0.0f32; lw * lh_px];

    let scale = font.px_scale(size);
    let sf = font.arc.as_scaled(scale);
    for (i, line) in lines.iter().enumerate() {
        let line_w = font.width(size, line);
        let mut pen_x = pad + (wmax - line_w) / 2.0;
        let line_center_y = pad + body_h / 2.0 + i as f32 * lh;
        // glyph vertical box [baseline - asc, baseline - desc] centred on line_center_y
        let baseline = line_center_y + (asc + desc) / 2.0;
        for ch in line.chars() {
            let gid = sf.glyph_id(ch);
            let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline));
            if let Some(outlined) = font.arc.outline_glyph(glyph) {
                let b = outlined.px_bounds();
                let bx = b.min.x as i32;
                let by = b.min.y as i32;
                outlined.draw(|gx, gy, c| {
                    let x = bx + gx as i32;
                    let y = by + gy as i32;
                    if x >= 0 && y >= 0 && (x as usize) < lw && (y as usize) < lh_px {
                        let idx = y as usize * lw + x as usize;
                        if c > cov[idx] {
                            cov[idx] = c;
                        }
                    }
                });
            }
            pen_x += sf.h_advance(gid).round();
        }
    }

    let n = lw * lh_px;
    let mut rgba = vec![[0u8; 4]; n];
    if let Some((stroke_col, w)) = colors.stroke {
        // stroke coverage: morphological dilation of the glyph coverage by a disk of radius w
        let rad = w as i32;
        let mut scov = vec![0.0f32; n];
        let r2 = (rad * rad) as f32;
        for y in 0..lh_px {
            for x in 0..lw {
                let c = cov[y * lw + x];
                if c <= 0.0 {
                    continue;
                }
                let y0 = (y as i32 - rad).max(0) as usize;
                let y1 = (y as i32 + rad).min(lh_px as i32 - 1) as usize;
                let x0 = (x as i32 - rad).max(0) as usize;
                let x1 = (x as i32 + rad).min(lw as i32 - 1) as usize;
                for yy in y0..=y1 {
                    let dy = yy as i32 - y as i32;
                    for xx in x0..=x1 {
                        let dx = xx as i32 - x as i32;
                        if (dx * dx + dy * dy) as f32 <= r2 {
                            let idx = yy * lw + xx;
                            if c > scov[idx] {
                                scov[idx] = c;
                            }
                        }
                    }
                }
            }
        }
        for i in 0..n {
            let fa = cov[i].clamp(0.0, 1.0) as f64;
            let sa = scov[i].clamp(0.0, 1.0) as f64;
            let la = fa + sa * (1.0 - fa);
            if la <= 0.0 {
                continue;
            }
            let mut px = [0u8; 4];
            for k in 0..3 {
                let c = (colors.fill[k] as f64 * fa + stroke_col[k] as f64 * (1.0 - fa) * sa) / la;
                px[k] = c.round().clamp(0.0, 255.0) as u8;
            }
            px[3] = (la * 255.0).round().clamp(0.0, 255.0) as u8;
            rgba[i] = px;
        }
    } else {
        for i in 0..n {
            let a = cov[i].clamp(0.0, 1.0);
            if a <= 0.0 {
                continue;
            }
            rgba[i] = [
                colors.fill[0],
                colors.fill[1],
                colors.fill[2],
                (a * 255.0).round() as u8,
            ];
        }
    }
    TextLayer {
        w: lw,
        h: lh_px,
        rgba,
    }
}

/// Rotate a layer 90° clockwise (like `PIL.Image.rotate(-90, expand=True)`).
pub fn rotate_cw(layer: &TextLayer) -> TextLayer {
    let (ow, oh) = (layer.w, layer.h);
    let (nw, nh) = (oh, ow);
    let mut rgba = vec![[0u8; 4]; nw * nh];
    for ny in 0..nh {
        for nx in 0..nw {
            // (nx, ny) = (oh - 1 - oy, ox)  =>  ox = ny, oy = oh - 1 - nx
            let ox = ny;
            let oy = oh - 1 - nx;
            rgba[ny * nw + nx] = layer.rgba[oy * ow + ox];
        }
    }
    TextLayer { w: nw, h: nh, rgba }
}

/// Alpha-composite a layer centred at `(cx, cy)` on the RGB image.
pub fn blit_centered(img: &mut RgbImage, layer: &TextLayer, cx: i32, cy: i32) {
    let ox = cx - layer.w as i32 / 2;
    let oy = cy - layer.h as i32 / 2;
    for ly in 0..layer.h {
        let y = oy + ly as i32;
        if y < 0 || y >= img.h as i32 {
            continue;
        }
        for lx in 0..layer.w {
            let px = layer.rgba[ly * layer.w + lx];
            if px[3] == 0 {
                continue;
            }
            let x = ox + lx as i32;
            if x < 0 || x >= img.w as i32 {
                continue;
            }
            let a = px[3] as f32 / 255.0;
            let di = (y as usize * img.w + x as usize) * 3;
            for k in 0..3 {
                img.data[di + k] =
                    (px[k] as f32 * a + img.data[di + k] as f32 * (1.0 - a)).round() as u8;
            }
        }
    }
}

/// Rotate a layer clockwise by deg (y-down) with bilinear sampling on premultiplied alpha.
pub fn rotate_layer(layer: &TextLayer, deg: f32) -> TextLayer {
    let (s, c) = deg.to_radians().sin_cos();
    let (w, h) = (layer.w as f32, layer.h as f32);
    let nw = (w * c.abs() + h * s.abs()).ceil() as usize + 2;
    let nh = (w * s.abs() + h * c.abs()).ceil() as usize + 2;
    let (scx, scy, dcx, dcy) = (w / 2.0, h / 2.0, nw as f32 / 2.0, nh as f32 / 2.0);
    let get = |x: i32, y: i32| -> [f32; 4] {
        if x < 0 || y < 0 || x >= layer.w as i32 || y >= layer.h as i32 {
            return [0.0; 4];
        }
        let p = layer.rgba[y as usize * layer.w + x as usize];
        let a = p[3] as f32 / 255.0;
        [p[0] as f32 * a, p[1] as f32 * a, p[2] as f32 * a, a]
    };
    let mut rgba = vec![[0u8; 4]; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let (dx, dy) = (x as f32 + 0.5 - dcx, y as f32 + 0.5 - dcy);
            let sx = dx * c + dy * s + scx - 0.5;
            let sy = -dx * s + dy * c + scy - 0.5;
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0, sy - y0);
            let (xi, yi) = (x0 as i32, y0 as i32);
            let mut acc = [0f32; 4];
            for (ox, oy, wgt) in [
                (0, 0, (1.0 - fx) * (1.0 - fy)),
                (1, 0, fx * (1.0 - fy)),
                (0, 1, (1.0 - fx) * fy),
                (1, 1, fx * fy),
            ] {
                for (a, v) in acc.iter_mut().zip(get(xi + ox, yi + oy)) {
                    *a += v * wgt;
                }
            }
            if acc[3] > 0.5 / 255.0 {
                let ch = |v: f32| (v / acc[3]).round().clamp(0.0, 255.0) as u8;
                rgba[y * nw + x] = [
                    ch(acc[0]),
                    ch(acc[1]),
                    ch(acc[2]),
                    (acc[3] * 255.0).round() as u8,
                ];
            }
        }
    }
    TextLayer { w: nw, h: nh, rgba }
}

/// Lettering options for dialogue blocks.
#[derive(Debug, Clone, Copy)]
pub struct BlockStyle {
    /// Comic ALL CAPS (default true).
    pub uppercase: bool,
    pub line_spacing: f32,
    pub min_size: u32,
    pub max_size: u32,
}

impl Default for BlockStyle {
    fn default() -> Self {
        Self {
            uppercase: true,
            line_spacing: 1.08,
            min_size: 5,
            max_size: 140,
        }
    }
}

/// Alpha-composite a layer with its top-left corner at `(x, y)`.
pub fn blit_top_left(img: &mut RgbImage, layer: &TextLayer, x: i32, y: i32) {
    for ly in 0..layer.h {
        let dy = y + ly as i32;
        if dy < 0 || dy >= img.h as i32 {
            continue;
        }
        for lx in 0..layer.w {
            let px = layer.rgba[ly * layer.w + lx];
            if px[3] == 0 {
                continue;
            }
            let dx = x + lx as i32;
            if dx < 0 || dx >= img.w as i32 {
                continue;
            }
            let a = px[3] as f32 / 255.0;
            let di = (dy as usize * img.w + dx as usize) * 3;
            for k in 0..3 {
                img.data[di + k] =
                    (px[k] as f32 * a + img.data[di + k] as f32 * (1.0 - a)).round() as u8;
            }
        }
    }
}

/// Typeset a dialogue block centred inside `box_` (already inset). Returns fit info for JSON.
pub fn typeset_block(
    img: &mut RgbImage,
    box_: [i32; 4],
    text: &str,
    font: &Font,
    style: &BlockStyle,
) -> Result<Value> {
    let BlockStyle {
        uppercase,
        line_spacing,
        min_size,
        max_size,
    } = *style;
    let [x1, y1, x2, y2] = box_;
    let w = (x2 - x1).max(1) as f32;
    let h = (y2 - y1).max(1) as f32;
    let t = soft_breaks(&if uppercase {
        text.to_uppercase()
    } else {
        text.to_string()
    });
    let (size, lines, lh) = match fit_text(&t, w, h, font, min_size, max_size, line_spacing) {
        Some(f) => f,
        None => {
            let size = min_size;
            let lines = wrap_words(&t, font, size as f32, w).unwrap_or_else(|| vec![t.clone()]);
            let lh = size as f32 * line_spacing;
            (size, lines, lh)
        }
    };
    let (fill, stroke, wants_stroke) = ink_for_region(img, box_);
    let sw = if wants_stroke {
        ((size as f32 * 0.07).round() as u32).max(1)
    } else {
        0
    };
    let colors = TextColors {
        fill,
        stroke: stroke.map(|c| (c, sw)),
    };
    let layer = render_lines_layer(&lines, font, size as f32, lh, &colors);
    let cx = (x1 + x2) / 2;
    let cy = (y1 + y2) / 2;
    blit_centered(img, &layer, cx, cy);
    Ok(json!({ "font_size": size, "lines": lines }))
}

/// Hex colour helper for JSON output.
pub fn hex_color(c: [u8; 3]) -> String {
    hex(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotate_cw_maps_corners() {
        let layer = TextLayer {
            w: 3,
            h: 2,
            rgba: vec![
                [1, 0, 0, 255],
                [2, 0, 0, 255],
                [3, 0, 0, 255],
                [4, 0, 0, 255],
                [5, 0, 0, 255],
                [6, 0, 0, 255],
            ],
        };
        let r = rotate_cw(&layer);
        assert_eq!((r.w, r.h), (2, 3));
        // old top-left (0,0) -> new (oh-1-0, 0) = (1, 0)
        assert_eq!(r.rgba[1][0], 1);
        // old top-right (2,0) -> new (1, 2)
        assert_eq!(r.rgba[2 * 2 + 1][0], 3);
        // old bottom-left (0,1) -> new (0, 0)
        assert_eq!(r.rgba[0][0], 4);
    }

    #[test]
    fn rotate_layer_keeps_ink() {
        let layer = TextLayer {
            w: 20,
            h: 6,
            rgba: vec![[0, 0, 0, 255]; 120],
        };
        let r = rotate_layer(&layer, 30.0);
        let ink: f32 = r.rgba.iter().map(|p| p[3] as f32 / 255.0).sum();
        assert!((ink - 120.0).abs() < 6.0, "ink {ink}");
        assert!(r.w > 20 && r.h > 6);
    }
}
