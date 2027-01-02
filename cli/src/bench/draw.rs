//! Sheet drawing on image::RgbImage: a built-in 5x7 bitmap font (ASCII, upper case), boxes,
//! fills and tints, and the fixed class colours every sheet and grid shares.

use image::{Rgb, RgbImage};

/// Fixed legend (spec): bubble blue, text green, free text orange, SFX magenta, panel grey.
pub const BUBBLE: [u8; 3] = [40, 110, 255];
pub const TEXT: [u8; 3] = [0, 170, 60];
pub const FREE: [u8; 3] = [255, 140, 0];
pub const SFX: [u8; 3] = [230, 0, 200];
pub const PANEL: [u8; 3] = [128, 128, 128];
/// Overlay colour of the erased area (masks stage).
pub const ERASED: [u8; 3] = [255, 30, 30];

/// One colour per run column (header band).
pub const RUNS: [[u8; 3]; 6] = [
    [30, 90, 200],
    [200, 60, 30],
    [20, 150, 90],
    [150, 60, 180],
    [200, 150, 0],
    [60, 60, 60],
];

/// Box colour of an engine block kind or label class.
pub fn class_colour(kind: &str) -> [u8; 3] {
    match kind {
        "dialogue" | "text" => TEXT,
        "caption" | "free" | "free_text" => FREE,
        "sfx" => SFX,
        "bubble" => BUBBLE,
        _ => PANEL,
    }
}

/// 7 rows of 5 bits, most significant bit leftmost.
fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        ' ' => [0; 7],
        'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        'C' => [
            0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110,
        ],
        'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'G' => [
            0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111,
        ],
        'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        'N' => [
            0b10001, 0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001,
        ],
        'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        'Y' => [
            0b10001, 0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100,
        ],
        'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        '0' => [
            0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        '3' => [
            0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        ',' => [0, 0, 0, 0, 0b01100, 0b00100, 0b01000],
        ':' => [0, 0b01100, 0b01100, 0, 0b01100, 0b01100, 0],
        '/' => [0, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0],
        '%' => [
            0b11000, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b00011,
        ],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '(' => [
            0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010,
        ],
        ')' => [
            0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000,
        ],
        '[' => [
            0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110,
        ],
        ']' => [
            0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110,
        ],
        '<' => [
            0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010,
        ],
        '>' => [
            0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000,
        ],
        '#' => [
            0b01010, 0b01010, 0b11111, 0b01010, 0b11111, 0b01010, 0b01010,
        ],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '&' => [
            0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101,
        ],
        _ => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0, 0b00100],
    }
}

/// Width in px of \`s\` at \`scale\` (6 columns per character incl. spacing).
pub fn text_width(s: &str, scale: u32) -> u32 {
    s.chars().count() as u32 * 6 * scale
}

/// Line height in px at \`scale\` (7 rows + 2 spacing).
pub fn text_height(scale: u32) -> u32 {
    9 * scale
}

fn put(img: &mut RgbImage, x: i64, y: i64, c: [u8; 3]) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, Rgb(c));
    }
}

/// Draw \`s\` with its top-left at (x, y); returns the x after the last character.
pub fn text(img: &mut RgbImage, x: i64, y: i64, s: &str, scale: u32, c: [u8; 3]) -> i64 {
    let sc = scale.max(1) as i64;
    let mut pen = x;
    for ch in s.chars() {
        let g = glyph(ch);
        for (row, bits) in g.iter().enumerate() {
            for col in 0..5i64 {
                if bits & (0b10000 >> col) != 0 {
                    for dy in 0..sc {
                        for dx in 0..sc {
                            put(img, pen + col * sc + dx, y + row as i64 * sc + dy, c);
                        }
                    }
                }
            }
        }
        pen += 6 * sc;
    }
    pen
}

/// Fill [x, y, w, h].
pub fn fill(img: &mut RgbImage, r: [i64; 4], c: [u8; 3]) {
    let [x, y, w, h] = r;
    let (x0, y0) = (x.max(0), y.max(0));
    let x1 = (x + w).min(img.width() as i64);
    let y1 = (y + h).min(img.height() as i64);
    for yy in y0..y1 {
        for xx in x0..x1 {
            img.put_pixel(xx as u32, yy as u32, Rgb(c));
        }
    }
}

/// Outline of [x, y, w, h], \`t\` px thick (inside), optionally dashed.
pub fn outline(img: &mut RgbImage, r: [i64; 4], t: i64, c: [u8; 3], dashed: bool) {
    let [x, y, w, h] = r;
    let on = |i: i64| !dashed || (i / 8) % 2 == 0;
    for k in 0..t.max(1) {
        for i in 0..w {
            if on(i) {
                put(img, x + i, y + k, c);
                put(img, x + i, y + h - 1 - k, c);
            }
        }
        for i in 0..h {
            if on(i) {
                put(img, x + k, y + i, c);
                put(img, x + w - 1 - k, y + i, c);
            }
        }
    }
}

/// Blend \`c\` at \`alpha\` over every pixel where \`mask\` is set (mask is w*h, row-major).
pub fn tint(img: &mut RgbImage, mask: &[bool], c: [u8; 3], alpha: f32) {
    let w = img.width() as usize;
    for (i, on) in mask.iter().enumerate() {
        if *on {
            let p = img.get_pixel_mut((i % w) as u32, (i / w) as u32);
            for k in 0..3 {
                p.0[k] = (p.0[k] as f32 * (1.0 - alpha) + c[k] as f32 * alpha).round() as u8;
            }
        }
    }
}

/// Text on a filled background strip (readable on any page).
pub fn label(img: &mut RgbImage, x: i64, y: i64, s: &str, scale: u32, fg: [u8; 3], bg: [u8; 3]) {
    let pad = scale as i64 * 2;
    fill(
        img,
        [
            x,
            y,
            text_width(s, scale) as i64 + 2 * pad,
            text_height(scale) as i64 + pad,
        ],
        bg,
    );
    text(img, x + pad, y + pad, s, scale, fg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_draws_inside_its_box() {
        let mut img = RgbImage::from_pixel(40, 20, Rgb([255, 255, 255]));
        let end = text(&mut img, 1, 1, "A1", 1, [0, 0, 0]);
        assert_eq!(end, 13);
        let dark = img.pixels().filter(|p| p.0 == [0, 0, 0]).count();
        // 'A' has 18 lit cells, '1' has 10
        assert_eq!(dark, 28);
        assert!(img.get_pixel(0, 0).0 == [255, 255, 255]);
    }

    #[test]
    fn outline_and_fill_clip() {
        let mut img = RgbImage::new(10, 10);
        fill(&mut img, [-5, -5, 8, 8], [9, 9, 9]);
        assert_eq!(img.get_pixel(2, 2).0, [9, 9, 9]);
        assert_eq!(img.get_pixel(3, 3).0, [0, 0, 0]);
        outline(&mut img, [5, 5, 20, 20], 1, [7, 7, 7], false);
        assert_eq!(img.get_pixel(5, 9).0, [7, 7, 7]);
    }
}
