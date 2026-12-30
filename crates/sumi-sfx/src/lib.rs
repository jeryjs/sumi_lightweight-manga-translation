//! Stage 6 — SFX (onomatopoeia): lexicon translation + in-place display lettering.
//!
//! A curated lexicon of ~235 Japanese sound effects (keys folded
//! to hiragana, trailing っ/ー/ん trimmed, doubled/rendaku forms handled) and lettering with
//! Bangers (one line or a balanced 2-word split, vertical boxes rotated 90°, heavy outline,
//! ink picked from the cleaned background). Unknown SFX return `None` and are left untouched.

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::Result;
use serde_json::{Value, json};
use unicode_normalization::UnicodeNormalization;

use sumi_letter::RgbImage;
use sumi_letter::typeset::{
    Font, TextColors, blit_centered, hex_color, render_lines_layer, rotate_cw,
};

static LEXICON: &[(&str, &str)] = &[
    ("どき", "THUMP"),
    ("どきどき", "BA-DUMP BA-DUMP"),
    ("どくん", "THROB"),
    ("どくどく", "POUND POUND"),
    ("びく", "FLINCH"),
    ("びくびく", "TREMBLE"),
    ("ぞく", "SHIVER"),
    ("ぞくぞく", "SHIVER"),
    ("ずき", "THROB"),
    ("ずきずき", "THROB THROB"),
    ("ちく", "PRICK"),
    ("がく", "JOLT"),
    ("がくん", "JOLT"),
    ("がーん", "SHOCK"),
    ("きゅん", "ACHE"),
    ("ぴゅー", "WHOOSH"),
    ("ぴゅーん", "WHOOSH"),
    ("ぴゅん", "WHOOSH"),
    ("ぴしゅー", "WHOOSH"),
    ("ぴしゅーん", "WHOOSH"),
    ("びゅー", "WHOOSH"),
    ("びゅーん", "WHOOSH"),
    ("ひゅー", "WHISTLE"),
    ("ひゅーん", "WHISTLE"),
    ("しゅっ", "SWISH"),
    ("さっ", "SWISH"),
    ("すっ", "SLIP"),
    ("だっ", "DASH"),
    ("ばっ", "WHOOSH"),
    ("ばばっ", "WHOOSH"),
    ("すた", "TAP"),
    ("すたすた", "TAP TAP"),
    ("とことこ", "TAP TAP"),
    ("どた", "STOMP"),
    ("どたばた", "STOMP"),
    ("ずー", "ROLL"),
    ("ずず", "SLIDE"),
    ("じり", "INCH"),
    ("ずり", "SHIFT"),
    ("ずるずる", "DRAG"),
    ("ぐるぐる", "SPIN SPIN"),
    ("ぐるり", "SPIN"),
    ("くるり", "TWIRL"),
    ("ふわ", "FLOAT"),
    ("ふわり", "FLOAT"),
    ("はぁ", "SIGH..."),
    ("はあ", "SIGH..."),
    ("はー", "SIGH..."),
    ("はぁっ", "HAAH"),
    ("ぜー", "PANT"),
    ("ぜーはー", "PANT PANT"),
    ("ぜいぜい", "PANT PANT"),
    ("はーはー", "PANT PANT"),
    ("ふー", "PHEW"),
    ("ふぅ", "PHEW"),
    ("ほっ", "PHEW"),
    ("ほっと", "PHEW"),
    ("ひそ", "PSST"),
    ("ひそひそ", "PSST PSST"),
    ("こそこそ", "SNEAK"),
    ("こっそり", "SNEAK"),
    ("ぼそ", "MUTTER"),
    ("ぼそっ", "MUTTER"),
    ("ぶつぶつ", "MUTTER"),
    ("ごにょ", "MUTTER"),
    ("ばん", "BANG"),
    ("ばーん", "BANG"),
    ("どん", "BOOM"),
    ("どーん", "BOOM"),
    ("ずどん", "KA-BOOM"),
    ("ずどーん", "KA-BOOM"),
    ("どかん", "BAM"),
    ("どかーん", "BAM"),
    ("ずば", "SLASH"),
    ("ずばば", "SLASH"),
    ("がし", "GRAB"),
    ("がっ", "CLAMP"),
    ("ぐっ", "GRIP"),
    ("ぎゅ", "SQUEEZE"),
    ("ぎゅー", "SQUEEZE"),
    ("ばし", "SMACK"),
    ("ぱし", "SLAP"),
    ("ぱん", "POP"),
    ("ぽん", "POP"),
    ("ぽか", "BOP"),
    ("すぱ", "SWAT"),
    ("ごつ", "THUD"),
    ("ごっ", "THUD"),
    ("どす", "THUD"),
    ("ずし", "THUD"),
    ("どたん", "THUD"),
    ("ばたん", "SLAM"),
    ("とん", "TAP"),
    ("こつ", "TAP"),
    ("たん", "TAP"),
    ("かち", "CLICK"),
    ("かちかち", "CLICK CLICK"),
    ("がちゃ", "CLICK"),
    ("がちゃん", "CLANK"),
    ("かん", "CLANG"),
    ("かんかん", "CLANG CLANG"),
    ("がしゃ", "CLATTER"),
    ("がしゃん", "CLATTER"),
    ("がた", "CLATTER"),
    ("がたがた", "RATTLE"),
    ("がらがら", "RATTLE"),
    ("からから", "RATTLE"),
    ("からん", "CLINK"),
    ("ちりん", "DING"),
    ("ぴし", "SNAP"),
    ("びし", "SNAP"),
    ("ぴしぴし", "CRACK"),
    ("ばき", "CRACK"),
    ("ぼき", "SNAP"),
    ("ぐしゃ", "CRUNCH"),
    ("めり", "CRUNCH"),
    ("ぐに", "SQUISH"),
    ("ぷに", "SQUISH"),
    ("ぷにぷに", "SQUISH SQUISH"),
    ("むに", "SQUISH"),
    ("ぽたぽた", "DRIP DRIP"),
    ("ぽと", "DRIP"),
    ("ぽたり", "DRIP"),
    ("ざば", "SPLASH"),
    ("ざばん", "SPLASH"),
    ("ぱしゃ", "SPLASH"),
    ("ぱしゃぱしゃ", "SPLASH SPLASH"),
    ("ぼちゃん", "PLOP"),
    ("ぽちゃん", "PLOP"),
    ("ぶくぶく", "BUBBLE"),
    ("にょき", "SPROUT"),
    ("ずぼ", "THRUST"),
    ("にゅ", "SLIP"),
    ("ぬる", "SLIDE"),
    ("ぺた", "PAT"),
    ("ぺたぺた", "PAT PAT"),
    ("とす", "TOSS"),
    ("すとん", "PLOP"),
    ("ばさ", "FLUMP"),
    ("ばさばさ", "FLAP"),
    ("ぱた", "FLOP"),
    ("ぱたぱた", "FLUTTER"),
    ("ばたばた", "FLAP"),
    ("ばち", "ZAP"),
    ("びり", "ZAP"),
    ("びりびり", "ZAP ZAP"),
    ("ばちばち", "ZAP ZAP"),
    ("ぱち", "BLINK"),
    ("ぱちぱち", "CLAP CLAP"),
    ("ぱちくり", "BLINK"),
    ("しゅわ", "FIZZ"),
    ("しゅわしゅわ", "FIZZ"),
    ("もわ", "STEAM"),
    ("ぽかぽか", "WARM"),
    ("ほかほか", "STEAMY"),
    ("ひたひた", "SLAP SLAP"),
    ("ずる", "SLURP"),
    ("ちゅる", "SLURP"),
    ("ごそ", "RUSTLE"),
    ("ごそごそ", "RUSTLE"),
    ("さわさわ", "RUSTLE"),
    ("さらさら", "RUSTLE"),
    ("しゅる", "SHLIP"),
    ("しゅるる", "SHLIP"),
    ("ぐにゅ", "SQUISH"),
    ("もぐ", "MUNCH"),
    ("もぐもぐ", "MUNCH MUNCH"),
    ("ぱく", "CHOMP"),
    ("ぱくぱく", "CHOMP"),
    ("がつ", "CHOMP"),
    ("がつがつ", "CHOMP CHOMP"),
    ("ごく", "GULP"),
    ("ごくり", "GULP"),
    ("ごくん", "GULP"),
    ("げほ", "COUGH"),
    ("ごほ", "COUGH"),
    ("くしゅん", "SNIFF"),
    ("めそめそ", "SOB"),
    ("しくしく", "SOB"),
    ("びえー", "WAIL"),
    ("にや", "GRIN"),
    ("にやり", "GRIN"),
    ("にっぱ", "GRIN"),
    ("にこ", "SMILE"),
    ("にこにこ", "SMILE"),
    ("へへ", "HEH"),
    ("ふふ", "HEH"),
    ("ふん", "HUMPH"),
    ("ふつ", "HUFF"),
    ("ちっ", "TCH"),
    ("ちぇっ", "TCH"),
    ("おどおど", "JITTER"),
    ("きょろきょろ", "LOOK AROUND"),
    ("じろじろ", "STARE"),
    ("ちら", "GLANCE"),
    ("ちらり", "GLANCE"),
    ("じー", "STARE"),
    ("じっ", "STARE"),
    ("うずうず", "FIDGET"),
    ("そわそわ", "FIDGET"),
    ("うろうろ", "PACE"),
    ("ぺこ", "BOW"),
    ("ぺこり", "BOW"),
    ("ぷ", "PFFT"),
    ("ぷっ", "PFFT"),
    ("ぷー", "PFFT"),
    ("ぷく", "PUFF"),
    ("きら", "SPARKLE"),
    ("きらきら", "SPARKLE"),
    ("ぴか", "FLASH"),
    ("ぴかぴか", "SPARKLE"),
    ("ぴっ", "BEEP"),
    ("ぴぴ", "BEEP BEEP"),
    ("ぴこ", "DING"),
    ("ぴこーん", "DING"),
    ("しーん", "SILENCE"),
    ("えー", "EHH"),
    ("しいん", "SILENCE"),
    ("ざわざわ", "MURMUR"),
    ("ざわ", "RUMBLE"),
    ("わいわい", "CHATTER"),
    ("ごごご", "RUMBLE"),
    ("ごろごろ", "RUMBLE"),
    ("ぐー", "GRRR"),
    ("にゃ", "MEOW"),
    ("にゃー", "MEOW"),
    ("わん", "WOOF"),
    ("わんわん", "WOOF WOOF"),
    ("ははは", "HAHAHA"),
    ("あはは", "AHAHA"),
    ("わはは", "WAHAHA"),
    ("くすくす", "GIGGLE"),
    ("げらげら", "GUFFAW"),
    ("ちゅっ", "SMOOCH"),
    ("ちゅー", "SMOOCH"),
    ("すくらっぷ", "SCRAP"),
];

fn lexicon() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| LEXICON.iter().copied().collect())
}

fn kata_to_hira(s: &str) -> String {
    s.chars()
        .map(|ch| {
            let u = ch as u32;
            if (0x30A1..=0x30F6).contains(&u) {
                char::from_u32(u - 0x60).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect()
}

/// NFKC, katakana -> hiragana, keep only kana + kanji + ー.
pub fn normalise(text: &str) -> String {
    let nfkc: String = text.trim().nfkc().collect();
    let hira = kata_to_hira(&nfkc);
    hira.chars()
        .filter(|&ch| {
            let u = ch as u32;
            (0x3040..=0x309f).contains(&u) || (0x4e00..=0x9fff).contains(&u) || ch == 'ー'
        })
        .collect()
}

/// Lookup candidates: exact, then progressively trimmed endings (っ ー ん っ ー ん っ).
fn variants(n: &str) -> Vec<&str> {
    let mut out = vec![n];
    let trims = ['っ', 'ー', 'ん', 'っ', 'ー', 'ん', 'っ'];
    let mut cur = n;
    for trim in trims {
        if cur.chars().count() > 1 && cur.ends_with(trim) {
            cur = &cur[..cur.len() - trim.len_utf8()];
            out.push(cur);
        } else {
            break;
        }
    }
    out
}

fn lookup_norm(n: &str, depth: u32) -> Option<String> {
    if n.is_empty() {
        return None;
    }
    for v in variants(n) {
        if let Some(&t) = lexicon().get(v) {
            return Some(t.to_string());
        }
    }
    let chars: Vec<char> = n.chars().collect();
    // doubled SFX: ドキドキ, ピシューンヒシューン (rendaku: first char differs), わんわん
    if depth == 0 && chars.len() >= 4 && chars.len().is_multiple_of(2) {
        let half = chars.len() / 2;
        let a: String = chars[..half].iter().collect();
        let b: String = chars[half..].iter().collect();
        let ac: Vec<char> = a.chars().collect();
        let bc: Vec<char> = b.chars().collect();
        if (a == b || (ac.len() > 1 && ac[1..] == bc[1..]))
            && let Some(base) = lookup_norm(&a, depth + 1)
        {
            let core = base.trim_end_matches(['.', '!', '…']);
            return Some(format!("{core} {core}"));
        }
    }
    None
}

/// English SFX for a Japanese onomatopoeia, or `None` when unknown.
pub fn lookup_sfx(text: &str) -> Option<String> {
    let n = normalise(text);
    if n.is_empty() {
        return None;
    }
    lookup_norm(&n, 0)
}

/// Split `text` into two balanced word lines (`None` when it is a single word).
fn split_two_lines(text: &str) -> Option<Vec<String>> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 2 {
        return None;
    }
    let mut best = 0usize;
    let mut best_diff = usize::MAX;
    for i in 1..words.len() {
        let l: String = words[..i].join(" ");
        let r: String = words[i..].join(" ");
        let diff = (l.chars().count() as i64 - r.chars().count() as i64).unsigned_abs() as usize;
        if diff < best_diff {
            best_diff = diff;
            best = i;
        }
    }
    Some(vec![words[..best].join(" "), words[best..].join(" ")])
}

/// Largest font size at which all `lines` fit (single line or stacked), scanning down from
/// `max_size` like the reference. Returns `(size, line_height)`.
fn fit_lines(lines: &[String], avail_w: f32, avail_h: f32, font: &Font) -> (u32, f32) {
    let min_size = 5u32;
    let max_size = 150u32;
    let spacing = 1.05f32;
    for size in (min_size..=max_size).rev() {
        let lh = size as f32 * spacing;
        let mut max_w = 0.0f32;
        let mut max_h = 0.0f32;
        for ln in lines {
            let (w, h) = font.ink_size(size as f32, ln);
            max_w = max_w.max(w);
            max_h = max_h.max(h);
        }
        let total_h = lh * (lines.len().saturating_sub(1)) as f32 + max_h;
        if max_w <= avail_w && total_h <= avail_h {
            return (size, lh);
        }
    }
    (min_size, min_size as f32 * spacing)
}

/// Fill + outline colours from the cleaned background under the box (mean luma threshold 128).
fn ink_for(img: &RgbImage, box_: [i32; 4]) -> ([u8; 3], [u8; 3]) {
    let x1 = box_[0].max(0) as usize;
    let y1 = box_[1].max(0) as usize;
    let x2 = box_[2].max(0) as usize;
    let y2 = box_[3].max(0) as usize;
    let (mean, _) = img.luma_stats(x1, y1, x2, y2);
    if mean > 128.0 {
        ([0, 0, 0], [255, 255, 255])
    } else {
        ([255, 255, 255], [0, 0, 0])
    }
}

/// Look of the erased original SFX, measured by diffing the source page against the clean plate.
#[derive(Debug, Clone)]
pub struct SfxLook {
    /// centre of the oriented box around the strokes
    pub cx: f32,
    pub cy: f32,
    /// reading direction in degrees, y-down (positive = clockwise); 90 = top-to-bottom
    pub angle: f32,
    /// extent along / across the reading direction (px)
    pub len: f32,
    pub thick: f32,
    pub fill: [u8; 3],
    /// outline colour and width (px, in the original) when the original has a visible outline
    pub outline: Option<([u8; 3], f32)>,
}

/// Per-channel difference that marks a pixel as erased SFX ink.
const DIFF_T: i32 = 56;

fn median_rgb(px: &[[u8; 3]]) -> Option<[u8; 3]> {
    if px.is_empty() {
        return None;
    }
    Some(std::array::from_fn(|k| {
        let mut v: Vec<u8> = px.iter().map(|p| p[k]).collect();
        v.sort_unstable();
        v[v.len() / 2]
    }))
}

fn luma3(c: [u8; 3]) -> i32 {
    RgbImage::luma(c[0], c[1], c[2]) as i32
}

/// Measure angle, oriented size, centre, fill and outline of the original SFX inside box_.
/// None when too little of it was erased to measure (caller falls back to the box).
pub fn measure_sfx(orig: &RgbImage, clean: &RgbImage, box_: [i32; 4]) -> Option<SfxLook> {
    if orig.w != clean.w || orig.h != clean.h {
        return None;
    }
    let (iw, ih) = (orig.w as i32, orig.h as i32);
    let pad = 3;
    let (x1, y1) = ((box_[0] - pad).max(0), (box_[1] - pad).max(0));
    let (x2, y2) = ((box_[2] + pad).min(iw), (box_[3] + pad).min(ih));
    let (w, h) = (x2 - x1, y2 - y1);
    if w < 4 || h < 4 {
        return None;
    }
    let idx = |x: i32, y: i32| ((y - y1) * w + (x - x1)) as usize;
    let inb = |x: i32, y: i32| x >= x1 && x < x2 && y >= y1 && y < y2;
    let mut on = vec![false; (w * h) as usize];
    for y in y1..y2 {
        for x in x1..x2 {
            let (p, q) = (
                orig.pixel(x as usize, y as usize),
                clean.pixel(x as usize, y as usize),
            );
            let d = (0..3)
                .map(|k| (p[k] as i32 - q[k] as i32).abs())
                .max()
                .unwrap_or(0);
            on[idx(x, y)] = d > DIFF_T;
        }
    }
    // background = unchanged pixels reachable from the border; everything else (strokes plus
    // the fill they enclose, e.g. white letters inside a black outline on white paper) is glyph
    let mut bg = vec![false; on.len()];
    let mut stack: Vec<(i32, i32)> = Vec::new();
    for x in x1..x2 {
        stack.push((x, y1));
        stack.push((x, y2 - 1));
    }
    for y in y1..y2 {
        stack.push((x1, y));
        stack.push((x2 - 1, y));
    }
    while let Some((x, y)) = stack.pop() {
        let i = idx(x, y);
        if on[i] || bg[i] {
            continue;
        }
        bg[i] = true;
        for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
            if inb(nx, ny) {
                stack.push((nx, ny));
            }
        }
    }
    let solid = |x: i32, y: i32| inb(x, y) && !bg[idx(x, y)];
    let mut pts: Vec<(f32, f32)> = Vec::new();
    for y in y1..y2 {
        for x in x1..x2 {
            if solid(x, y) {
                pts.push((x as f32 + 0.5, y as f32 + 0.5));
            }
        }
    }
    if pts.len() < 30 || pts.len() as f32 > 0.9 * (w * h) as f32 {
        return None;
    }

    // principal axis = reading direction
    let n = pts.len() as f32;
    let (sx, sy) = pts
        .iter()
        .fold((0.0f32, 0.0f32), |s, p| (s.0 + p.0, s.1 + p.1));
    let (mx, my) = (sx / n, sy / n);
    let (mut sxx, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
    for &(x, y) in &pts {
        let (dx, dy) = (x - mx, y - my);
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let (sxx, syy, sxy) = (sxx / n, syy / n, sxy / n);
    let half = (((sxx - syy) / 2.0).powi(2) + sxy * sxy).sqrt();
    let (l1, l2) = (
        (sxx + syy) / 2.0 + half,
        ((sxx + syy) / 2.0 - half).max(1e-3),
    );
    let mut angle = (0.5 * (2.0 * sxy).atan2(sxx - syy)).to_degrees();
    if (l1 / l2).sqrt() < 1.25 {
        // blob-shaped: no reliable direction, keep the box's orientation
        angle = if h as f32 > 1.3 * w as f32 { 90.0 } else { 0.0 };
    }
    if angle.abs() >= 80.0 {
        angle = 90.0;
    } else if angle.abs() < 4.0 {
        angle = 0.0;
    }

    // oriented extents (1st..99th percentile) and the centre of that box
    let (s, c) = angle.to_radians().sin_cos();
    let mut us: Vec<f32> = Vec::with_capacity(pts.len());
    let mut vs: Vec<f32> = Vec::with_capacity(pts.len());
    for &(x, y) in &pts {
        let (dx, dy) = (x - mx, y - my);
        us.push(dx * c + dy * s);
        vs.push(-dx * s + dy * c);
    }
    let pct = |v: &mut Vec<f32>| {
        v.sort_by(f32::total_cmp);
        let k = v.len() / 100;
        (v[k], v[v.len() - 1 - k])
    };
    let (ulo, uhi) = pct(&mut us);
    let (vlo, vhi) = pct(&mut vs);
    let (um, vm) = ((ulo + uhi) / 2.0, (vlo + vhi) / 2.0);
    let (cx, cy) = (mx + um * c - vm * s, my + um * s + vm * c);

    // ink: edge pixels vs inner / deep pixels of the glyph
    let (mut edge, mut inner, mut core) = (Vec::new(), Vec::new(), Vec::new());
    for y in y1..y2 {
        for x in x1..x2 {
            if !solid(x, y) {
                continue;
            }
            let p = orig.pixel(x as usize, y as usize);
            if [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
                .iter()
                .any(|&(a, b)| !solid(a, b))
            {
                edge.push(p);
                continue;
            }
            inner.push(p);
            if (-2..=2).all(|dy| (-2..=2).all(|dx| solid(x + dx, y + dy))) {
                core.push(p);
            }
        }
    }
    let edge_c = median_rgb(&edge)?;
    // thin strokes are mostly antialiased edge pixels: take the fill from the strongest ink only
    // (top 30% by difference from the clean plate)
    let mut strong: Vec<(i32, [u8; 3])> = Vec::new();
    for y in y1..y2 {
        for x in x1..x2 {
            if solid(x, y) {
                let (p, q) = (
                    orig.pixel(x as usize, y as usize),
                    clean.pixel(x as usize, y as usize),
                );
                let d = (0..3)
                    .map(|k| (p[k] as i32 - q[k] as i32).abs())
                    .max()
                    .unwrap_or(0);
                strong.push((d, p));
            }
        }
    }
    strong.sort_by_key(|e| std::cmp::Reverse(e.0));
    strong.truncate((strong.len() * 3 / 10).max(1));
    let strong_px: Vec<[u8; 3]> = strong.iter().map(|e| e.1).collect();
    // paper colour under the glyph (clean plate)
    let mut paper: Vec<[u8; 3]> = Vec::new();
    for y in y1..y2 {
        for x in x1..x2 {
            if solid(x, y) {
                paper.push(clean.pixel(x as usize, y as usize));
            }
        }
    }
    let lbg = luma3(median_rgb(&paper).unwrap_or([255; 3]));
    let strong_c = median_rgb(&strong_px).unwrap_or(edge_c);
    let le = luma3(edge_c);
    // a real outline has an edge colour outside the fill..paper range; antialiasing lands between
    let between = |l: i32, a: i32, b: i32| l >= a.min(b) - 25 && l <= a.max(b) + 25;
    let core_c = (core.len() >= 20).then(|| median_rgb(&core)).flatten();
    let outlined = core_c.is_some_and(|c| {
        let lc = luma3(c);
        (lc - le).abs() > 60 && !between(le, lc, lbg)
    });
    let fill = if outlined {
        core_c.unwrap_or(strong_c)
    } else {
        strong_c
    };
    let lf = luma3(fill);
    let outline = outlined.then(|| {
        let k = edge
            .iter()
            .chain(&inner)
            .filter(|p| {
                let l = luma3(**p);
                (l - le).abs() < (l - lf).abs()
            })
            .count();
        (
            edge_c,
            (k as f32 / edge.len().max(1) as f32).clamp(1.0, 8.0),
        )
    });
    Some(SfxLook {
        cx,
        cy,
        angle,
        len: (uhi - ulo).max(1.0),
        thick: (vhi - vlo).max(1.0),
        fill,
        outline,
    })
}

/// Draw text as an in-place SFX. With a measured look it matches the original's angle,
/// oriented size, centre, fill and outline; without one it fills box_ (90 degrees when tall).
pub fn typeset_sfx(
    img: &mut RgbImage,
    box_: [i32; 4],
    look: Option<&SfxLook>,
    text: &str,
    font: &Font,
    uppercase: bool,
    allow_grow: f32,
) -> Result<Value> {
    let [bx1, by1, bx2, by2] = box_;
    let bw = (bx2 - bx1).max(1) as f32;
    let bh = (by2 - by1).max(1) as f32;
    let t = if uppercase {
        text.to_uppercase()
    } else {
        text.to_string()
    };
    let (cx, cy, angle, avail_w, avail_h) = match look {
        Some(l) => (
            l.cx,
            l.cy,
            l.angle,
            l.len * allow_grow,
            l.thick * allow_grow,
        ),
        None => {
            let (cx, cy) = (((bx1 + bx2) / 2) as f32, ((by1 + by2) / 2) as f32);
            let (aw, ah) = (bw * allow_grow, bh * allow_grow);
            if bh > 1.30 * bw {
                (cx, cy, 90.0, ah, aw)
            } else {
                (cx, cy, 0.0, aw, ah)
            }
        }
    };
    let stroke_ratio = 0.10f32;
    let eff_w = avail_w / 1.06;
    let eff_h = avail_h / 1.06;

    let mut candidates: Vec<Vec<String>> = vec![vec![t.clone()]];
    if let Some(two) = split_two_lines(&t) {
        candidates.push(two);
    }
    struct FitChoice {
        score: (u32, i32),
        size: u32,
        line_height: f32,
        lines: Vec<String>,
    }
    let mut best: Option<FitChoice> = None;
    for cand in candidates {
        let (s, lh_) = fit_lines(&cand, eff_w, eff_h, font);
        let score = (s, -(cand.len() as i32)); // bigger font wins; ties go to fewer lines
        if best.as_ref().is_none_or(|b| score > b.score) {
            best = Some(FitChoice {
                score,
                size: s,
                line_height: lh_,
                lines: cand,
            });
        }
    }
    let FitChoice {
        size,
        line_height: lh_,
        lines,
        ..
    } = best.expect("at least one candidate");

    let (fill, stroke) = match look {
        Some(l) => {
            let stroke = match l.outline {
                Some((col, ow)) => {
                    let sw = (ow * size as f32 / l.thick).round() as u32;
                    Some((col, sw.clamp(1, (size / 5).max(1))))
                }
                None => {
                    // no outline in the original: add a thin one only if the fill would vanish
                    let (bg, _) = img.luma_stats(
                        bx1.max(0) as usize,
                        by1.max(0) as usize,
                        bx2.max(0) as usize,
                        by2.max(0) as usize,
                    );
                    let lf = luma3(l.fill);
                    ((bg - lf as f32).abs() < 80.0).then(|| {
                        let c = if lf > 127 { [0, 0, 0] } else { [255, 255, 255] };
                        (c, ((size as f32 * 0.06).round() as u32).max(1))
                    })
                }
            };
            (l.fill, stroke)
        }
        None => {
            let (f, s) = ink_for(img, box_);
            (
                f,
                Some((s, ((size as f32 * stroke_ratio).round() as u32).max(1))),
            )
        }
    };
    let colors = TextColors { fill, stroke };
    let mut layer = render_lines_layer(&lines, font, size as f32, lh_, &colors);
    if angle == 90.0 {
        layer = rotate_cw(&layer);
    } else if angle != 0.0 {
        layer = sumi_letter::typeset::rotate_layer(&layer, angle);
    }
    blit_centered(img, &layer, cx.round() as i32, cy.round() as i32);
    Ok(json!({
        "font_size": size,
        "lines": lines,
        "angle": (angle * 10.0).round() / 10.0,
        "vertical": angle == 90.0,
        "stroke": stroke.map(|s| s.1),
        "fill": hex_color(fill),
        "stroke_fill": stroke.map(|s| hex_color(s.0)),
        "measured": look.is_some(),
        "sfx": true,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexicon_lookup_handles_variants() {
        assert_eq!(lookup_sfx("ドキッ！").as_deref(), Some("THUMP"));
        assert_eq!(lookup_sfx("はぁ。").as_deref(), Some("SIGH..."));
        assert_eq!(lookup_sfx("ひそ♡").as_deref(), Some("PSST"));
        assert_eq!(lookup_sfx("ぷ").as_deref(), Some("PFFT"));
        assert_eq!(
            lookup_sfx("ピシューンヒシューン").as_deref(),
            Some("WHOOSH WHOOSH")
        );
        assert_eq!(lookup_sfx("ピューン").as_deref(), Some("WHOOSH"));
        assert_eq!(lookup_sfx("スクラップ").as_deref(), Some("SCRAP"));
        assert_eq!(lookup_sfx(""), None);
        assert_eq!(lookup_sfx(""), None);
    }

    #[test]
    fn normalise_folds_katakana_and_punct() {
        assert_eq!(normalise("ピシューン"), "ぴしゅーん");
        assert_eq!(normalise("ドキッ！"), "どきっ");
        assert_eq!(normalise("ﾋﾟｭｰﾝ"), "ぴゅーん");
    }

    #[test]
    fn two_line_split_is_balanced() {
        assert_eq!(
            split_two_lines("WHOOSH WHOOSH"),
            Some(vec!["WHOOSH".into(), "WHOOSH".into()])
        );
        assert_eq!(split_two_lines("SIGH..."), None);
    }

    fn bar(
        w: usize,
        h: usize,
        bg: [u8; 3],
        deg: f32,
        paint: impl Fn(f32, f32) -> Option<[u8; 3]>,
    ) -> (RgbImage, RgbImage) {
        let clean = RgbImage::new(w, h, bg.repeat(w * h));
        let mut data = bg.repeat(w * h);
        let (s, c) = deg.to_radians().sin_cos();
        let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                if let Some(px) = paint(dx * c + dy * s, -dx * s + dy * c) {
                    data[(y * w + x) * 3..][..3].copy_from_slice(&px);
                }
            }
        }
        (RgbImage::new(w, h, data), clean)
    }

    #[test]
    fn measures_tilted_sfx() {
        let (orig, clean) = bar(160, 120, [255; 3], 30.0, |u, v| {
            (u.abs() < 50.0 && v.abs() < 8.0).then_some([20, 20, 20])
        });
        let l = measure_sfx(&orig, &clean, [10, 10, 150, 110]).unwrap();
        assert!((l.angle - 30.0).abs() < 3.0, "angle {}", l.angle);
        assert!((l.cx - 80.0).abs() < 2.0 && (l.cy - 60.0).abs() < 2.0);
        assert!(l.len > 90.0 && l.thick < 20.0);
        assert!(luma3(l.fill) < 60 && l.outline.is_none());
    }

    #[test]
    fn measures_outlined_white_sfx() {
        let (orig, clean) = bar(120, 60, [128; 3], 0.0, |u, v| {
            if u.abs() < 37.0 && v.abs() < 7.0 {
                Some([255, 255, 255])
            } else if u.abs() < 40.0 && v.abs() < 10.0 {
                Some([0, 0, 0])
            } else {
                None
            }
        });
        let l = measure_sfx(&orig, &clean, [5, 5, 115, 55]).unwrap();
        assert_eq!(l.angle, 0.0);
        assert!(luma3(l.fill) > 200);
        let (col, w) = l.outline.expect("outline");
        assert!(
            luma3(col) < 60 && (2.0..=4.5).contains(&w),
            "outline width {w}"
        );
    }
}
