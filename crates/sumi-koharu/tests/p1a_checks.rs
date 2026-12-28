//! The 7 P1a prototype checks (pure images + rects, no Project/Session/GPU),
//! ported to sumi-koharu from `%TEMP%/sumi-research/p1a-koharu-entangle/proto/prototype/src/main.rs`.

use image::{GrayImage, Luma, Rgb, RgbImage, imageops};
use sumi_koharu::Rect;
use sumi_koharu::inpaint::{
    Fill, FlatPage, FlatPlace, Region, Verdict, aligned, around, matched, plan, telea_inpaint,
};

/// Paper `paper` 60x50 with a 10x6 lettering mask at (20,20).
fn page(paper: impl Fn(u32, u32) -> [u8; 3]) -> (RgbImage, GrayImage, Rect, GrayImage) {
    let image = RgbImage::from_fn(60, 50, |x, y| Rgb(paper(x, y)));
    let rect = Rect {
        x: 20,
        y: 20,
        width: 10,
        height: 6,
    };
    let mask = GrayImage::from_pixel(10, 6, Luma([255]));
    let mut covered = GrayImage::new(60, 50);
    imageops::replace(&mut covered, &mask, 20, 20);
    (image, covered, rect, mask)
}

#[test]
fn flat_colour_tier() {
    let (mut image, covered, rect, mask) = page(|_, _| [240, 238, 230]);
    let verdict = FlatPage::new(&mut image, &covered).fill(rect, &mask, &FlatPlace::default());
    assert!(matches!(verdict, Verdict::Filled(Fill::Color)));
    assert_eq!(image.get_pixel(25, 23).0, [240, 238, 230]);
}

#[test]
fn flat_smooth_tier() {
    let (mut image, covered, rect, mask) = page(|x, _| [(60 + 3 * x) as u8; 3]);
    let verdict = FlatPage::new(&mut image, &covered).fill(rect, &mask, &FlatPlace::default());
    assert!(matches!(verdict, Verdict::Filled(Fill::Smooth)));
    let [value, ..] = image.get_pixel(25, 23).0;
    assert!(value.abs_diff((60 + 3 * 25) as u8) <= 4, "{value}");
}

#[test]
fn flat_art_falls_back_to_model() {
    let (mut image, covered, rect, mask) = page(|x, y| {
        if (x / 2 + y / 2) % 2 == 0 {
            [0, 0, 0]
        } else {
            [255, 255, 255]
        }
    });
    let verdict = FlatPage::new(&mut image, &covered).fill(rect, &mask, &FlatPlace::default());
    assert!(matches!(verdict, Verdict::Model(_)));
}

#[test]
fn telea_fills_from_surroundings() {
    let mut image = RgbImage::from_pixel(40, 40, Rgb([200, 100, 50]));
    for x in 0..40 {
        image.put_pixel(x, 0, Rgb([10, 20, 30])); // a known edge line
    }
    image.put_pixel(0, 0, Rgb([10, 20, 30]));
    let mask = GrayImage::from_fn(40, 40, |x, y| {
        Luma([if (18..23).contains(&x) && (18..23).contains(&y) {
            255
        } else {
            0
        }])
    });
    let filled = telea_inpaint(&image, &mask, 5);
    let [r, g, b] = filled.get_pixel(20, 20).0;
    assert!(
        r.abs_diff(200) <= 2 && g.abs_diff(100) <= 2 && b.abs_diff(50) <= 2,
        "telea centre = {r},{g},{b}"
    );
    assert_eq!(filled.get_pixel(0, 0).0, [10, 20, 30]);
}

#[test]
fn tone_matching_undoes_a_tone_shift() {
    let original = RgbImage::from_fn(64, 64, |x, y| Rgb([(x * 3) as u8, (y * 3) as u8, 90]));
    let edited = RgbImage::from_fn(64, 64, |x, y| {
        let pixel = original.get_pixel(x, y).0;
        Rgb(pixel.map(|channel| channel.saturating_add(20)))
    });
    let mask = GrayImage::from_fn(64, 64, |x, y| {
        Luma([if (24..40).contains(&x) && (24..40).contains(&y) {
            255
        } else {
            0
        }])
    });
    let out = matched(&original, &edited, &mask);
    for (x, y) in [(32, 32), (5, 5)] {
        let (got, want) = (out.get_pixel(x, y).0, original.get_pixel(x, y).0);
        for c in 0..3 {
            assert!(
                got[c].abs_diff(want[c]) <= 2,
                "{x},{y}: {got:?} vs {want:?}"
            );
        }
    }
}

#[test]
fn alignment_warps_a_shifted_drawing_onto_the_window() {
    let seen = |width: u32, height: u32, shift: f32| -> RgbImage {
        let centre = [(width - 1) as f32 / 2.0, (height - 1) as f32 / 2.0];
        RgbImage::from_fn(width, height, |x, y| {
            let x = centre[0] + (x as f32 - centre[0]) - shift;
            let y = centre[1] + (y as f32 - centre[1]);
            let level = 128.0
                + 50.0 * (x * 0.21).sin() * (y * 0.13).cos()
                + 40.0 * ((x + 2.0 * y) * 0.07).sin()
                + 30.0 * (x * 0.05).sin() * (y * 0.31).sin();
            Rgb([level.clamp(0.0, 255.0) as u8; 3])
        })
    };
    let (w, h) = (160, 160);
    let window = seen(w, h, 0.0);
    let drawn = seen(w, h, 2.0); // content shifted 2px
    let mask = GrayImage::from_fn(w, h, |x, y| {
        Luma([if (60..100).contains(&x) && (60..100).contains(&y) {
            255
        } else {
            0
        }])
    });
    let aligned = aligned(&window, &drawn, &mask);
    assert_eq!(aligned.dimensions(), (w, h));
    let diff = |a: &RgbImage, b: &RgbImage| -> f64 {
        let (mut sum, mut n) = (0u64, 0u64);
        for (pa, pb) in a.pixels().zip(b.pixels()) {
            for c in 0..3 {
                sum += pa.0[c].abs_diff(pb.0[c]) as u64;
                n += 1;
            }
        }
        sum as f64 / n.max(1) as f64
    };
    let (before, after) = (diff(&window, &drawn), diff(&window, &aligned));
    assert!(
        after < before,
        "alignment did not reduce mismatch: {before} -> {after}"
    );
}

#[test]
fn windows_plan_and_around() {
    let regions = vec![
        Region {
            rect: Rect {
                x: 10,
                y: 10,
                width: 20,
                height: 10,
            },
            panel: None,
        },
        Region {
            rect: Rect {
                x: 300,
                y: 200,
                width: 20,
                height: 10,
            },
            panel: None,
        },
    ];
    let windows = plan(&regions, 512, 512, 512);
    assert!(windows.iter().any(|w| !w.regions.is_empty()));
    assert_eq!(
        windows.iter().map(|w| w.regions.len()).sum::<usize>(),
        regions.len()
    );
    let grown = around(
        Rect {
            x: 10,
            y: 10,
            width: 20,
            height: 10,
        },
        windows[0].rect,
    );
    assert!(grown.width >= 20 && grown.height >= 10);
}
