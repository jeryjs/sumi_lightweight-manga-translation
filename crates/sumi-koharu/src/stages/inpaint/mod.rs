//! Glue mirroring the module path of `koharu-pipeline`'s `stages::inpaint`
//! module: the vendored pure files plus the two page-pixel helpers they use.

mod align;
mod flat;
mod telea;
mod tone;
mod windows;

use image::GrayImage;

use crate::Rect;

pub use self::{
    align::aligned,
    flat::{Fill, Page as FlatPage, Place as FlatPlace, Verdict},
    telea::inpaint as telea_inpaint,
    tone::matched,
    windows::{Region, Window, around, plan},
};

/// The page pixels `mask`, over `rect`, sets.
///
/// Copied verbatim from `koharu-pipeline` `src/stages/inpaint/mod.rs` (koharu
/// @3983cf81, MIT OR Apache-2.0).
fn masked(rect: Rect, mask: &GrayImage) -> impl Iterator<Item = (u32, u32)> + '_ {
    let (x0, y0) = (rect.x as u32, rect.y as u32);
    mask.enumerate_pixels()
        .filter(|(_, _, pixel)| pixel.0[0] != 0)
        .map(move |(x, y, _)| (x0 + x, y0 + y))
}

/// Whether the page pixel at `x`, `y` is in `rect`.
///
/// Copied verbatim from `koharu-pipeline` `src/stages/inpaint/mod.rs` (koharu
/// @3983cf81, MIT OR Apache-2.0).
fn inside(rect: Rect, x: u32, y: u32) -> bool {
    let (x, y) = (i64::from(x), i64::from(y));
    (i64::from(rect.x)..i64::from(rect.x) + i64::from(rect.width)).contains(&x)
        && (i64::from(rect.y)..i64::from(rect.y) + i64::from(rect.height)).contains(&y)
}
