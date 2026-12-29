//! Pure-Rust parts of Koharu, vendored verbatim (plus a mechanical patch) for
//! Sumi's ONNX Runtime engine: layout post-processing, leptonica ports and the
//! inpaint fill tiers / window planner.
//!
//! The pristine upstream files live in `upstream/`, pinned by `KOHARU_COMMIT`;
//! `patches/koharu.patch` holds the mechanical changes (visibility, module and
//! crate paths) applied to the copies under `src/`. `scripts/sync-koharu.py`
//! refreshes both from a Koharu commit. Glue that replaces torch-dependent
//! code (the pure-Rust RF-DETR post-processor) lives in normal `src/` modules.

pub mod koharu_layout_highres;
pub mod koharu_leptonica;
pub mod raster;
mod rect;
mod stages;

pub use rect::Rect;
pub use stages::inpaint;
pub use stages::inpaint::{
    Fill, FlatPage, FlatPlace, Region, Verdict, Window, aligned, around, matched, plan,
    telea_inpaint,
};
