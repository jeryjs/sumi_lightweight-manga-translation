//! Model-free lettering primitives shared by the Sumi CLI and engine.
//!
//! - [`image`]: minimal RGB image type used by the lettering stages.
//! - [`typeset`]: word wrap, binary-search font fit, ink colour, glyph rasterisation.
//! - [`shape`]: shape-aware fitting inside bubbles (traced interior or inscribed oval).

pub mod image;
pub mod shape;
pub mod typeset;

pub use image::RgbImage;
