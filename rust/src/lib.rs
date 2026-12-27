//! Fast local manga translation pipeline.
//!
//! Stage modules mirror the Python reference implementation in `../pipeline/`:
//! detect -> OCR -> translate -> glyph-mask layout -> SFX -> inpaint -> typeset.

pub mod runtime;
