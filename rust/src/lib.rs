//! Fast local manga translation pipeline.
//!
//! Stage modules mirror the Python reference implementation in `../pipeline/`:
//! detect -> OCR -> translate -> glyph-mask layout -> SFX -> inpaint -> typeset.

pub mod blocks;
pub mod detect;
pub mod detect_moji;
pub mod fume;
pub mod image_util;
pub mod inpaint;
pub mod layout_mask;
pub mod mask;
pub mod ocr;
pub mod ocr_baberu;
pub mod pipeline;
pub mod runtime;
pub mod sfx;
pub mod spm;
pub mod translate;
pub mod typeset;
