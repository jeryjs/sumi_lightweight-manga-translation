//! Fast local manga translation pipeline.
//!
//! Stage modules in pipeline order:
//! detect -> OCR -> translate -> glyph-mask layout -> SFX -> inpaint -> typeset.

pub mod blocks;
pub mod config;
pub mod detect;
pub mod detect_moji;
pub mod engine;
pub mod fume;
pub mod hardware;
pub mod http;
pub mod image_util;
pub mod inpaint;
pub mod layout_mask;
pub mod mask;
pub mod models;
pub mod ocr;
pub mod ocr_baberu;
pub mod ocr_paddle;
pub mod opus;
pub mod pipeline;
pub mod runtime;
pub mod server;
pub mod sfx;
pub mod shape;
pub mod spm;
pub mod translate;
pub mod typeset;
