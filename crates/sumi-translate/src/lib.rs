//! Sumi translation backends: Fume (JP->EN, ONNX), Opus-MT (ZH->EN, ONNX) and any
//! OpenAI-compatible endpoint. Takes explicit settings; never reads an application config file.

pub mod fume;
pub mod opus;
pub mod spm;
pub mod translate;

pub use translate::{OpenAiSettings, TranslateSettings, Translator, make_translator};
