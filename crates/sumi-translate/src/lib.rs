//! Sumi translation backends: Fume (JP->EN, ONNX), Opus-MT (ZH->EN, ONNX) and any
//! OpenAI-compatible endpoint. Takes explicit settings; never reads an application config file.

pub mod fume;
pub mod opus;
pub mod profile;
pub mod spm;
pub mod translate;

pub use profile::{Probe, Routes, Target};
pub use translate::ROUTED;
pub use translate::{
    OpenAiCompat, OpenAiSettings, Router, Slot, TranslateSettings, Translator, primary, reachable,
    slot,
};
