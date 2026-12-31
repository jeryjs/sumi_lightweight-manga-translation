//! Sumi translation backends: Fume (JP->EN, ONNX), Opus-MT (ZH->EN, ONNX) and any
//! OpenAI-compatible endpoint. Takes explicit settings; never reads an application config file.

pub mod caps;
pub mod fume;
pub mod opus;
pub mod profile;
pub mod spm;
pub mod translate;

pub use caps::{CapSource, Known, Negotiated, ReasoningPref, TranslatorCaps, VisionPref};
pub use profile::{Probe, Routes, Target};
pub use sumi_text::prompt::MAX_INSTRUCTIONS;
pub use translate::ROUTED;
pub use translate::{
    NegotiationSink, OpenAiCompat, OpenAiSettings, PageExtras, Router, Slot, TranslateSettings,
    Translator, data_uri, primary, reachable, slot,
};
