//! Sumi engine (library, no HTTP): ORT runtime, stage traits, page job API with
//! protocol-shaped events, and a single-owner GPU queue. See docs/ENGINE.md, docs/PROTOCOL.md.

pub mod catalog;
pub mod inpaint;
pub mod layout;
pub mod lite;
pub mod models;
pub mod ocr;
pub mod ocr_paddle;
pub mod ocr_ppocr;
pub mod order;
pub mod pipeline;
pub mod queue;
pub mod romaji;
pub mod runtime;
pub mod stages;
pub mod sysmem;
pub mod tier;

pub use pipeline::{
    Block, BlockKind, Cancel, Cancelled, ContextSource, Engine, Event, Finisher, Layer, Mid,
    PageOptions, PageResult, Patch, Prepared, Stage,
};
pub use queue::{Busy, CancelOutcome, Finish, GpuQueue};
pub use stages::{EngineConfig, MemCaps, OcrRoute, TranslateConfig};
pub use sumi_text::lang::Lang;
pub use tier::Tier;
