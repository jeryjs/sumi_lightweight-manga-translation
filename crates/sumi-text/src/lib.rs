//! Model-free text helpers shared by the Sumi CLI and engine.
//!
//! - [`detect`]: detector box type and class labels consumed by block grouping.
//! - [`blocks`]: bubble association, free-text clustering and manga reading order.
//! - [`prompt`]: page-dialogue and SFX translation prompts (no HTTP).
//! - [`lang`]: script of OCR text by Unicode range and the page language vote.

pub mod blocks;
pub mod detect;
pub mod lang;
pub mod prompt;
