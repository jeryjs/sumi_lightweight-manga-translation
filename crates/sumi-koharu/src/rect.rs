//! A pixel rectangle, matching `koharu_scene::Rect` (koharu @3983cf81,
//! `crates/koharu-scene/src/values.rs`, MIT OR Apache-2.0), the only scene
//! type the vendored inpaint files use.

/// A pixel rectangle, for pixel writes and reads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}
