//! Detector box type and class labels used by block grouping.

/// Speech-bubble class label.
pub const LABEL_BUBBLE: i32 = 0;
/// Text-inside-bubble class label.
pub const LABEL_TEXT_BUBBLE: i32 = 1;
/// Free-text class label.
pub const LABEL_TEXT_FREE: i32 = 2;

/// One detected box in source-image pixel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct DetBox {
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    pub label: i32,
    pub score: f32,
}

impl DetBox {
    #[inline]
    pub fn bbox(&self) -> [i32; 4] {
        [self.x1, self.y1, self.x2, self.y2]
    }
    #[inline]
    pub fn w(&self) -> i32 {
        self.x2 - self.x1
    }
    #[inline]
    pub fn h(&self) -> i32 {
        self.y2 - self.y1
    }
}
