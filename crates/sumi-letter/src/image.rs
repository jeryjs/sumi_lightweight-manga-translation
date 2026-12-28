//! Minimal RGB image type and the operations the lettering stages need.
//!
//! The CLI's `image_util` re-exports [`RgbImage`] and keeps the model-preprocessing helpers
//! (Pillow-exact resize, grayscale PNG saving) that are not part of lettering.

use std::path::Path;

use anyhow::{Context, Result};
use image::{ImageBuffer, Rgb};

#[derive(Clone, Debug)]
pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    /// RGB8, row-major, `w * h * 3` bytes.
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), w * h * 3, "invalid RGB buffer size");
        Self { w, h, data }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let img = image::open(path)
            .with_context(|| format!("opening image {}", path.display()))?
            .to_rgb8();
        Ok(Self {
            w: img.width() as usize,
            h: img.height() as usize,
            data: img.into_raw(),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let buf =
            ImageBuffer::<Rgb<u8>, _>::from_raw(self.w as u32, self.h as u32, self.data.clone())
                .context("invalid RGB buffer")?;
        buf.save(path)
            .with_context(|| format!("saving image {}", path.display()))
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        self.save(path)
    }

    /// Decode an encoded image (JPEG/PNG/WebP...) from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let img = image::load_from_memory(bytes)
            .context("decoding image")?
            .to_rgb8();
        Ok(Self {
            w: img.width() as usize,
            h: img.height() as usize,
            data: img.into_raw(),
        })
    }

    /// Encode as PNG into memory.
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        let mut out = std::io::Cursor::new(Vec::new());
        image::write_buffer_with_format(
            &mut out,
            &self.data,
            self.w as u32,
            self.h as u32,
            image::ExtendedColorType::Rgb8,
            image::ImageFormat::Png,
        )
        .context("encoding PNG")?;
        Ok(out.into_inner())
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.w + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    /// Crop to `[x1, x2) x [y1, y2)` with Pillow semantics: coordinates are clamped to the image.
    pub fn crop(&self, x1: i32, y1: i32, x2: i32, y2: i32) -> RgbImage {
        let cx1 = x1.clamp(0, self.w as i32) as usize;
        let cy1 = y1.clamp(0, self.h as i32) as usize;
        let cx2 = x2.clamp(0, self.w as i32) as usize;
        let cy2 = y2.clamp(0, self.h as i32) as usize;
        if cx2 <= cx1 || cy2 <= cy1 {
            return RgbImage {
                w: 0,
                h: 0,
                data: Vec::new(),
            };
        }
        let cw = cx2 - cx1;
        let ch = cy2 - cy1;
        let mut data = Vec::with_capacity(cw * ch * 3);
        for y in cy1..cy2 {
            let start = (y * self.w + cx1) * 3;
            data.extend_from_slice(&self.data[start..start + cw * 3]);
        }
        RgbImage { w: cw, h: ch, data }
    }

    /// Pillow's `convert("L")`: `(R*19595 + G*38470 + B*7471 + 0x8000) >> 16` per pixel.
    #[inline]
    pub fn luma(r: u8, g: u8, b: u8) -> u8 {
        ((r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16) as u8
    }

    /// Grayscale copy via Pillow's `convert("L")` formula.
    pub fn to_gray(&self) -> Vec<u8> {
        self.data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| Self::luma(p[0], p[1], p[2]))
            .collect()
    }

    /// Mean and population std of the luma (Pillow `convert("L")` values) inside
    /// `[x1, x2) x [y1, y2)`.
    pub fn luma_stats(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> (f32, f32) {
        let x2 = x2.min(self.w);
        let y2 = y2.min(self.h);
        if x1 >= x2 || y1 >= y2 {
            return (255.0, 0.0);
        }
        let mut sum = 0.0f64;
        let mut sum2 = 0.0f64;
        let mut n = 0u64;
        for y in y1..y2 {
            for x in x1..x2 {
                let p = self.pixel(x, y);
                let l = Self::luma(p[0], p[1], p[2]) as f64;
                sum += l;
                sum2 += l * l;
                n += 1;
            }
        }
        let mean = sum / n as f64;
        let var = (sum2 / n as f64 - mean * mean).max(0.0);
        (mean as f32, var.sqrt() as f32)
    }
}
