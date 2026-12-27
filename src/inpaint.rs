//! Stage 4 — text removal (inpainting) with the manga fine-tuned LaMa ONNX model.
//!
//! Model: ogkalu/lama-manga-onnx-dynamic — arbitrary H/W (padded to multiples of 8 with
//! reflect padding, like the reference), RGB float 0..1, mask 0/1.

use std::path::PathBuf;

use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;

use crate::image_util::RgbImage;
use crate::runtime::{self, Device, DevicePref, Stage, oe};

pub fn default_model() -> PathBuf {
    runtime::project_root()
        .join("models")
        .join("inpaint-lama")
        .join("lama-manga-dynamic.onnx")
}

/// numpy `np.pad(..., mode="reflect")` index mapping (mirror without repeating the edge).
fn reflect_index(i: isize, n: usize) -> usize {
    let n = n as isize;
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut m = i.rem_euclid(period);
    if m >= n {
        m = period - m;
    }
    m as usize
}

pub struct LaMaInpaint {
    session: Session,
    pub device: Device,
}

impl LaMaInpaint {
    pub fn new(pref: DevicePref) -> Result<Self> {
        let loaded = runtime::make_session(default_model(), Stage::Inpaint, pref, 4)?;
        Ok(Self {
            session: loaded.session,
            device: loaded.device,
        })
    }

    /// `img`: RGB uint8; `mask`: `h*w` bytes, nonzero = erase. Returns the clean page.
    pub fn inpaint(&mut self, img: &RgbImage, mask: &[u8]) -> Result<RgbImage> {
        let (h, w) = (img.h, img.w);
        if mask.len() != h * w {
            anyhow::bail!("mask size {} != image size {w}x{h}", mask.len());
        }
        let ph = (8 - h % 8) % 8;
        let pw = (8 - w % 8) % 8;
        let (hp, wp) = (h + ph, w + pw);

        // padded NCHW image /255 and mask (mask>0)
        let plane = hp * wp;
        let mut x = vec![0f32; 3 * plane];
        let mut m = vec![0f32; plane];
        for y in 0..hp {
            let sy = reflect_index(y as isize, h);
            for xx in 0..wp {
                let sx = reflect_index(xx as isize, w);
                let si = (sy * w + sx) * 3;
                let di = y * wp + xx;
                x[di] = img.data[si] as f32 / 255.0;
                x[plane + di] = img.data[si + 1] as f32 / 255.0;
                x[2 * plane + di] = img.data[si + 2] as f32 / 255.0;
                if mask[sy * w + sx] != 0 {
                    m[di] = 1.0;
                }
            }
        }
        let img_t = Tensor::from_array((vec![1usize, 3, hp, wp], x)).map_err(oe)?;
        let mask_t = Tensor::from_array((vec![1usize, 1, hp, wp], m)).map_err(oe)?;
        let outputs = self
            .session
            .run(ort::inputs!["image" => img_t, "mask" => mask_t])
            .map_err(oe)?;
        let (_, out) = outputs[0].try_extract_tensor::<f32>().map_err(oe)?;

        let mut data = vec![0u8; h * w * 3];
        for y in 0..h {
            for xx in 0..w {
                let si = y * wp + xx;
                let di = (y * w + xx) * 3;
                for c in 0..3 {
                    let v = out[c * plane + si] * 255.0;
                    data[di + c] = v.clamp(0.0, 255.0).round() as u8;
                }
            }
        }
        Ok(RgbImage { w, h, data })
    }
}

#[cfg(test)]
mod tests {
    use super::reflect_index;

    #[test]
    fn reflect_padding_matches_numpy() {
        // np.pad([a,b,c], (0, 1), "reflect") -> [a,b,c,b]
        assert_eq!(reflect_index(3, 3), 1);
        assert_eq!(reflect_index(-1, 3), 1);
        assert_eq!(reflect_index(-2, 3), 2);
        assert_eq!(reflect_index(4, 3), 0);
    }
}
