//! Image encoding for patches/results (WebP via libwebp, JPEG/PNG via `image`) and a tiny
//! std base64 encoder (no extra dependency).

use anyhow::{Result, anyhow, bail};
use image::{ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder, codecs::png::PngEncoder};

pub fn encode_image(img: &RgbImage, format: &str, quality: u32) -> Result<Vec<u8>> {
    match format {
        "webp" => encode_webp(img, quality),
        "jpeg" => {
            let mut out = Vec::new();
            let q = quality.clamp(1, 100) as u8;
            JpegEncoder::new_with_quality(&mut out, q)
                .encode_image(img)
                .map_err(|e| anyhow!("jpeg encode: {e}"))?;
            Ok(out)
        }
        "png" => {
            let mut out = Vec::new();
            PngEncoder::new(&mut out)
                .write_image(
                    img.as_raw(),
                    img.width(),
                    img.height(),
                    image::ExtendedColorType::Rgb8,
                )
                .map_err(|e| anyhow!("png encode: {e}"))?;
            Ok(out)
        }
        f => bail!("unsupported format {f}"),
    }
}

/// Lossy WebP with libwebp's RGB encoder (quality 1..100).
pub fn encode_webp(img: &RgbImage, quality: u32) -> Result<Vec<u8>> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    if w <= 0 || h <= 0 || w > 16383 || h > 16383 {
        bail!("image dimensions {w}x{h} not encodable as WebP");
    }
    let stride = w * 3;
    let mut out: *mut u8 = std::ptr::null_mut();
    let n = unsafe {
        libwebp_sys::WebPEncodeRGB(
            img.as_raw().as_ptr(),
            w,
            h,
            stride,
            quality.clamp(1, 100) as f32,
            &mut out,
        )
    };
    if n == 0 || out.is_null() {
        bail!("libwebp encode failed ({w}x{h})");
    }
    let bytes = unsafe { std::slice::from_raw_parts(out, n) }.to_vec();
    unsafe { libwebp_sys::WebPFree(out as *mut std::ffi::c_void) };
    Ok(bytes)
}

/// Standard base64 with padding.
pub fn base64_encode(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Draw block outlines into the result for `debug_boxes` (3 px magenta, like the mock/protocol).
pub fn draw_boxes(img: &mut RgbImage, rects: &[[i32; 4]], thickness: i32) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let color = image::Rgb([255, 0, 255]);
    for r in rects {
        let [x, y, rw, rh] = *r;
        let (x0, y0) = (x.max(0), y.max(0));
        let (x1, y1) = ((x + rw - 1).min(w - 1), (y + rh - 1).min(h - 1));
        if x1 < x0 || y1 < y0 {
            continue;
        }
        for t in 0..thickness {
            for xx in (x0 + t).max(x0)..=(x1 - t).max(x0) {
                if xx >= 0 && xx < w {
                    for yy in [y0 + t, y1 - t] {
                        if yy >= 0 && yy < h {
                            img.put_pixel(xx as u32, yy as u32, color);
                        }
                    }
                }
            }
            for yy in (y0 + t).max(y0)..=(y1 - t).max(y0) {
                if yy >= 0 && yy < h {
                    for xx in [x0 + t, x1 - t] {
                        if xx >= 0 && xx < w {
                            img.put_pixel(xx as u32, yy as u32, color);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn webp_roundtrip_lossy() {
        let mut img = RgbImage::from_pixel(64, 48, image::Rgb([200, 120, 30]));
        for y in 10..30 {
            img.put_pixel(20, y, image::Rgb([0, 0, 0]));
        }
        let out = encode_webp(&img, 95).unwrap();
        assert_eq!(&out[0..4], b"RIFF");
        assert_eq!(&out[8..12], b"WEBP");
        let dec = image::load_from_memory(&out).unwrap().to_rgb8();
        assert_eq!((dec.width(), dec.height()), (64, 48));
    }

    #[test]
    fn jpeg_and_png_encode() {
        let img = RgbImage::from_pixel(32, 24, image::Rgb([10, 20, 30]));
        let j = encode_image(&img, "jpeg", 90).unwrap();
        assert_eq!(j[0..3], [0xff, 0xd8, 0xff]);
        assert_eq!(
            image::load_from_memory(&j).unwrap().to_rgb8().dimensions(),
            (32, 24)
        );
        let p = encode_image(&img, "png", 90).unwrap();
        assert_eq!(&p[0..4], b"\x89PNG");
        assert_eq!(
            image::load_from_memory(&p).unwrap().to_rgb8().dimensions(),
            (32, 24)
        );
    }
}
