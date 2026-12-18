//! Pictures resized as Pillow resizes them (`Image.resize`, which `diffusers` uses for its pipelines' pictures and
//! `torchvision`'s antialiased resize copies): separable, each output pixel the weighted mean of the source pixels
//! under a filter stretched by the reduction (so a reduction averages, an enlargement interpolates), the rows first
//! and then the columns, each pass rounded to bytes.

/// A resizing filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    /// Pillow's `LANCZOS`: `sinc(x) sinc(x / 3)`, 3 pixels a side.
    Lanczos,
    /// Pillow's `BICUBIC`: Keys' cubic with a = -0.5, 2 pixels a side.
    Bicubic,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Lanczos => 3.0,
            Filter::Bicubic => 2.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Filter::Lanczos => {
                let sinc = |x: f64| if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                if x.abs() < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 }
            }
            Filter::Bicubic => {
                let (a, x) = (-0.5, x.abs());
                if x < 1.0 {
                    ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * a
                } else {
                    0.0
                }
            }
        }
    }

    /// For each output place along a side, its first source place and the weights of the places from it.
    fn taps(self, from: usize, to: usize) -> Vec<(usize, Vec<f64>)> {
        let scale = from as f64 / to as f64;
        let stretch = scale.max(1.0);
        let support = self.support() * stretch;
        (0..to)
            .map(|o| {
                let centre = (o as f64 + 0.5) * scale;
                // (Pillow truncates toward zero, then keeps inside the picture.)
                let first = ((centre - support + 0.5) as i64).max(0) as usize;
                let end = ((centre + support + 0.5) as i64).min(from as i64) as usize;
                let mut weights: Vec<f64> = (first..end).map(|x| self.weight((x as f64 - centre + 0.5) / stretch)).collect();
                let total: f64 = weights.iter().sum();
                if total != 0.0 {
                    weights.iter_mut().for_each(|w| *w /= total);
                }
                (first, weights)
            })
            .collect()
    }
}

/// An 8-bit picture of `channels` numbers a pixel (`height` x `width`, row after row) resized to `to_h` x `to_w`.
pub fn resize(pixels: &[u8], height: u32, width: u32, channels: u32, to_h: u32, to_w: u32, filter: Filter) -> Vec<u8> {
    let (h, w, c) = (height as usize, width as usize, channels as usize);
    assert_eq!(pixels.len(), h * w * c, "the picture is {height} x {width} pixels of {channels}");
    let byte = |v: f64| v.round().clamp(0.0, 255.0) as u8;
    // Along the rows, unless the width stays.
    let (wide, tw) = if to_w as usize == w {
        (pixels.to_vec(), w)
    } else {
        let taps = filter.taps(w, to_w as usize);
        let mut out = vec![0u8; h * to_w as usize * c];
        for y in 0..h {
            for (x, (first, weights)) in taps.iter().enumerate() {
                for ch in 0..c {
                    let v: f64 = weights.iter().enumerate().map(|(i, k)| k * pixels[(y * w + first + i) * c + ch] as f64).sum();
                    out[(y * to_w as usize + x) * c + ch] = byte(v);
                }
            }
        }
        (out, to_w as usize)
    };
    if to_h as usize == h {
        return wide;
    }
    let taps = filter.taps(h, to_h as usize);
    let mut out = vec![0u8; to_h as usize * tw * c];
    for (y, (first, weights)) in taps.iter().enumerate() {
        for x in 0..tw {
            for ch in 0..c {
                let v: f64 = weights.iter().enumerate().map(|(i, k)| k * wide[((first + i) * tw + x) * c + ch] as f64).sum();
                out[(y * tw + x) * c + ch] = byte(v);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_picture_stays_flat_and_a_halving_averages() {
        let flat = vec![90u8; 7 * 5 * 3];
        assert!(resize(&flat, 7, 5, 3, 12, 9, Filter::Lanczos).iter().all(|v| *v == 90));
        assert!(resize(&flat, 7, 5, 3, 3, 2, Filter::Bicubic).iter().all(|v| *v == 90));
        // Columns of 0 and 200 in turn, halved: each output pixel's filter covers both evenly.
        let stripes: Vec<u8> = (0..8 * 8).map(|i| if i % 2 == 0 { 0 } else { 200 }).collect();
        let half = resize(&stripes, 8, 8, 1, 8, 4, Filter::Bicubic);
        assert!(half[1..3].iter().all(|v| (*v as i32 - 100).abs() <= 2), "{half:?}");
    }
}
