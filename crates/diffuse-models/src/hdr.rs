//! HDR video as the makers' ACEScct pipeline makes it (`ltx-core`'s `hdr.py`, `color/primaries.py`, `color/hlg.py`,
//! `color/yuv.py`; `ltx-pipelines`' `media_io`): an SDR picture into ACEScct, the model's working space; ACEScct
//! out to scene-linear light, an EXR frame of it, and a frame of the BT.2020 HLG master (10-bit 4:2:0 YUV).
//!
//! The matrices are the ones the makers take from `colour-science` (Bradford adaptation), as float32.

// (The constants are written as the makers' code printed them, more digits than a float32 holds.)
#![allow(clippy::excessive_precision)]

use anyhow::{Context, Result, ensure};
use std::io::Write;

/// ACEScct (S-2016-001): linear ACEScg `[0, 8)` to codes `[0, 1]`.
const A_LIN: f32 = 10.540_237_741_654_5;
const B_LIN: f32 = 0.072_905_534_195_835_5;
const X_BREAK: f32 = 0.007_812_5;
const Y_BREAK: f32 = 0.155_251_141_552_511;
const LOG_M: f32 = 17.52;
const LOG_B: f32 = 9.72;

/// Linear Rec.709 to ACEScg (AP1), and back.
const REC709_TO_AP1: [[f32; 3]; 3] = [
    [0.613_097_429_275_512_7, 0.339_523_166_418_075_56, 0.047_379_452_735_185_62],
    [0.070_193_722_844_123_84, 0.916_353_881_359_100_3, 0.013_452_397_659_420_967],
    [0.020_615_592_598_915_1, 0.109_569_765_627_384_19, 0.869_814_634_323_120_1],
];
const AP1_TO_REC709: [[f32; 3]; 3] = [
    [1.705_050_945_281_982_4, -0.621_792_137_622_833_3, -0.083_258_874_714_374_54],
    [-0.130_256_414_413_452_15, 1.140_804_767_608_642_6, -0.010_548_318_736_255_169],
    [-0.024_003_356_695_175_17, -0.128_968_968_987_464_9, 1.152_972_340_583_801_3],
];
/// Linear Rec.709 to Rec.2020, for the HLG master.
const REC709_TO_2020: [[f32; 3]; 3] = [
    [0.627_403_914_928_436_3, 0.329_283_028_841_018_7, 0.043_313_067_406_415_94],
    [0.069_097_287_952_899_93, 0.919_540_405_273_437_5, 0.011_362_315_155_565_739],
    [0.016_391_439_363_360_405, 0.088_013_306_260_108_95, 0.895_595_252_513_885_5],
];
/// BT.2020 (non-constant luminance) RGB to Y, Cb, Cr.
const RGB_TO_YCBCR_2020: [[f32; 3]; 3] = [
    [0.262_699_991_464_614_87, 0.677_999_973_297_119_1, 0.059_300_001_710_653_305],
    [-0.139_630_064_368_247_99, -0.360_369_950_532_913_2, 0.5],
    [0.5, -0.459_785_699_844_360_35, -0.040_214_296_430_349_35],
];
/// HLG (ARIB STD-B67): the OETF's constants; the linear light diffuse white goes to (the inverse OETF of 0.75) and
/// how fast highlights above it roll toward 1 (`white / (1 - white)`), as `HlgGpuConverter.create` makes them.
const HLG_A: f32 = 0.178_832_77;
const HLG_B: f32 = 0.284_668_92;
const HLG_C: f32 = 0.559_910_73;
const HLG_WHITE: f32 = 0.264_962_560_421_007_24;
const HLG_ROLL: f32 = 0.360_474_917_539_941_65;

fn times(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

/// The sRGB EOTF (IEC 61966-2-1): an encoded value `[0, 1]` to display-linear light.
pub fn srgb_eotf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

/// Its inverse: display-linear light, held to `[0, 1]`, to an encoded value.
pub fn srgb_oetf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

/// Linear ACEScg to ACEScct codes, held to `[0, 1]`.
pub fn acescct(x: f32) -> f32 {
    let x = x.max(0.0);
    let v = if x > X_BREAK { ((x.max(1e-12)).log2() + LOG_B) / LOG_M } else { A_LIN * x + B_LIN };
    v.clamp(0.0, 1.0)
}

/// ACEScct codes (held to `[0, 1]`) to linear ACEScg.
pub fn acescct_inverse(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c > Y_BREAK { (c * LOG_M - LOG_B).exp2() } else { (c - B_LIN) / A_LIN }
}

/// What an SDR source's values are (`--input-colorspace`): display-referred sRGB (`srgb_gamma`: the EOTF first,
/// the makers' advice for ordinary files) or Rec.709 values already linear (`srgb`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    SrgbGamma,
    SrgbLinear,
}

/// A source's pixel (bytes) in ACEScct, as the makers' `srgb_to_acescct` makes it: `/ 255`, the EOTF if
/// display-referred, Rec.709 to AP1, ACEScct.
pub fn working(source: Source, rgb: [u8; 3]) -> [f32; 3] {
    let v = rgb.map(|b| (b as f32 / 255.0).clamp(0.0, 1.0));
    let v = if source == Source::SrgbGamma { v.map(srgb_eotf) } else { v };
    times(&REC709_TO_AP1, v).map(|x| acescct(x.max(0.0)))
}

/// Frames of RGB bytes to ACEScct floats (`working` of each pixel: the matrix mixes the channels, so no table of
/// each channel's bytes would do), on the machine's threads.
pub fn working_frames(source: Source, rgb: &[u8]) -> Vec<f32> {
    let mut out = vec![0f32; rgb.len()];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = (rgb.len() / 3).div_ceil(threads).max(1) * 3;
    std::thread::scope(|scope| {
        for (to, from) in out.chunks_mut(per).zip(rgb.chunks(per)) {
            scope.spawn(move || {
                for (o, p) in to.as_chunks_mut::<3>().0.iter_mut().zip(from.as_chunks::<3>().0) {
                    *o = working(source, *p);
                }
            });
        }
    });
    out
}

/// What RGB floats are. The model sees display values (`Srgb`), or ACEScct codes with a LoRA trained on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// Display values of Rec.709, sRGB's curve, from 0 to 1.
    Srgb,
    /// Scene-linear light in Rec.709.
    Rec709,
    /// Scene-linear light in ACEScg.
    Acescg,
    /// ACEScct codes, from 0 to 1.
    Acescct,
}

impl Space {
    /// RGB floats of this space in another, on the machine's threads; the same floats when it is the same space.
    /// What has no code from 0 to 1 in display values or ACEScct is held to the nearest that has.
    pub fn to(self, other: Space, rgb: &[f32]) -> Vec<f32> {
        if self == other {
            return rgb.to_vec();
        }
        let (rec709, ap1) = ([Space::Srgb, Space::Rec709], [Space::Acescg, Space::Acescct]);
        let convert = move |v: [f32; 3]| {
            let light = match self {
                Space::Srgb => v.map(srgb_eotf),
                Space::Acescct => v.map(acescct_inverse),
                Space::Rec709 | Space::Acescg => v,
            };
            let light = if rec709.contains(&self) && ap1.contains(&other) {
                times(&REC709_TO_AP1, light)
            } else if ap1.contains(&self) && rec709.contains(&other) {
                times(&AP1_TO_REC709, light)
            } else {
                light
            };
            match other {
                Space::Srgb => light.map(srgb_oetf),
                Space::Acescct => light.map(acescct),
                Space::Rec709 | Space::Acescg => light,
            }
        };
        let mut out = vec![0f32; rgb.len()];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let per = (rgb.len() / 3).div_ceil(threads).max(1) * 3;
        std::thread::scope(|scope| {
            for (to, from) in out.chunks_mut(per).zip(rgb.chunks(per)) {
                scope.spawn(move || {
                    for (o, p) in to.as_chunks_mut::<3>().0.iter_mut().zip(from.as_chunks::<3>().0) {
                        *o = convert(*p);
                    }
                });
            }
        });
        out
    }
}

/// What the EXR frames hold (`--exr-colorspace`): scene-linear ACEScg (the makers' default), ACEScct codes, or
/// scene-linear Rec.709.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exr {
    Acescg,
    Acescct,
    SrgbLinear,
}

impl Exr {
    /// The EXR's `colorSpace` tag and chromaticities (red, green, blue, white x and y), as the makers tag them.
    fn tags(self) -> (&'static str, [f32; 8]) {
        const AP1: [f32; 8] = [0.713, 0.293, 0.165, 0.83, 0.128, 0.044, 0.32168, 0.33767];
        const REC709: [f32; 8] = [0.64, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329];
        match self {
            Exr::Acescg => ("ACEScg", AP1),
            Exr::Acescct => ("ACEScct", AP1),
            Exr::SrgbLinear => ("sRGB", REC709),
        }
    }

    /// The folder's name beside the master, as the makers name it (`<stem>_<label>_exr`).
    pub fn label(self) -> &'static str {
        match self {
            Exr::Acescg => "acescg",
            Exr::Acescct => "acescct",
            Exr::SrgbLinear => "srgb_linear",
        }
    }

    /// An ACEScct pixel in this space: the codes themselves, or decompressed (held to 0 and more) in AP1 or Rec.709
    /// (`to_hdr_linear`).
    pub fn pixel(self, c: [f32; 3]) -> [f32; 3] {
        match self {
            Exr::Acescct => c,
            Exr::Acescg => c.map(|v| acescct_inverse(v).max(0.0)),
            Exr::SrgbLinear => times(&AP1_TO_REC709, c.map(|v| acescct_inverse(v).max(0.0))).map(|v| v.max(0.0)),
        }
    }
}

/// The HLG OETF of scene-linear light, held to `[0, 1]`.
fn hlg(x: f32) -> f32 {
    let v = if x <= 1.0 / 12.0 { (3.0 * x).max(0.0).sqrt() } else { HLG_A * (12.0 * x - HLG_B).max(1e-12).ln() + HLG_C };
    v.clamp(0.0, 1.0)
}

/// A frame of ACEScct codes (`height x width x 3`) as the HLG master's 10-bit 4:2:0 planes (Y, then Cb and Cr at
/// half the size), as the makers' `HlgChunkProcessor` makes them: to linear Rec.709 (held to 0 and more), to
/// Rec.2020 (held again), diffuse white to `HLG_WHITE` and highlights rolled toward 1, the OETF, BT.2020 Y'CbCr, the
/// chroma averaged over 2 x 2 pixels, limited-range codes rounded.
pub fn hlg_planes(codes: &[f32], width: usize, height: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    assert!(width.is_multiple_of(2) && height.is_multiple_of(2), "4:2:0 takes even sides");
    let mut y = vec![0u16; width * height];
    let mut uv = vec![[0f32; 2]; width * height];
    for (i, p) in codes.as_chunks::<3>().0.iter().enumerate() {
        let rec709 = Exr::SrgbLinear.pixel(*p);
        let rec2020 = times(&REC709_TO_2020, rec709).map(|v| if v.is_nan() { 0.0 } else { v.max(0.0) });
        let x = rec2020.map(|l| if l <= 1.0 { l * HLG_WHITE } else { 1.0 - (1.0 - HLG_WHITE) * (-HLG_ROLL * (l - 1.0)).exp() });
        let [luma, cb, cr] = times(&RGB_TO_YCBCR_2020, x.map(hlg));
        y[i] = (luma * 219.0 * 4.0 + 16.0 * 4.0).round_ties_even().clamp(0.0, 1023.0) as u16;
        uv[i] = [cb, cr];
    }
    let (w2, h2) = (width / 2, height / 2);
    let (mut u, mut v) = (vec![0u16; w2 * h2], vec![0u16; w2 * h2]);
    for j in 0..h2 {
        for i in 0..w2 {
            let at = |dy: usize, dx: usize| uv[(2 * j + dy) * width + 2 * i + dx];
            let (a, b, c, d) = (at(0, 0), at(0, 1), at(1, 0), at(1, 1));
            let code = |k: usize| (((a[k] + b[k] + c[k] + d[k]) / 4.0) * 224.0 * 4.0 + 128.0 * 4.0).round_ties_even().clamp(0.0, 1023.0) as u16;
            u[j * w2 + i] = code(0);
            v[j * w2 + i] = code(1);
        }
    }
    (y, u, v)
}

/// Writes one EXR frame (`height x width x 3` floats, R G B) in `space`: scanlines in blocks of 16 compressed with
/// ZIP, half floats (as the makers write) or full floats, tagged with the space's chromaticities and `colorSpace`.
/// Through a temporary file and a rename, so a frame is whole or absent.
pub fn write_exr(path: &std::path::Path, pixels: &[f32], width: usize, height: usize, space: Exr, half: bool) -> Result<()> {
    ensure!(pixels.len() == width * height * 3, "{width} x {height} pixels of three channels");
    let (tag, chroma) = space.tags();
    let mut header = Vec::new();
    let mut attribute = |name: &str, kind: &str, value: &[u8]| {
        header.extend(name.as_bytes());
        header.push(0);
        header.extend(kind.as_bytes());
        header.push(0);
        header.extend((value.len() as u32).to_le_bytes());
        header.extend(value);
    };
    // The channels in the order EXR keeps them (by name): B, G, R; pixel type 1 is half, 2 float.
    let pixel_type: u32 = if half { 1 } else { 2 };
    let mut channels = Vec::new();
    for name in ["B", "G", "R"] {
        channels.extend(name.as_bytes());
        channels.push(0);
        channels.extend(pixel_type.to_le_bytes());
        channels.extend([0u8, 0, 0, 0]);
        channels.extend(1i32.to_le_bytes());
        channels.extend(1i32.to_le_bytes());
    }
    channels.push(0);
    attribute("channels", "chlist", &channels);
    attribute("chromaticities", "chromaticities", &chroma.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    attribute("colorSpace", "string", tag.as_bytes());
    // ZIP: 16 scanlines a block.
    attribute("compression", "compression", &[3]);
    let window: Vec<u8> = [0i32, 0, width as i32 - 1, height as i32 - 1].iter().flat_map(|v| v.to_le_bytes()).collect();
    attribute("dataWindow", "box2i", &window);
    attribute("displayWindow", "box2i", &window);
    attribute("lineOrder", "lineOrder", &[0]);
    attribute("pixelAspectRatio", "float", &1f32.to_le_bytes());
    attribute("screenWindowCenter", "v2f", &[0u8; 8]);
    attribute("screenWindowWidth", "float", &1f32.to_le_bytes());
    header.push(0);

    let blocks = height.div_ceil(16);
    let mut chunks = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let rows = 16.min(height - 16 * b);
        let mut raw = Vec::with_capacity(rows * width * 3 * if half { 2 } else { 4 });
        for y in 16 * b..16 * b + rows {
            for c in [2, 1, 0] {
                for x in 0..width {
                    let v = pixels[(y * width + x) * 3 + c];
                    if half {
                        raw.extend(half::f16::from_f32(v).to_le_bytes());
                    } else {
                        raw.extend(v.to_le_bytes());
                    }
                }
            }
        }
        // The ZIP predictor: the bytes of even places then odd ones, each the difference from the one before.
        let n = raw.len();
        let mut t: Vec<u8> = Vec::with_capacity(n);
        t.extend(raw.iter().step_by(2));
        t.extend(raw.iter().skip(1).step_by(2));
        for i in (1..n).rev() {
            t[i] = t[i].wrapping_sub(t[i - 1]).wrapping_add(128);
        }
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&t, 4);
        let data = if packed.len() < n { packed } else { raw };
        let mut chunk = Vec::with_capacity(8 + data.len());
        chunk.extend(((16 * b) as i32).to_le_bytes());
        chunk.extend((data.len() as i32).to_le_bytes());
        chunk.extend(data);
        chunks.push(chunk);
    }
    let mut out = Vec::new();
    out.extend(20000630u32.to_le_bytes());
    out.extend(2u32.to_le_bytes());
    out.extend(&header);
    let mut offset = (out.len() + 8 * blocks) as u64;
    for chunk in &chunks {
        out.extend(offset.to_le_bytes());
        offset += chunk.len() as u64;
    }
    for chunk in &chunks {
        out.extend(chunk);
    }
    let partial = path.with_extension("exr.partial");
    let mut file = std::fs::File::create(&partial).with_context(|| format!("writing {}", partial.display()))?;
    file.write_all(&out)?;
    file.sync_all().ok();
    drop(file);
    std::fs::rename(&partial, path).with_context(|| format!("renaming {} to {}", partial.display(), path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acescct_goes_both_ways_and_meets_its_published_points() {
        // S-2016-001: 0.18 is code 0.4135884; 1.0 is 0.5547945; the break at 0.0078125 is 0.1552511.
        assert!((acescct(0.18) - 0.413_588_4).abs() < 1e-6);
        assert!((acescct(1.0) - 0.554_794_5).abs() < 1e-6);
        assert!((acescct(X_BREAK) - Y_BREAK).abs() < 1e-6);
        for x in [0.0, 0.001, 0.0078125, 0.18, 1.0, 16.0, 200.0] {
            let back = acescct_inverse(acescct(x));
            assert!((back - x).abs() <= 1e-4 * x.max(1.0), "{x} came back as {back}");
        }
        // The top code is 222.86 linear.
        assert!((acescct_inverse(1.0) - 222.86).abs() < 0.01);
    }

    #[test]
    fn floats_go_from_a_space_to_another_and_back() {
        let light = [0.18, 0.5, 2.0, 0.0, 12.0, 0.03];
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 2e-4 * b.abs().max(1.0));
        let there = |a: Space, b: Space, v: &[f32]| b.to(a, &a.to(b, v));
        assert!(near(&there(Space::Acescg, Space::Acescct, &light), &light) && near(&there(Space::Acescg, Space::Rec709, &light), &light));
        let shown = [0.0, 0.5, 1.0, 0.02, 0.25, 0.75];
        assert!(near(&there(Space::Srgb, Space::Acescct, &shown), &shown));
        // As the makers' SDR to ACEScct of bytes.
        let codes = Space::Srgb.to(Space::Acescct, &[118.0 / 255.0, 0.2, 1.0]);
        assert!(near(&codes, &working(Source::SrgbGamma, [118, 51, 255])));
        // (Light over 1 has no display value.)
        assert!(near(&Space::Acescg.to(Space::Srgb, &[4.0; 3]), &[1.0; 3]));
    }

    #[test]
    fn sdr_white_is_ap1_white_and_black_is_the_toe() {
        // (Rec.709 white is AP1 white: the matrix's rows sum to 1.)
        let white = working(Source::SrgbGamma, [255, 255, 255]);
        assert!(white.iter().all(|v| (v - acescct(1.0)).abs() < 1e-5), "{white:?}");
        assert!(working(Source::SrgbGamma, [0, 0, 0]).iter().all(|v| (v - B_LIN).abs() < 1e-6));
        // Mid grey 118 decodes to about 0.18.
        assert!((working(Source::SrgbGamma, [118, 118, 118])[0] - acescct(srgb_eotf(118.0 / 255.0))).abs() < 1e-6);
    }

    #[test]
    fn the_hlg_master_puts_diffuse_white_at_three_quarters() {
        let white = acescct(1.0);
        let codes = vec![white; 2 * 2 * 3];
        let (y, u, v) = hlg_planes(&codes, 2, 2);
        // HLG 0.75 in limited range: 0.75 * 876 + 64 = 721; neutral chroma 512.
        assert_eq!((y[0], u[0], v[0]), (721, 512, 512));
        let black = vec![B_LIN; 2 * 2 * 3];
        assert_eq!(hlg_planes(&black, 2, 2).0[0], 64);
    }

    #[test]
    fn an_exr_frame_starts_with_the_magic_and_its_offsets_point_at_its_blocks() {
        let dir = std::env::temp_dir().join(format!("diffuse-exr-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("frame.exr");
        let (w, h) = (37, 40);
        let pixels: Vec<f32> = (0..w * h * 3).map(|i| (i % 97) as f32 / 7.0).collect();
        write_exr(&path, &pixels, w, h, Exr::Acescg, true).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..4], &20000630u32.to_le_bytes());
        // Three blocks of 16, 16 and 8 rows; each offset lands on its block's first row.
        let blocks = h.div_ceil(16);
        let start = {
            // The header ends with an empty name (a lone 0 after the last attribute).
            let mut at = 8;
            loop {
                if bytes[at] == 0 {
                    break at + 1;
                }
                let name_end = at + bytes[at..].iter().position(|b| *b == 0).unwrap();
                let kind_end = name_end + 1 + bytes[name_end + 1..].iter().position(|b| *b == 0).unwrap();
                let size = u32::from_le_bytes(bytes[kind_end + 1..kind_end + 5].try_into().unwrap()) as usize;
                at = kind_end + 5 + size;
            }
        };
        for b in 0..blocks {
            let offset = u64::from_le_bytes(bytes[start + 8 * b..start + 8 * b + 8].try_into().unwrap()) as usize;
            let row = i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            assert_eq!(row, 16 * b as i32);
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
