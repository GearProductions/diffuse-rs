//! The kernels of a convolutional decoder, each checked against the CPU in doubles:
//! `cargo run --release -p diffuse-models --example image_check`.
//!
//! Convolutions as products over an image in its border of zeros (3 x 3 and 1 x 1, with a bias, added to a
//! start, on tiles held by a workgroup and by a subgroup), the group norm in its three kernels, the doubling, the
//! unpacking of latent tokens, the attention of one wide head and what spreads its result back on the image.
//! Every buffer written starts full of other numbers, so that a border left unwritten shows. Small sizes: it
//! loads the GPU for a second or two.

use anyhow::Result;
use diffuse_models::flux2::{from_bf16, to_bf16};
use diffuse_models::flux2_vae::window_first;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::image::{Doubled, GroupNorm, GroupStats, GroupSums, Image, Spread, Unpatched};
use diffuse_spirv::{Elem, Kernel};
use diffuse_vk::{Buffer, Gpu, Step};

/// A small generator of its own (xorshift), so that runs compare.
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    /// `count` numbers in -`size` to `size`, each one a bf16 can hold.
    fn numbers(&mut self, count: usize, size: f32) -> Vec<f32> {
        (0..count).map(|_| from_bf16(to_bf16(size * self.unit()))).collect()
    }
}

fn bf16s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect()
}
fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn from_bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}

/// A picture's numbers (`height * width * channels`) as an image's buffer in bf16: the border zeros, what lies
/// before and after it other numbers.
fn framed(image: Image, channels: u32, picture: &[f32]) -> Vec<u8> {
    let c = channels as usize;
    let mut all = vec![7.0f32; image.bytes(channels, Elem::Bf16) as usize / 2];
    let lead = image.lead() as usize * c;
    all[lead..lead + image.pixels() as usize * c].fill(0.0);
    for y in 0..image.height {
        for x in 0..image.width {
            let (to, from) = (image.at(y, x) as usize * c, (y * image.width + x) as usize * c);
            all[to..to + c].copy_from_slice(&picture[from..from + c]);
        }
    }
    bf16s(&all)
}

/// What a kernel made of an image against what it should hold: the picture's numbers, and zeros on the border.
/// Prints a line; true when right.
fn judge(name: &str, image: Image, channels: u32, got: &[u8], want: &[f64]) -> bool {
    let (c, got) = (channels as usize, from_bf16s(got));
    let (mut sq, mut size, mut worst, mut border) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for row in 0..image.height + 2 {
        for col in 0..image.row {
            let at = (image.lead() + row * image.row + col) as usize * c;
            let real = (1..=image.height).contains(&row) && (1..=image.width).contains(&col);
            for i in 0..c {
                if real {
                    let w = want[((row - 1) * image.width + col - 1) as usize * c + i];
                    let d = (got[at + i] as f64 - w).abs();
                    (sq, size, worst) = (sq + d * d, size + w * w, worst.max(d));
                } else if got[at + i] != 0.0 {
                    border += 1;
                }
            }
        }
    }
    let n = want.len() as f64;
    let (rms, size) = ((sq / n).sqrt(), (size / n).sqrt());
    // (A bf16 keeps 8 bits: its rounding alone is an error of about 0.2 % of a number's size.)
    let right = rms.is_finite() && rms < 0.01 * size && border == 0;
    let note = if border > 0 { format!("   {border} numbers of the border are not 0") } else { String::new() };
    println!("{name:<44} error {rms:.5}, worst {worst:.5}; results' rms {size:.3}{}{note}", if right { "" } else { "   WRONG" });
    right
}

/// The same for flat rows of numbers.
fn judge_flat(name: &str, got: &[f32], want: &[f64]) -> bool {
    let sq: f64 = got.iter().zip(want).map(|(g, w)| (*g as f64 - w).powi(2)).sum();
    let size: f64 = want.iter().map(|w| w * w).sum();
    let worst = got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs()).fold(0.0, f64::max);
    let (rms, size) = ((sq / want.len() as f64).sqrt(), (size / want.len() as f64).sqrt());
    let right = rms.is_finite() && rms < 0.01 * size;
    println!("{name:<44} error {rms:.5}, worst {worst:.5}; results' rms {size:.3}{}", if right { "" } else { "   WRONG" });
    right
}

struct Bench<'a> {
    gpu: &'a Gpu,
}

impl Bench<'_> {
    /// A buffer holding `bytes`.
    fn holding(&self, bytes: &[u8]) -> Result<Buffer> {
        let buffer = self.gpu.buffer(bytes.len() as u64)?;
        self.gpu.upload(&buffer, 0, bytes)?;
        Ok(buffer)
    }
    /// A buffer of `bytes` full of a number no result is.
    fn dirty(&self, bytes: u64) -> Result<Buffer> {
        self.holding(&bf16s(&vec![-3.0; bytes as usize / 2]))
    }
    fn run(&self, kernel: &Kernel, groups: [u32; 3], buffers: &[&Buffer]) -> Result<()> {
        let pipeline = self.gpu.pipeline(kernel)?;
        self.gpu.run(&[Step { pipeline: &pipeline, buffers, groups, offsets: &[], beside: false }], 1)?;
        self.gpu.free_pipeline(pipeline);
        Ok(())
    }
    fn read(&self, buffer: &Buffer, bytes: u64) -> Result<Vec<u8>> {
        self.gpu.download(buffer, 0, bytes)
    }
}

/// A convolution on the CPU: the picture's numbers out, `outs` a pixel.
fn convolved(image: Image, ins: usize, outs: usize, side: usize, x: &[f32], w: &[f32], bias: &[f32], start: Option<&[f32]>) -> Vec<f64> {
    let (h, wd, half) = (image.height as i64, image.width as i64, side as i64 / 2);
    let mut out = vec![0.0f64; (h * wd) as usize * outs];
    for y in 0..h {
        for px in 0..wd {
            for o in 0..outs {
                let mut sum = bias[o] as f64 + start.map_or(0.0, |s| s[(y * wd + px) as usize * outs + o] as f64);
                for dy in 0..side as i64 {
                    for dx in 0..side as i64 {
                        let (sy, sx) = (y + dy - half, px + dx - half);
                        if sy < 0 || sy >= h || sx < 0 || sx >= wd {
                            continue;
                        }
                        let from = (sy * wd + sx) as usize * ins;
                        for i in 0..ins {
                            sum += x[from + i] as f64 * w[((o * ins + i) * side + dy as usize) * side + dx as usize] as f64;
                        }
                    }
                }
                out[(y * wd + px) as usize * outs + o] = sum;
            }
        }
    }
    out
}

fn main() -> Result<()> {
    // `--spv folder` writes the kernels for a validator and stops before any device is opened.
    let args: Vec<String> = std::env::args().collect();
    if let Some(folder) = args.iter().position(|a| a == "--spv").and_then(|i| args.get(i + 1)) {
        let (image, elem) = (Image::new(30, 38), Elem::Bf16);
        let sums = GroupSums { image, channels: 128, sets: 32, elem };
        let conv = Gemm {
            conv: Some(Conv::new(image, Window::ALL)),
            bias: true,
            plus: Some(Plus::Start),
            panel: 0,
            ..Gemm::new(image.pixels(), 128, 128, elem, Tiling::workgroup(128, 128, 128, 64))
        };
        let kernels = [
            ("sums", sums.kernel()),
            ("stats", GroupStats { chunks: sums.groups()[0], channels: 128, sets: 32, count: 4560.0, eps: 1e-6 }.kernel()),
            ("norm", GroupNorm { image, channels: 128, elem, swish: true, flat: false }.kernel()),
            ("norm_flat", GroupNorm { image, channels: 128, elem, swish: false, flat: true }.kernel()),
            ("doubled", Doubled { image, channels: 128, elem }.kernel()),
            ("unpatched", Unpatched { rows: 15, cols: 19, channels: 32, tokens: Elem::F32, elem }.kernel()),
            ("spread", Spread { image, channels: 128, elem }.kernel()),
            ("conv", conv.kernel()),
            ("conv_subgroup", Gemm { tiling: Tiling::subgroup(4, 4, 16), ..conv }.kernel()),
        ];
        for (name, kernel) in kernels {
            let bytes: Vec<u8> = kernel.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{folder}/{name}.spv"), bytes)?;
        }
        return Ok(());
    }
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let (b, mut rng, mut right) = (Bench { gpu: &gpu }, Rng(0x9E37_79B9_7F4A_7C15), true);
    let bf = Elem::Bf16;
    let image = Image::new(30, 38);
    let pixels = (image.height * image.width) as usize;

    // Convolutions: (name, inputs, outputs the file has, outputs held, window's side, added to a start, tiles).
    let workgroup = Tiling::workgroup(128, 128, 128, 64);
    let cases = [
        ("3 x 3, 128 to 128, by workgroup", 128, 128, 128, 3, false, workgroup),
        ("3 x 3, 128 to 256, added to a start", 128, 256, 256, 3, true, workgroup),
        ("1 x 1, 256 to 128, by workgroup", 256, 128, 128, 1, false, workgroup),
        ("3 x 3, 32 to 64, by subgroup", 32, 64, 64, 3, false, Tiling::subgroup(4, 4, 16)),
        ("1 x 1, 32 to 32, by subgroup", 32, 32, 32, 1, false, Tiling::subgroup(4, 2, 16)),
        ("3 x 3, 128 to 3 held as 16", 128, 3, 16, 3, false, Tiling::subgroup(4, 1, 16)),
    ];
    for (name, ins, outs, held, side, starts, tiling) in cases {
        let x = rng.numbers(pixels * ins, 1.0);
        let w = rng.numbers(outs * ins * side * side, 0.05);
        let bias = rng.numbers(outs, 0.5);
        let start = starts.then(|| rng.numbers(pixels * outs, 1.0));
        let shape = [outs as u64, ins as u64, side as u64, side as u64];
        let (bx, bw) = (b.holding(&framed(image, ins as u32, &x))?, b.holding(&window_first(&w, &shape, held))?);
        let bb = b.holding(&window_first(&bias, &[outs as u64], held))?;
        let out = b.dirty(image.bytes(held as u32, bf))?;
        let g = Gemm {
            conv: Some(Conv::new(image, if side == 3 { Window::ALL } else { Window::ONE })),
            bias: true,
            plus: starts.then_some(Plus::Start),
            panel: 0,
            ..Gemm::new(image.pixels(), held as u32, ins as u32, bf, tiling)
        };
        // (Outputs held past the file's are zeros: the same sums with no weights and no bias.)
        let mut want = vec![0.0f64; pixels * held];
        let real = convolved(image, ins, outs, side, &x, &w, &bias, start.as_deref());
        for p in 0..pixels {
            want[p * held..p * held + outs].copy_from_slice(&real[p * outs..(p + 1) * outs]);
        }
        let started = match &start {
            Some(start) => Some(b.holding(&framed(image, held as u32, start))?),
            None => None,
        };
        let mut buffers = vec![&bx, &bw, &out];
        buffers.extend(started.as_ref());
        buffers.push(&bb);
        b.run(&g.kernel(), g.groups(), &buffers)?;
        right &= judge(name, image, held as u32, &b.read(&out, image.bytes(held as u32, bf))?, &want);
        for buffer in [bx, bw, bb, out].into_iter().chain(started) {
            gpu.free(buffer);
        }
    }

    // A plain layer with a bias (no image).
    {
        let (rows, ins, outs) = (384usize, 128usize, 384usize);
        let (x, w, bias) = (rng.numbers(rows * ins, 1.0), rng.numbers(outs * ins, 0.05), rng.numbers(outs, 0.5));
        let (bx, bw, bb) = (b.holding(&bf16s(&x))?, b.holding(&bf16s(&w))?, b.holding(&bf16s(&bias))?);
        let out = b.dirty((rows * outs * 2) as u64)?;
        let g = Gemm { bias: true, ..Gemm::new(rows as u32, outs as u32, ins as u32, bf, workgroup) };
        b.run(&g.kernel(), g.groups(), &[&bx, &bw, &out, &bb])?;
        let want: Vec<f64> = (0..rows * outs)
            .map(|i| {
                let (r, o) = (i / outs, i % outs);
                bias[o] as f64 + (0..ins).map(|k| x[r * ins + k] as f64 * w[o * ins + k] as f64).sum::<f64>()
            })
            .collect();
        right &= judge_flat("a layer with a bias", &from_bf16s(&b.read(&out, (rows * outs * 2) as u64)?), &want);
        for buffer in [bx, bw, bb, out] {
            gpu.free(buffer);
        }
    }

    // The group norm: sums, statistics, the norm with swish as an image, and without as flat rows.
    {
        let (channels, sets) = (128u32, 32u32);
        let (c, share) = (channels as usize, (channels / sets) as usize);
        // (Numbers off centre, a group's mean far from 0: where sums of squares lose the most.)
        let x: Vec<f32> =
            rng.numbers(pixels * c, 1.0).iter().enumerate().map(|(i, v)| from_bf16(to_bf16(v + ((i % c) / share) as f32 * 0.25 - 2.0))).collect();
        let affine: Vec<f32> = (0..2 * c).map(|i| if i < c { 1.0 + 0.5 * rng.unit() } else { 0.3 * rng.unit() }).collect();
        let sums = GroupSums { image, channels, sets, elem: bf };
        let stats = GroupStats { chunks: sums.groups()[0], channels, sets, count: (pixels * share) as f32, eps: 1e-6 };
        let (bx, ba) = (b.holding(&framed(image, channels, &x))?, b.holding(&floats(&affine))?);
        let (partial, st) = (b.dirty(sums.bytes())?, b.dirty(channels as u64 * 8)?);
        b.run(&sums.kernel(), sums.groups(), &[&bx, &partial])?;
        b.run(&stats.kernel(), stats.groups(), &[&partial, &ba, &st])?;
        let normed = |swish: bool| -> Vec<f64> {
            let mut out = vec![0.0f64; pixels * c];
            for set in 0..sets as usize {
                let of = |p: usize, i: usize| x[p * c + set * share + i] as f64;
                let n = (pixels * share) as f64;
                let mean = (0..pixels).flat_map(|p| (0..share).map(move |i| (p, i))).map(|(p, i)| of(p, i)).sum::<f64>() / n;
                let var = (0..pixels).flat_map(|p| (0..share).map(move |i| (p, i))).map(|(p, i)| (of(p, i) - mean).powi(2)).sum::<f64>() / n;
                for p in 0..pixels {
                    for i in 0..share {
                        let ch = set * share + i;
                        let v = (of(p, i) - mean) / (var + 1e-6).sqrt() * affine[ch] as f64 + affine[c + ch] as f64;
                        out[p * c + ch] = if swish { v / (1.0 + (-v).exp()) } else { v };
                    }
                }
            }
            out
        };
        let out = b.dirty(image.bytes(channels, bf))?;
        let norm = GroupNorm { image, channels, elem: bf, swish: true, flat: false };
        b.run(&norm.kernel(), norm.groups(), &[&bx, &st, &out])?;
        right &= judge("group norm and swish", image, channels, &b.read(&out, image.bytes(channels, bf))?, &normed(true));
        let flat = b.dirty((pixels * c * 2) as u64)?;
        let norm = GroupNorm { swish: false, flat: true, ..norm };
        b.run(&norm.kernel(), norm.groups(), &[&bx, &st, &flat])?;
        right &= judge_flat("group norm, flat", &from_bf16s(&b.read(&flat, (pixels * c * 2) as u64)?), &normed(false));

        // The flat rows spread back on the image they came from.
        let spread = Spread { image, channels, elem: bf };
        b.run(&spread.kernel(), spread.groups(), &[&flat, &bx])?;
        let flat_rows = from_bf16s(&b.read(&flat, (pixels * c * 2) as u64)?);
        let want: Vec<f64> = x.iter().zip(&flat_rows).map(|(a, f)| *a as f64 + *f as f64).collect();
        right &= judge("flat rows added to their image", image, channels, &b.read(&bx, image.bytes(channels, bf))?, &want);

        // The image doubled.
        let source = b.holding(&framed(image, channels, &x))?;
        let (doubled, to) = (Doubled { image, channels, elem: bf }, image.doubled());
        let big = b.dirty(to.bytes(channels, bf))?;
        b.run(&doubled.kernel(), doubled.groups(), &[&source, &big])?;
        let mut want = vec![0.0f64; (to.height * to.width) as usize * c];
        for y in 0..to.height as usize {
            for px in 0..to.width as usize {
                let from = ((y / 2) * image.width as usize + px / 2) * c;
                for i in 0..c {
                    want[(y * to.width as usize + px) * c + i] = x[from + i] as f64;
                }
            }
        }
        right &= judge("an image doubled", to, channels, &b.read(&big, to.bytes(channels, bf))?, &want);
        for buffer in [bx, ba, partial, st, out, flat, source, big] {
            gpu.free(buffer);
        }
    }

    // Latent tokens unpacked.
    {
        let unpatched = Unpatched { rows: 15, cols: 19, channels: 32, tokens: Elem::F32, elem: bf };
        let (to, wide) = (unpatched.image(), 128usize);
        let tokens: Vec<f32> = (0..15 * 19 * wide).map(|_| 2.0 * rng.unit()).collect();
        let affine: Vec<f32> = (0..2 * wide).map(|i| if i < wide { 1.0 + 0.5 * rng.unit() } else { rng.unit() }).collect();
        let (bt, ba) = (b.holding(&floats(&tokens))?, b.holding(&floats(&affine))?);
        let out = b.dirty(to.bytes(32, bf))?;
        b.run(&unpatched.kernel(), unpatched.groups(), &[&bt, &ba, &out])?;
        let mut want = vec![0.0f64; (to.height * to.width) as usize * 32];
        for y in 0..to.height as usize {
            for px in 0..to.width as usize {
                for ch in 0..32 {
                    // (einops: "(c pi pj) i j -> c (i pi) (j pj)".)
                    let number = ch * 4 + (y % 2) * 2 + px % 2;
                    let v = tokens[((y / 2) * 19 + px / 2) * wide + number] as f64;
                    want[(y * to.width as usize + px) * 32 + ch] = v * affine[number] as f64 + affine[wide + number] as f64;
                }
            }
        }
        right &= judge("latent tokens to an image", to, 32, &b.read(&out, to.bytes(32, bf))?, &want);
        for buffer in [bt, ba, out] {
            gpu.free(buffer);
        }
    }

    // The attention of one head of 512, in four parts.
    {
        let (tokens, w) = (384usize, 512usize);
        let qkv = rng.numbers(tokens * 3 * w, 1.0);
        let scale = (w as f64).powf(-0.5);
        let attention = Attention {
            heads: 1,
            tokens: tokens as u32,
            dim: 128,
            elem: bf,
            scale: scale as f32,
            stride: 3 * w as u32,
            q_at: 0,
            k_at: w as u32,
            v_at: 2 * w as u32,
            out_stride: w as u32,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: 64,
            narrow: 32,
            bounded: false,
            shift: 0.0,
            reload: true,
            kv_group: 1,
            causal: false,
            limit: false,
            parts: 4,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        let (bq, out) = (b.holding(&bf16s(&qkv))?, b.dirty((tokens * w * 2) as u64)?);
        b.run(&attention.kernel(), attention.groups(), &[&bq, &bq, &bq, &out])?;
        let row = |t: usize, at: usize| &qkv[t * 3 * w + at..t * 3 * w + at + w];
        let mut want = vec![0.0f64; tokens * w];
        for q in 0..tokens {
            let scores: Vec<f64> =
                (0..tokens).map(|k| scale * row(q, 0).iter().zip(row(k, w)).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()).collect();
            let top = scores.iter().copied().fold(f64::MIN, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            for (k, weight) in weights.iter().enumerate() {
                for (o, v) in want[q * w..(q + 1) * w].iter_mut().zip(row(k, 2 * w)) {
                    *o += weight / total * *v as f64;
                }
            }
        }
        right &= judge_flat("attention, one head of 512 in four parts", &from_bf16s(&b.read(&out, (tokens * w * 2) as u64)?), &want);
        for buffer in [bq, out] {
            gpu.free(buffer);
        }
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}
