//! The kernels of a video autoencoder's decoder and a latent upsampler (`diffuse_spirv::video`, and the
//! convolution over a video's frames in `gemm`), each checked against the CPU in doubles:
//! `cargo run --release -p diffuse-models --example video_check`.
//!
//! Latents into a video (its ends copies or zeros), a 3 x 3 x 3 convolution over it with a bias and added to a
//! start, a 3 x 3 one frame by frame, the pixel norm and SiLU, the group norm over all the frames with a residual,
//! the depth to space, and the video back to latents. Every buffer written starts full of other numbers, so that
//! a border or an end left unwritten shows. Small sizes: it loads the GPU for a second.

use anyhow::Result;
use diffuse_models::flux2::{from_bf16, to_bf16};
use diffuse_models::flux2_vae::window_first;
use diffuse_spirv::gemm::{Conv, Gemm, Plus, Tiling, Window};
use diffuse_spirv::image::{GroupStats, GroupSums};
use diffuse_spirv::video::{DepthToSpace, Ends, PixelNorm, Video, VideoGroupNorm, VideoIn, VideoOut};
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
    fn numbers(&mut self, count: usize, size: f32) -> Vec<f32> {
        (0..count).map(|_| from_bf16(to_bf16(size * self.unit()))).collect()
    }
}

fn bf16s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect()
}
fn from_bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}
fn round(v: f64) -> f64 {
    from_bf16(to_bf16(v as f32)) as f64
}

/// Frames' pictures (`frames x height x width x channels`) as a video's buffer in bf16: borders zeros, the ends as
/// `ends` says, what lies before and after other numbers.
fn framed(video: Video, channels: u32, frames: &[f32], ends: Ends) -> Vec<u8> {
    let (c, image) = (channels as usize, video.image);
    let mut all = vec![7.0f32; video.bytes(channels, Elem::Bf16) as usize / 2];
    let lead = image.lead() as usize * c;
    all[lead..lead + (video.slots() * image.pixels()) as usize * c].fill(0.0);
    for slot in 0..video.slots() {
        let frame = match (slot, ends) {
            (0, Ends::Copies) => Some(0),
            (s, Ends::Copies) if s == video.frames + 1 => Some(video.frames - 1),
            (s, _) if (1..=video.frames).contains(&s) => Some(s - 1),
            _ => None,
        };
        let Some(f) = frame else { continue };
        for y in 0..image.height {
            for x in 0..image.width {
                let to = (slot * image.pixels() + image.at(y, x)) as usize * c;
                let from = ((f * image.height + y) * image.width + x) as usize * c;
                all[to..to + c].copy_from_slice(&frames[from..from + c]);
            }
        }
    }
    bf16s(&all)
}

/// What a kernel made of a video against what it should hold: the frames' numbers (`want`, by frame), zeros on
/// the borders, and the ends as `ends` says (`None`: not checked). Prints a line; true when right.
fn judge(name: &str, video: Video, channels: u32, got: &[u8], want: &[f64], ends: Option<Ends>) -> bool {
    let (c, got, image) = (channels as usize, from_bf16s(got), video.image);
    let (mut sq, mut size, mut worst, mut wrong_zeros) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for slot in 0..video.slots() {
        let frame = match (slot, ends) {
            (s, _) if (1..=video.frames).contains(&s) => Some(s - 1),
            (0, Some(Ends::Copies)) => Some(0),
            (s, Some(Ends::Copies)) if s == video.frames + 1 => Some(video.frames - 1),
            (_, Some(Ends::Zeros)) => None,
            _ => continue,
        };
        for row in 0..image.height + 2 {
            for col in 0..image.row {
                let at = (image.lead() + slot * image.pixels() + row * image.row + col) as usize * c;
                let real = (1..=image.height).contains(&row) && (1..=image.width).contains(&col);
                for i in 0..c {
                    match frame {
                        Some(f) if real => {
                            let w = want[((f * image.height + row - 1) * image.width + col - 1) as usize * c + i];
                            let d = (got[at + i] as f64 - w).abs();
                            (sq, size, worst) = (sq + d * d, size + w * w, worst.max(d));
                        }
                        _ if got[at + i] != 0.0 => wrong_zeros += 1,
                        _ => {}
                    }
                }
            }
        }
    }
    let n = want.len() as f64;
    let (rms, size) = ((sq / n).sqrt(), (size / n).sqrt());
    let right = rms.is_finite() && rms < 0.01 * size && wrong_zeros == 0;
    let note = if wrong_zeros > 0 { format!("   {wrong_zeros} numbers that should be 0 are not") } else { String::new() };
    println!("{name:<52} error {rms:.5}, worst {worst:.5}; results' rms {size:.3}{}{note}", if right { "" } else { "   WRONG" });
    right
}

struct Bench<'a> {
    gpu: &'a Gpu,
}

impl Bench<'_> {
    fn holding(&self, bytes: &[u8]) -> Result<Buffer> {
        let buffer = self.gpu.buffer(bytes.len() as u64)?;
        self.gpu.upload(&buffer, 0, bytes)?;
        Ok(buffer)
    }
    fn dirty(&self, bytes: u64) -> Result<Buffer> {
        self.holding(&bf16s(&vec![-3.0; bytes as usize / 2]))
    }
    fn run(&self, kernel: &Kernel, groups: [u32; 3], buffers: &[&Buffer], offsets: &[u64]) -> Result<()> {
        let pipeline = self.gpu.pipeline(kernel)?;
        self.gpu.run(&[Step { pipeline: &pipeline, buffers, groups, offsets, beside: false }], 1)?;
        self.gpu.free_pipeline(pipeline);
        Ok(())
    }
    fn read(&self, buffer: &Buffer, bytes: u64) -> Result<Vec<u8>> {
        self.gpu.download(buffer, 0, bytes)
    }
}

/// A 3-D convolution on the CPU (`depth` frames in time, 3 x 3 in space, zeros around the picture; in time the
/// frames held to the video's (copies) or zeros past it): the frames' numbers out, `outs` a pixel.
#[allow(clippy::too_many_arguments)]
fn convolved(video: Video, ins: usize, outs: usize, depth: usize, ends: Ends, x: &[f32], w: &[f32], bias: &[f32], start: Option<&[f32]>) -> Vec<f64> {
    let (t, h, wd) = (video.frames as i64, video.image.height as i64, video.image.width as i64);
    let half = depth as i64 / 2;
    let mut out = vec![0.0f64; (t * h * wd) as usize * outs];
    for f in 0..t {
        for y in 0..h {
            for px in 0..wd {
                let here = ((f * h + y) * wd + px) as usize;
                for o in 0..outs {
                    let mut sum = bias[o] as f64 + start.map_or(0.0, |s| s[here * outs + o] as f64);
                    for kt in 0..depth as i64 {
                        let mut sf = f + kt - half;
                        if sf < 0 || sf >= t {
                            if ends == Ends::Zeros {
                                continue;
                            }
                            sf = sf.clamp(0, t - 1);
                        }
                        for dy in 0..3i64 {
                            for dx in 0..3i64 {
                                let (sy, sx) = (y + dy - 1, px + dx - 1);
                                if sy < 0 || sy >= h || sx < 0 || sx >= wd {
                                    continue;
                                }
                                let from = ((sf * h + sy) * wd + sx) as usize * ins;
                                for i in 0..ins {
                                    let tap = ((o * ins + i) * depth + kt as usize) * 9 + (dy * 3 + dx) as usize;
                                    sum += x[from + i] as f64 * w[tap] as f64;
                                }
                            }
                        }
                    }
                    out[here * outs + o] = sum;
                }
            }
        }
    }
    out
}

fn main() -> Result<()> {
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let (b, mut rng, mut right) = (Bench { gpu: &gpu }, Rng(0x9E37_79B9_7F4A_7C15), true);
    let bf = Elem::Bf16;
    let video = Video::new(3, 6, 10);
    let image = video.image;
    let numbers = (video.frames * image.height * image.width) as usize;
    let slot_bytes = |channels: u32| video.slot_bytes(1, channels, bf);

    // Latents into a video: x * std + mean, both ends.
    for ends in [Ends::Copies, Ends::Zeros] {
        let c = 64u32;
        let tokens = rng.numbers(numbers * c as usize, 2.0);
        let (std, mean) = (rng.numbers(c as usize, 1.0), rng.numbers(c as usize, 0.5));
        let stats: Vec<f32> = std.iter().chain(&mean).copied().collect();
        let (bt, bs, out) = (b.holding(&bf16s(&tokens))?, b.holding(&bf16s(&stats))?, b.dirty(video.bytes(c, bf))?);
        let k = VideoIn { video, channels: c, ends, elem: bf };
        b.run(&k.kernel(), k.groups(), &[&bt, &bs, &out], &[])?;
        let want: Vec<f64> = tokens.iter().enumerate().map(|(i, v)| round(round(*v as f64 * std[i % 64] as f64) + mean[i % 64] as f64)).collect();
        right &= judge(&format!("latents into a video, ends {ends:?}"), video, c, &b.read(&out, video.bytes(c, bf))?, &want, Some(ends));
        // And back: (x - mean) / std.
        let back = b.dirty(numbers as u64 * c as u64 * 2)?;
        let k = VideoOut { video, channels: c, normalize: true, elem: bf };
        b.run(&k.kernel(), k.groups(), &[&out, &bs, &back], &[])?;
        let got = from_bf16s(&b.read(&back, numbers as u64 * c as u64 * 2)?);
        let want: Vec<f64> = want.iter().enumerate().map(|(i, v)| round(v - mean[i % 64] as f64) / std[i % 64] as f64).collect();
        let (sq, size) = got.iter().zip(&want).fold((0.0, 0.0), |(s, z), (g, w)| (s + (*g as f64 - w).powi(2), z + w * w));
        let ok = sq.sqrt() < 0.01 * size.sqrt();
        println!("{:<52} error {:.5} of the results' rms{}", "a video back to latents", (sq / size).sqrt(), if ok { "" } else { "   WRONG" });
        right &= ok;
    }

    // Convolutions over the frames: (name, inputs, outputs, frames read, ends, added to a start, tiles).
    let workgroup = Tiling::workgroup(128, 128, 128, 64);
    let cases = [
        ("3 x 3 x 3, 64 to 128, ends copies, added to a start", 64, 128, 3, Ends::Copies, true, workgroup),
        ("3 x 3 x 3, 128 to 128, ends zeros", 128, 128, 3, Ends::Zeros, false, workgroup),
        ("3 x 3 x 3, 64 to 48, by subgroup", 64, 48, 3, Ends::Copies, false, Tiling::subgroup(4, 3, 16)),
        ("3 x 3 frame by frame, 128 to 128", 128, 128, 1, Ends::Zeros, false, workgroup),
    ];
    for (name, ins, outs, depth, ends, starts, tiling) in cases {
        let x = rng.numbers(numbers * ins, 1.0);
        let w = rng.numbers(outs * ins * depth * 9, 0.05);
        let bias = rng.numbers(outs, 0.5);
        let start = starts.then(|| rng.numbers(numbers * outs, 1.0));
        let shape = [outs as u64, ins as u64, depth as u64, 3, 3];
        let (bx, bw) = (b.holding(&framed(video, ins as u32, &x, ends))?, b.holding(&window_first(&w, &shape, outs))?);
        let bb = b.holding(&bf16s(&bias))?;
        let out = b.dirty(video.bytes(outs as u32, bf))?;
        let g = Gemm {
            conv: Some(Conv::video(image, Window::ALL, video.frames, depth as u32)),
            bias: true,
            plus: starts.then_some(Plus::Start),
            panel: 0,
            ..Gemm::new(image.pixels() * video.frames, outs as u32, ins as u32, bf, tiling)
        };
        let want = convolved(video, ins, outs, depth, ends, &x, &w, &bias, start.as_deref());
        let started = match &start {
            Some(start) => Some(b.holding(&framed(video, outs as u32, start, Ends::Zeros))?),
            None => None,
        };
        // `A` from slot 0 (three frames) or slot 1 (one); the results and the start from slot 1.
        let a_at = if depth == 3 { 0 } else { slot_bytes(ins as u32) };
        let mut buffers = vec![&bx, &bw, &out];
        let mut offsets = vec![a_at, 0, slot_bytes(outs as u32)];
        if let Some(s) = &started {
            buffers.push(s);
            offsets.push(slot_bytes(outs as u32));
        }
        buffers.push(&bb);
        offsets.push(0);
        b.run(&g.kernel(), g.groups(), &buffers, &offsets)?;
        right &= judge(name, video, outs as u32, &b.read(&out, video.bytes(outs as u32, bf))?, &want, None);
    }

    // Convolutions along a line (a vocoder's): halves in, floats out, a bias and a start; (taps, dilation, ins,
    // outs, rows, tiles).
    let halves = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect() };
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let from_floats = |b: &[u8]| -> Vec<f32> { b.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)).collect() };
    for (taps, step, ins, outs, rows, tiling) in [
        (3u32, 1u32, 64u32, 64u32, 200u32, Tiling::subgroup(4, 4, 16)),
        (7, 3, 64, 64, 200, Tiling::subgroup(4, 4, 16)),
        (11, 5, 64, 48, 200, Tiling::subgroup(4, 3, 16)),
        (7, 1, 128, 128, 300, workgroup),
        (11, 5, 128, 256, 300, workgroup),
    ] {
        let pad = 32usize;
        let x: Vec<f32> = rng.numbers(rows as usize * ins as usize, 1.0);
        let mut padded = vec![0f32; (rows as usize + 2 * pad) * ins as usize];
        padded[pad * ins as usize..(pad + rows as usize) * ins as usize].copy_from_slice(&x);
        let w = rng.numbers((outs * ins * taps) as usize, 0.05);
        let bias = rng.numbers(outs as usize, 0.5);
        let start = rng.numbers((rows * outs) as usize, 1.0);
        // The card's weights: [tap][out][in].
        let mut card = vec![0f32; w.len()];
        for o in 0..outs as usize {
            for i in 0..ins as usize {
                for t in 0..taps as usize {
                    card[(t * outs as usize + o) * ins as usize + i] = w[(o * ins as usize + i) * taps as usize + t];
                }
            }
        }
        let (bx, bw, bb, bs) = (b.holding(&halves(&padded))?, b.holding(&halves(&card))?, b.holding(&floats(&bias))?, b.holding(&floats(&start))?);
        let out = b.holding(&floats(&vec![-3.0; (rows * outs) as usize]))?;
        let g = Gemm {
            conv: Some(Conv::line(taps, step)),
            bias: true,
            plus: Some(Plus::Start),
            panel: 0,
            out: Elem::F32,
            ..Gemm::new(rows, outs, ins, Elem::F16, tiling)
        };
        let reach = (step * (taps - 1) / 2) as usize;
        b.run(&g.kernel(), g.groups(), &[&bx, &bw, &out, &bs, &bb], &[((pad - reach) * ins as usize * 2) as u64, 0, 0, 0, 0])?;
        let got = from_floats(&b.read(&out, (rows * outs) as u64 * 4)?);
        let f16 = |v: f32| half::f16::from_f32(v).to_f32() as f64;
        let mut want = vec![0f64; got.len()];
        for r in 0..rows as i64 {
            for o in 0..outs as usize {
                let mut sum = bias[o] as f64 + start[r as usize * outs as usize + o] as f64;
                for t in 0..taps as i64 {
                    let from = r + (t - (taps as i64 - 1) / 2) * step as i64;
                    if (0..rows as i64).contains(&from) {
                        for i in 0..ins as usize {
                            sum += f16(x[from as usize * ins as usize + i]) * f16(w[(o * ins as usize + i) * taps as usize + t as usize]);
                        }
                    }
                }
                want[r as usize * outs as usize + o] = sum;
            }
        }
        let (sq, size, worst) = got
            .iter()
            .zip(&want)
            .fold((0.0, 0.0, 0.0f64), |(s, z, m), (g, w)| (s + (*g as f64 - w).powi(2), z + w * w, m.max((*g as f64 - w).abs())));
        let ok = sq.sqrt() < 1e-3 * size.sqrt();
        println!(
            "{:<52} error {:.6} of the results' rms, worst {worst:.5}{}",
            format!("line, {taps} taps {step} apart, {ins} to {outs}"),
            (sq / size).sqrt(),
            if ok { "" } else { "   WRONG" }
        );
        right &= ok;
    }

    // A line of floats as two lines of halves (high, low) read with the same weights: near floats' sums.
    {
        let (taps, step, ins, outs, rows, pad) = (7u32, 3u32, 64u32, 64u32, 200u32, 32usize);
        let plane = rows as usize + 2 * pad;
        let x: Vec<f32> = (0..rows * ins).map(|_| rng.unit() * 1.7).collect();
        let mut split = vec![0f32; 2 * plane * ins as usize];
        for (i, v) in x.iter().enumerate() {
            let high = half::f16::from_f32(*v).to_f32();
            split[pad * ins as usize + i] = high;
            split[(plane + pad) * ins as usize + i] = v - high;
        }
        let w = rng.numbers((outs * ins * taps) as usize, 0.05);
        let mut card = vec![0f32; w.len()];
        for o in 0..outs as usize {
            for i in 0..ins as usize {
                for t in 0..taps as usize {
                    card[(t * outs as usize + o) * ins as usize + i] = w[(o * ins as usize + i) * taps as usize + t];
                }
            }
        }
        let (bx, bw) = (b.holding(&halves(&split))?, b.holding(&halves(&card))?);
        let out = b.holding(&floats(&vec![-3.0; (rows * outs) as usize]))?;
        for (planes, label) in [(2u32, "line of two halves, 7 taps 3 apart"), (1, "the same, the high halves alone")] {
            let conv = if planes == 2 { Conv::split_line(taps, step, plane as u32) } else { Conv::line(taps, step) };
            let g = Gemm { conv: Some(conv), panel: 0, out: Elem::F32, ..Gemm::new(rows, outs, ins, Elem::F16, Tiling::subgroup(4, 4, 16)) };
            let reach = (step * (taps - 1) / 2) as usize;
            b.run(&g.kernel(), g.groups(), &[&bx, &bw, &out], &[((pad - reach) * ins as usize * 2) as u64, 0, 0])?;
            let got = from_floats(&b.read(&out, (rows * outs) as u64 * 4)?);
            let mut want = vec![0f64; got.len()];
            for r in 0..rows as i64 {
                for o in 0..outs as usize {
                    let mut sum = 0f64;
                    for t in 0..taps as i64 {
                        let from = r + (t - (taps as i64 - 1) / 2) * step as i64;
                        if (0..rows as i64).contains(&from) {
                            for i in 0..ins as usize {
                                sum += x[from as usize * ins as usize + i] as f64 * w[(o * ins as usize + i) * taps as usize + t as usize] as f64;
                            }
                        }
                    }
                    want[r as usize * outs as usize + o] = sum;
                }
            }
            let (sq, size) = got.iter().zip(&want).fold((0.0, 0.0), |(s, z), (g, w)| (s + (*g as f64 - w).powi(2), z + w * w));
            let error = (sq / size).sqrt();
            // Two halves: some 1e-6 of the rms (floats' sums); one: some 3e-4 (a half's rounding).
            let ok = if planes == 2 { error < 2e-5 } else { error < 2e-3 };
            println!("{label:<52} error {error:.7} of the results' rms{}", if ok { "" } else { "   WRONG" });
            right &= ok;
        }
    }

    // The vocoder's anti-aliased Snake, against PyTorch's steps written out (upsample by a transposed
    // convolution of the ends repeated, Snake, a strided convolution of the ends repeated).
    {
        let (len, c, pad) = (300usize, 32usize, 32usize);
        let x = rng.numbers(len * c, 1.0);
        let mut padded = vec![0f32; (len + 2 * pad) * c];
        padded[pad * c..(pad + len) * c].copy_from_slice(&x);
        let alpha: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 / 16.0).collect();
        let inv_beta: Vec<f32> = (0..c).map(|i| 0.3 + i as f32 / 40.0).collect();
        let up: Vec<f32> = rng.numbers(12, 0.5);
        let down: Vec<f32> = rng.numbers(12, 0.5);
        let params: Vec<f32> = alpha.iter().chain(&inv_beta).chain(&up).chain(&down).copied().collect();
        let line = diffuse_spirv::line::Line { len: len as u32, pad: pad as u32 };
        let k = diffuse_spirv::line::Activation { line, channels: c as u32, input: Elem::F32, output: Elem::F32, split: false };
        let (bx, bp) = (b.holding(&floats(&padded))?, b.holding(&floats(&params))?);
        let out = b.holding(&floats(&vec![-3.0; padded.len()]))?;
        b.run(&k.kernel(), k.groups(), &[&bx, &bp, &out], &[])?;
        let got = from_floats(&b.read(&out, padded.len() as u64 * 4)?);
        let mut want = vec![0f64; padded.len()];
        for ch in 0..c {
            let xp: Vec<f64> = (0..len + 10).map(|i| x[(i as i64 - 5).clamp(0, len as i64 - 1) as usize * c + ch] as f64).collect();
            let mut full = vec![0f64; 2 * (len + 9) + 12];
            for (i, v) in xp.iter().enumerate() {
                for (t, f) in up.iter().enumerate() {
                    full[2 * i + t] += v * *f as f64;
                }
            }
            let s: Vec<f64> = (0..2 * len)
                .map(|m| {
                    let u = 2.0 * full[m + 15];
                    u + inv_beta[ch] as f64 * (alpha[ch] as f64 * u).sin().powi(2)
                })
                .collect();
            for n in 0..len {
                let mut y = 0f64;
                for (t, g) in down.iter().enumerate() {
                    y += s[(2 * n as i64 + t as i64 - 5).clamp(0, 2 * len as i64 - 1) as usize] * *g as f64;
                }
                want[(pad + n) * c + ch] = y;
            }
        }
        let (sq, size, worst) = got
            .iter()
            .zip(&want)
            .fold((0.0, 0.0, 0.0f64), |(s, z, m), (g, w)| (s + (*g as f64 - w).powi(2), z + w * w, m.max((*g as f64 - w).abs())));
        let ok = sq.sqrt() < 1e-4 * size.sqrt();
        println!(
            "{:<52} error {:.7} of the results' rms, worst {worst:.6}{}",
            "anti-aliased Snake",
            (sq / size).sqrt(),
            if ok { "" } else { "   WRONG" }
        );
        right &= ok;
    }

    // The pixel norm and SiLU, the ends copies.
    {
        let c = 256u32;
        let x = rng.numbers(numbers * c as usize, 3.0);
        let (bx, out) = (b.holding(&framed(video, c, &x, Ends::Zeros))?, b.dirty(video.bytes(c, bf))?);
        let k = PixelNorm { video, channels: c, eps: 1e-8, silu: true, ends: Ends::Copies, elem: bf };
        b.run(&k.kernel(), k.groups(), &[&bx, &out], &[])?;
        let mut want = vec![0.0f64; x.len()];
        for (p, pixel) in x.chunks(c as usize).enumerate() {
            let mean = round(pixel.iter().map(|v| round(*v as f64 * *v as f64)).sum::<f64>() / c as f64);
            let rms = round(round(mean + 1e-8).sqrt());
            for (i, v) in pixel.iter().enumerate() {
                let y = round(*v as f64 / rms);
                want[p * c as usize + i] = y / (1.0 + (-y).exp());
            }
        }
        right &= judge("pixel norm and SiLU, ends copies", video, c, &b.read(&out, video.bytes(c, bf))?, &want, Some(Ends::Copies));
    }

    // The group norm over all the frames, plus a residual, then SiLU; the ends zeros.
    {
        let (c, sets) = (128u32, 32u32);
        let x = rng.numbers(numbers * c as usize, 2.0);
        let residual = rng.numbers(numbers * c as usize, 1.0);
        let (weight, bias) = (rng.numbers(c as usize, 1.0), rng.numbers(c as usize, 0.5));
        let affine: Vec<u8> = weight.iter().chain(&bias).flat_map(|v| v.to_le_bytes()).collect();
        let (bx, br) = (b.holding(&framed(video, c, &x, Ends::Zeros))?, b.holding(&framed(video, c, &residual, Ends::Zeros))?);
        let ba = b.holding(&affine)?;
        let sums = GroupSums { image: video.tall(), channels: c, sets, elem: bf };
        let partial = b.dirty(sums.bytes())?;
        b.run(&sums.kernel(), sums.groups(), &[&bx, &partial], &[slot_bytes(c), 0])?;
        let count = (numbers as u32 * (c / sets)) as f32;
        let stats = GroupStats { chunks: sums.groups()[0], channels: c, sets, count, eps: 1e-5 };
        let folded = b.dirty(c as u64 * 8)?;
        b.run(&stats.kernel(), stats.groups(), &[&partial, &ba, &folded], &[])?;
        let out = b.dirty(video.bytes(c, bf))?;
        let k = VideoGroupNorm { video, channels: c, residual: true, silu: true, ends: Ends::Zeros, elem: bf };
        b.run(&k.kernel(), k.groups(), &[&bx, &folded, &br, &out], &[])?;
        let per = (c / sets) as usize;
        let mut want = vec![0.0f64; x.len()];
        for g in 0..sets as usize {
            let values: Vec<f64> = x.iter().enumerate().filter(|(i, _)| (i % c as usize) / per == g).map(|(_, v)| *v as f64).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
            for (i, v) in x.iter().enumerate().filter(|(i, _)| (i % c as usize) / per == g) {
                let ch = i % c as usize;
                let n = round((*v as f64 - mean) / (var + 1e-5).sqrt() * weight[ch] as f64 + bias[ch] as f64);
                let s = round(n + residual[i] as f64);
                want[i] = s / (1.0 + (-s).exp());
            }
        }
        right &= judge("group norm over the frames, residual, SiLU", video, c, &b.read(&out, video.bytes(c, bf))?, &want, Some(Ends::Zeros));
    }

    // Depth to space: (2, 2, 2) dropping the first frame, and (1, 2, 2).
    for (time, dropped) in [(2u32, 1u32), (1, 0)] {
        let c = 16u32;
        let ins = c * time * 4;
        let x = rng.numbers(numbers * ins as usize, 1.0);
        let k = DepthToSpace { video, channels: c, time, space: 2, dropped, elem: bf };
        let result = k.result();
        let (bx, out) = (b.holding(&framed(video, ins, &x, Ends::Zeros))?, b.dirty(result.bytes(c, bf))?);
        b.run(&k.kernel(), k.groups(), &[&bx, &out], &[])?;
        let (h, w) = (image.height as usize, image.width as usize);
        let (rh, rw) = (result.image.height as usize, result.image.width as usize);
        let mut want = vec![0.0f64; (result.frames as usize) * rh * rw * c as usize];
        for t in 0..result.frames as usize {
            for y in 0..rh {
                for xx in 0..rw {
                    for ch in 0..c as usize {
                        let tt = t + dropped as usize;
                        let (f, i, sy, j, sx, kk) = (tt / time as usize, tt % time as usize, y / 2, y % 2, xx / 2, xx % 2);
                        let from_c = ((ch * time as usize + i) * 2 + j) * 2 + kk;
                        want[((t * rh + y) * rw + xx) * c as usize + ch] = x[((f * h + sy) * w + sx) * ins as usize + from_c] as f64;
                    }
                }
            }
        }
        right &=
            judge(&format!("depth to space ({time}, 2, 2), {dropped} frame dropped"), result, c, &b.read(&out, result.bytes(c, bf))?, &want, None);
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}
