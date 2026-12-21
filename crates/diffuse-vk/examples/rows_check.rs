//! The kernels between the products, timed and checked against the CPU:
//! `cargo run --release -p diffuse-vk --example rows_check -- [--tokens 4608] [--reps 20]`.
//!
//! The sizes are those of a single-stream block of FLUX.2 Klein at 1024 x 1024: tokens of 3072 numbers; the first
//! layer's output of 27648 a token (queries, keys, values, then the two halves of the MLP), the second layer's
//! input of 12288. It loads the GPU for a few seconds: not for a machine whose GPU drives a display that must stay
//! up.

use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::rows::{Gated, Guided, Norm, QkRope, Side};
use diffuse_vk::{Gpu, Step};

/// A small generator of its own (xorshift), so that runs compare.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in -1 to 1.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn below(&mut self, n: u32) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// `count` bf16 numbers in -`size` to `size`, as bytes.
fn bf16s(count: usize, size: f32, rng: &mut Rng) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(count * 2);
    for _ in 0..count {
        bytes.extend_from_slice(&half::bf16::from_f32(size * rng.unit()).to_bits().to_le_bytes());
    }
    bytes
}

fn bf16(bytes: &[u8], at: usize) -> f64 {
    half::bf16::from_bits(u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]])).to_f64()
}

/// The differences between what the GPU made and what the CPU makes of the same numbers.
#[derive(Default)]
struct Diff {
    sq: f64,
    ref_sq: f64,
    worst: f64,
    count: usize,
}
impl Diff {
    fn add(&mut self, have: f64, want: f64) {
        let d = (have - want).abs();
        self.sq += d * d;
        self.ref_sq += want * want;
        self.worst = self.worst.max(d);
        self.count += 1;
    }
    fn line(&self, name: &str, ms: f64, bytes: f64) {
        let (rms, ref_rms) = ((self.sq / self.count as f64).sqrt(), (self.ref_sq / self.count as f64).sqrt());
        // (A bf16 keeps 8 bits: its rounding alone is an error of about 0.2 % of a number's size.)
        let verdict = if rms.is_finite() && rms < 0.01 * ref_rms { "" } else { "   WRONG" };
        println!("{name:<34} {ms:>8.3} {:>7.0}   {rms:.5}, {:.5}; {ref_rms:.3}{verdict}", bytes / (ms * 1e-3) / 1e9, self.worst);
    }
}

fn arg(name: &str, default: u32) -> u32 {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (tokens, reps) = (arg("--tokens", 4608), arg("--reps", 20));
    let (width, heads, dim) = (3072u32, 24u32, 128u32);
    let (wide, joined) = (9 * width, 4 * width);
    let (t, w) = (tokens as usize, width as usize);
    // `--spv folder` writes the three kernels for a validator and stops before any device is opened.
    let args: Vec<String> = std::env::args().collect();
    if let Some(folder) = args.iter().position(|a| a == "--spv").and_then(|i| args.get(i + 1)) {
        let norm = Norm { tokens, width, elem: Elem::Bf16, mods: Elem::F32, shift_at: 0, scale_at: width, eps: 1e-6 };
        let gated = Gated { tokens, width: 3 * width, stride: wide, a_at: 3 * width, out_stride: joined, out_at: width, elem: Elem::Bf16 };
        let qk = QkRope {
            tokens,
            heads,
            dim,
            stride: wide,
            q_at: 0,
            k_at: width,
            elem: Elem::Bf16,
            scales: Elem::Bf16,
            eps: 1e-6,
            halves: false,
            side: Side::Both,
            turned: dim,
            norm: true,
            position: false,
            codes: false,
        };
        for (name, kernel) in [("norm", norm.kernel()), ("gated", gated.kernel()), ("qk", qk.kernel())] {
            std::fs::write(format!("{folder}/{name}.spv"), bytemuck::cast_slice::<u32, u8>(&kernel.words))?;
        }
        return Ok(());
    }
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    println!("{tokens} tokens of {width}; {reps} runs of each kernel");
    println!("{:<34} {:>8} {:>7}   error against doubles (rms, worst; the results' rms)", "", "ms", "GB/s");
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let floats = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let time = |steps: &[Step]| -> Result<f64> {
        gpu.run(steps, 1)?;
        Ok(gpu.run(steps, reps)?.as_secs_f64() * 1e3 / reps as f64)
    };

    // The norm that opens a block, with the timestep's shift and scale.
    {
        let x_bytes = bf16s(t * w, 3.0, &mut rng);
        let mods: Vec<f32> = (0..2 * w).map(|_| 0.5 * rng.unit()).collect();
        let (x, m, o) = (gpu.buffer(x_bytes.len() as u64)?, gpu.buffer(8 * w as u64)?, gpu.buffer(x_bytes.len() as u64)?);
        gpu.upload(&x, 0, &x_bytes)?;
        gpu.upload(&m, 0, &floats(&mods))?;
        let n = Norm { tokens, width, elem: Elem::Bf16, mods: Elem::F32, shift_at: 0, scale_at: width, eps: 1e-6 };
        let pipeline = gpu.pipeline(&n.kernel())?;
        let ms = time(&[Step { pipeline: &pipeline, buffers: &[&x, &m, &o], groups: n.groups(), offsets: &[], beside: false }])?;
        let mut diff = Diff::default();
        for s in 0..48 {
            let row = if s == 0 { t - 1 } else { rng.below(tokens) };
            let got = gpu.download(&o, (row * w * 2) as u64, (w * 2) as u64)?;
            let v: Vec<f64> = (0..w).map(|i| bf16(&x_bytes, row * w + i)).collect();
            let mean = v.iter().sum::<f64>() / w as f64;
            let var = v.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / w as f64;
            for i in 0..w {
                let want = (v[i] - mean) / (var + 1e-6).sqrt() * (1.0 + mods[w + i] as f64) + mods[i] as f64;
                diff.add(bf16(&got, i), want);
            }
        }
        diff.line("norm, shift and scale", ms, (t * w * 4) as f64);
        gpu.free_pipeline(pipeline);
        for b in [x, m, o] {
            gpu.free(b);
        }
    }

    // What the first layer of a block makes: queries, keys, values, the MLP's two halves.
    let row = wide as usize;
    let x_bytes = bf16s(t * row, 2.0, &mut rng);
    let x = gpu.buffer(x_bytes.len() as u64)?;
    gpu.upload(&x, 0, &x_bytes)?;

    // The gated activation, written beside the attention's place in the second layer's input.
    {
        let o = gpu.buffer((t * joined as usize * 2) as u64)?;
        let g = Gated { tokens, width: 3 * width, stride: wide, a_at: 3 * width, out_stride: joined, out_at: width, elem: Elem::Bf16 };
        let pipeline = gpu.pipeline(&g.kernel())?;
        let ms = time(&[Step { pipeline: &pipeline, buffers: &[&x, &o], groups: g.groups(), offsets: &[], beside: false }])?;
        let (mut diff, n) = (Diff::default(), 3 * w);
        for s in 0..48 {
            let token = if s == 0 { t - 1 } else { rng.below(tokens) };
            let got = gpu.download(&o, (token * joined as usize * 2) as u64, (joined * 2) as u64)?;
            for i in 0..n {
                let (a, b) = (bf16(&x_bytes, token * row + n + i), bf16(&x_bytes, token * row + 2 * n + i));
                diff.add(bf16(&got, w + i), a / (1.0 + (-a).exp()) * b);
            }
        }
        diff.line("gated activation", ms, (t * n * 6) as f64);
        gpu.free_pipeline(pipeline);
        gpu.free(o);
    }

    // Queries and keys normed and turned, in place. Timed first; then on fresh numbers, once, for the check.
    {
        let (d, h) = (dim as usize, heads as usize);
        let scale_bytes = bf16s(2 * d, 1.5, &mut rng);
        let angles: Vec<f32> = (0..t * d / 2).map(|_| 3.0 * rng.unit()).collect();
        let turns: Vec<f32> = angles.iter().flat_map(|a| [a.cos(), a.sin()]).collect();
        let (qs, ks, tb) = (gpu.buffer(2 * d as u64)?, gpu.buffer(2 * d as u64)?, gpu.buffer(4 * turns.len() as u64)?);
        gpu.upload(&qs, 0, &scale_bytes[..2 * d])?;
        gpu.upload(&ks, 0, &scale_bytes[2 * d..])?;
        gpu.upload(&tb, 0, &floats(&turns))?;
        let n = QkRope {
            tokens,
            heads,
            dim,
            stride: wide,
            q_at: 0,
            k_at: width,
            elem: Elem::Bf16,
            scales: Elem::Bf16,
            eps: 1e-6,
            halves: false,
            side: Side::Both,
            turned: dim,
            norm: true,
            position: false,
            codes: false,
        };
        let pipeline = gpu.pipeline(&n.kernel())?;
        let steps = [Step { pipeline: &pipeline, buffers: &[&x, &qs, &ks, &tb], groups: n.groups(), offsets: &[], beside: false }];
        let ms = time(&steps)?;
        gpu.upload(&x, 0, &x_bytes)?;
        gpu.run(&steps, 1)?;
        let mut diff = Diff::default();
        for s in 0..400 {
            let (token, head, which) = if s == 0 { (t - 1, h - 1, 1) } else { (rng.below(tokens), rng.below(heads), s % 2) };
            let at = token * row + which * w + head * d;
            let got = gpu.download(&x, (at * 2) as u64, (d * 2) as u64)?;
            let v: Vec<f64> = (0..d).map(|i| bf16(&x_bytes, at + i)).collect();
            let by = 1.0 / (v.iter().map(|a| a * a).sum::<f64>() / d as f64 + 1e-6).sqrt();
            for p in 0..d / 2 {
                let (a, b) = (v[2 * p] * by * bf16(&scale_bytes, which * d + 2 * p), v[2 * p + 1] * by * bf16(&scale_bytes, which * d + 2 * p + 1));
                let (cos, sin) = (turns[(token * d / 2 + p) * 2] as f64, turns[(token * d / 2 + p) * 2 + 1] as f64);
                diff.add(bf16(&got, 2 * p), a * cos - b * sin);
                diff.add(bf16(&got, 2 * p + 1), a * sin + b * cos);
            }
        }
        diff.line("queries and keys, norm and RoPE", ms, (t * 2 * w * 4) as f64);
        gpu.free_pipeline(pipeline);
        for b in [qs, ks, tb] {
            gpu.free(b);
        }
    }
    // A guided sampling's step on an image's latents (4096 tokens of 128 at 1024 x 1024). Timed first (the state
    // moves at each run); then from the first state, once, for the check: the state in floats, and the next
    // pass's input, which must be that state rounded.
    {
        let numbers = 4096 * 128u32;
        let n = numbers as usize;
        let predictions = bf16s(2 * n, 2.0, &mut rng);
        let state: Vec<f32> = (0..n).map(|_| 3.0 * rng.unit()).collect();
        let (by, guidance) = (-0.0625f32, 4.0f32);
        let (p, s, next, step) = (gpu.buffer(4 * n as u64)?, gpu.buffer(4 * n as u64)?, gpu.buffer(2 * n as u64)?, gpu.buffer(256)?);
        gpu.upload(&p, 0, &predictions)?;
        gpu.upload(&s, 0, &floats(&state))?;
        gpu.upload(&step, 0, &floats(&[by, guidance]))?;
        let g = Guided { numbers, elem: Elem::Bf16, passes: 2 };
        let pipeline = gpu.pipeline(&g.kernel())?;
        let steps = [Step { pipeline: &pipeline, buffers: &[&p, &s, &next, &step], groups: g.groups(), offsets: &[], beside: false }];
        let ms = time(&steps)?;
        gpu.upload(&s, 0, &floats(&state))?;
        gpu.run(&steps, 1)?;
        let (moved, rounded) = (gpu.download(&s, 0, 4 * n as u64)?, gpu.download(&next, 0, 2 * n as u64)?);
        let (mut diff, mut unrounded) = (Diff::default(), 0);
        for (i, got) in moved.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).enumerate() {
            let (without, with) = (bf16(&predictions, i), bf16(&predictions, n + i));
            diff.add(got as f64, state[i] as f64 + by as f64 * (without + guidance as f64 * (with - without)));
            unrounded += (bf16(&rounded, i) != half::bf16::from_f32(got).to_f64()) as usize;
        }
        diff.line("guided step", ms, (n * 14) as f64);
        if unrounded > 0 {
            println!("{unrounded} numbers of the next input are not the state rounded   WRONG");
        }
        gpu.free_pipeline(pipeline);
        // The same step with one pass (a distilled model's): along the prediction alone.
        let g = Guided { numbers, elem: Elem::Bf16, passes: 1 };
        let pipeline = gpu.pipeline(&g.kernel())?;
        let steps = [Step { pipeline: &pipeline, buffers: &[&p, &s, &next, &step], groups: g.groups(), offsets: &[], beside: false }];
        let ms = time(&steps)?;
        gpu.upload(&s, 0, &floats(&state))?;
        gpu.run(&steps, 1)?;
        let (moved, rounded) = (gpu.download(&s, 0, 4 * n as u64)?, gpu.download(&next, 0, 2 * n as u64)?);
        let (mut diff, mut unrounded) = (Diff::default(), 0);
        for (i, got) in moved.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).enumerate() {
            diff.add(got as f64, state[i] as f64 + by as f64 * bf16(&predictions, i));
            unrounded += (bf16(&rounded, i) != half::bf16::from_f32(got).to_f64()) as usize;
        }
        diff.line("plain step", ms, (n * 12) as f64);
        if unrounded > 0 {
            println!("{unrounded} numbers of the next input are not the state rounded   WRONG");
        }
        gpu.free_pipeline(pipeline);
        for b in [p, s, next, step] {
            gpu.free(b);
        }
    }
    // How a product's results are rounded. Each output's weights are one number and zeros, so a result is one
    // product of two bf16, which a float holds whole: what is written must be that float's nearest bf16. (A
    // driver's own conversion may cut toward zero instead; the kernels round before it for that reason.)
    if gpu.caps.coop2.workgroup_scope && gpu.caps.coop2.flexible {
        let (m, n, k) = (256u32, 256u32, 128u32);
        let a = bf16s((m * k) as usize, 2.0, &mut rng);
        let mut weights = vec![0u8; (n * k * 2) as usize];
        for j in 0..n as usize {
            let at = 2 * (j * k as usize + j % k as usize);
            weights[at..at + 2].copy_from_slice(&half::bf16::from_f32(2.0 * rng.unit()).to_bits().to_le_bytes());
        }
        let g = Gemm::new(m, n, k, Elem::Bf16, Tiling::workgroup(128, 128, 128, 64));
        let (ab, wb, cb) = (gpu.buffer(a.len() as u64)?, gpu.buffer(weights.len() as u64)?, gpu.buffer((m * n * 2) as u64)?);
        gpu.upload(&ab, 0, &a)?;
        gpu.upload(&wb, 0, &weights)?;
        let pipeline = gpu.pipeline(&g.kernel())?;
        gpu.run(&[Step { pipeline: &pipeline, buffers: &[&ab, &wb, &cb], groups: g.groups(), offsets: &[], beside: false }], 1)?;
        let c = gpu.download(&cb, 0, (m * n * 2) as u64)?;
        let (mut nearest, mut cut) = (0usize, 0usize);
        for i in 0..m as usize {
            for j in 0..n as usize {
                let at = j % k as usize;
                let exact = (bf16(&a, i * k as usize + at) * bf16(&weights, j * k as usize + at)) as f32;
                let got = bf16(&c, i * n as usize + j);
                nearest += (got == half::bf16::from_f32(exact).to_f64()) as usize;
                cut += (got == f32::from_bits(exact.to_bits() & 0xFFFF_0000) as f64) as usize;
            }
        }
        let all = (m * n) as usize;
        let verdict = if nearest == all { "" } else { "   WRONG" };
        println!("a product's results: {nearest} of {all} are the nearest bf16 ({cut} are the float cut toward zero){verdict}");
        gpu.free_pipeline(pipeline);
        for b in [ab, wb, cb] {
            gpu.free(b);
        }
    }
    gpu.free(x);
    Ok(())
}
