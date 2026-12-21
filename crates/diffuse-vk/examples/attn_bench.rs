//! Attention in one kernel on the matrix units, timed and checked:
//! `cargo run --release -p diffuse-vk --example attn_bench -- [--heads 24] [--tokens 4608] [--dim 128] [--reps 20]
//! [--elem bf16|f16] [--tile threads,rows,keys] [--sharp 4] [--parts 1] [--int8]`.
//!
//! The sizes are those of FLUX.2 Klein at 1024 x 1024 (4096 image tokens and 512 of text, 24 heads of 128). Rows of
//! the result are compared with a softmax made on the CPU in doubles. `--sharp` multiplies the usual scale
//! (`1 / sqrt(dim)`), so that random numbers give weights as uneven as a model's. It loads the GPU fully for a few
//! seconds: not for a machine whose GPU drives a display that must stay up.
//!
//! `--int8` gives the kernel the queries and keys as bytes, each token's head scaled by its largest number, and the
//! check is still against the numbers before they were bytes.

use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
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
}

/// `count` numbers of a 16-bit type as bytes for the GPU, and as doubles for the check.
fn fill(elem: Elem, count: usize, rng: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(count * 2);
    let mut values = Vec::with_capacity(count);
    for _ in 0..count {
        let (bits, value) = match elem {
            Elem::F16 => {
                let h = half::f16::from_f32(rng.unit());
                (h.to_bits(), h.to_f64())
            }
            _ => {
                let h = half::bf16::from_f32(rng.unit());
                (h.to_bits(), h.to_f64())
            }
        };
        bytes.extend_from_slice(&bits.to_le_bytes());
        values.push(value);
    }
    (bytes, values)
}

fn read(elem: Elem, bytes: &[u8], at: usize) -> f64 {
    let bits = u16::from_le_bytes([bytes[2 * at], bytes[2 * at + 1]]);
    if elem == Elem::F16 { half::f16::from_bits(bits).to_f64() } else { half::bf16::from_bits(bits).to_f64() }
}

fn text(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn arg(name: &str, default: u32) -> u32 {
    text(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (heads, tokens, dim, reps) = (arg("--heads", 24), arg("--tokens", 4608), arg("--dim", 128), arg("--reps", 20));
    let elem = if text("--elem").as_deref() == Some("f16") { Elem::F16 } else { Elem::Bf16 };
    let sharp: f32 = text("--sharp").and_then(|v| v.parse().ok()).unwrap_or(4.0);
    let tile: Vec<u32> = text("--tile").map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_default();
    let (threads, rows, keys) = if tile.len() == 3 { (tile[0], tile[1], tile[2]) } else { (128, 64, 64) };
    // `--parts n`: a head is n times `dim` wide, the kernel's matrices `dim` a side (Ideogram's heads of 256 as two
    // of 128).
    let parts = arg("--parts", 1);
    let wide = parts * dim;
    let scale = sharp / (wide as f32).sqrt();
    // `--narrow n`: the columns of the matrices holding one number a query; `--bounded`: no largest score (the
    // scores here are under `sharp * sqrt(dim)`); `--reload`: queries read again at every block of keys.
    let flag = |name: &str| std::env::args().any(|a| a == name);
    let (narrow, bounded, reload) = (arg("--narrow", keys), flag("--bounded"), flag("--reload"));
    let int8 = flag("--int8");

    let a = Attention {
        heads,
        tokens,
        dim,
        elem,
        scale,
        stride: heads * wide,
        q_at: 0,
        k_at: 0,
        v_at: 0,
        out_stride: heads * wide,
        out_offset: 0,
        threads,
        rows,
        keys,
        narrow,
        bounded,
        // `--shift s`: bounded weights are `exp(score - s)`.
        shift: text("--shift").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        reload,
        kv_group: 1,
        causal: false,
        limit: false,
        parts,
        // `--walk n`: the keys are walked in a whole number of n blocks.
        walk: arg("--walk", 1),
        kv_tokens: 0,
        kv_stride: 0,
        int8,
    };
    // `--spv file` writes the kernel for a validator and stops before any device is opened.
    if let Some(path) = text("--spv") {
        std::fs::write(&path, bytemuck::cast_slice::<u32, u8>(&a.kernel().words))?;
        println!("the kernel is in {path}");
        return Ok(());
    }

    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    // Two products of tokens x tokens x dim a head: the scores, and the weights times the values.
    let flop = 4.0 * heads as f64 * tokens as f64 * tokens as f64 * wide as f64;
    println!("{heads} heads, {tokens} tokens of {wide} ({parts} x {dim}), {elem:?}: {:.1} GFLOP an attention, {reps} a run", flop / 1e9);

    let count = (heads * tokens * wide) as usize;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (q_bytes, q_vals) = fill(elem, count, &mut rng);
    let (mut k_bytes, k_vals) = fill(elem, count, &mut rng);
    let (mut v_bytes, v_vals) = fill(elem, count, &mut rng);
    // The padding a block of keys past the last token reads: ones, so that a key wrongly used would show.
    let one = if elem == Elem::F16 { half::f16::from_f32(1.0).to_bits() } else { half::bf16::from_f32(1.0).to_bits() };
    for _ in 0..a.slack().max(keys) * heads * wide {
        k_bytes.extend_from_slice(&one.to_le_bytes());
        v_bytes.extend_from_slice(&one.to_le_bytes());
    }
    let (q, k, v) = (gpu.buffer(q_bytes.len() as u64)?, gpu.buffer(k_bytes.len() as u64)?, gpu.buffer(v_bytes.len() as u64)?);
    let o = gpu.buffer(count as u64 * 2)?;
    gpu.upload(&v, 0, &v_bytes)?;
    // With bytes: each token's head divided by its largest number over 127, rounded; the scales beside.
    let bytes = |values: &[f64], rows: usize| -> (Vec<u8>, Vec<u8>) {
        let mut codes = vec![0u8; rows * wide as usize * heads as usize];
        let mut scales = Vec::new();
        for (r, head) in values.chunks(wide as usize).enumerate().take(rows * heads as usize) {
            let largest = head.iter().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-30);
            let by = largest / 127.0;
            for (c, x) in head.iter().enumerate() {
                codes[r * wide as usize + c] = ((x / by).round().clamp(-127.0, 127.0) as i8) as u8;
            }
            scales.extend_from_slice(&(by as f32).to_le_bytes());
        }
        (codes, scales)
    };
    let mut held = Vec::new();
    if int8 {
        let rows = (tokens + a.slack().max(keys)) as usize;
        let (q_codes, q_scales) = bytes(&q_vals, tokens as usize);
        let (mut k_codes, mut k_scales) = bytes(&k_vals, tokens as usize);
        // (The keys past the last read as ones, scale 1.)
        k_codes.resize(rows * (heads * wide) as usize, 1);
        while k_scales.len() < rows * heads as usize * 4 {
            k_scales.extend_from_slice(&1f32.to_le_bytes());
        }
        let (qc, kc) = (gpu.buffer(q_codes.len() as u64)?, gpu.buffer(k_codes.len() as u64)?);
        let (qs, ks) = (gpu.buffer(q_scales.len() as u64)?, gpu.buffer(k_scales.len() as u64)?);
        gpu.upload(&qc, 0, &q_codes)?;
        gpu.upload(&kc, 0, &k_codes)?;
        gpu.upload(&qs, 0, &q_scales)?;
        gpu.upload(&ks, 0, &k_scales)?;
        held = vec![qc, kc, qs, ks];
    } else {
        gpu.upload(&q, 0, &q_bytes)?;
        gpu.upload(&k, 0, &k_bytes)?;
    }

    let pipeline = gpu.pipeline(&a.kernel())?;
    let binds: Vec<&diffuse_vk::Buffer> = if int8 { vec![&held[0], &held[1], &v, &o, &held[2], &held[3]] } else { vec![&q, &k, &v, &o] };
    let steps = [Step { pipeline: &pipeline, buffers: &binds, groups: a.groups(), offsets: &[], beside: false }];
    let first = gpu.run(&steps, 1)?;
    println!("the first run: {:.1} ms", first.as_secs_f64() * 1e3);
    let took = gpu.run(&steps, reps)?;
    let ms = took.as_secs_f64() * 1e3 / reps as f64;

    // Rows of the result against the CPU's: the first and last query of the first and last head, then at random.
    let got = gpu.download(&o, 0, o.size)?;
    let (t, d) = (tokens as usize, wide as usize);
    let (mut sq, mut worst, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
    let samples = 48;
    for s in 0..samples {
        let (head, row) = match s {
            0 => (0, 0),
            1 => (0, t - 1),
            2 => (heads as usize - 1, 0),
            3 => (heads as usize - 1, t - 1),
            _ => ((rng.next() % heads as u64) as usize, (rng.next() % tokens as u64) as usize),
        };
        let at = |token: usize| (token * heads as usize + head) * d;
        let query = &q_vals[at(row)..at(row) + d];
        let scores: Vec<f64> = (0..t).map(|j| scale as f64 * (0..d).map(|x| query[x] * k_vals[at(j) + x]).sum::<f64>()).collect();
        let largest = scores.iter().cloned().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
        let total: f64 = weights.iter().sum();
        for x in 0..d {
            let want: f64 = (0..t).map(|j| weights[j] * v_vals[at(j) + x]).sum::<f64>() / total;
            let have = read(elem, &got, row * (heads as usize * d) + head * d + x);
            let diff = (have - want).abs();
            sq += diff * diff;
            ref_sq += want * want;
            worst = worst.max(diff);
        }
    }
    let n = (samples * d) as f64;
    let (rms, ref_rms) = ((sq / n).sqrt(), (ref_sq / n).sqrt());
    let verdict = if rms.is_finite() && rms < 0.05 * ref_rms { "" } else { "   WRONG" };
    println!("{:<28} {:>8} {:>7}   error against doubles (rms, worst; the results' rms)", "threads: queries x keys, row", "ms", "TFLOPS");
    println!(
        "{:<28} {ms:>8.3} {:>7.1}   {rms:.5}, {worst:.5}; {ref_rms:.4}{verdict}",
        format!(
            "{threads}: {rows} x {keys}, {narrow}{}{}{}",
            if bounded { " b" } else { "" },
            if reload { " r" } else { "" },
            if int8 { " i8" } else { "" }
        ),
        flop / (ms * 1e-3) / 1e12
    );
    gpu.free_pipeline(pipeline);
    for b in [q, k, v, o].into_iter().chain(held) {
        gpu.free(b);
    }
    Ok(())
}
