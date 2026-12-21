//! One whole block of a transformer, kernel after kernel in one submission, timed and checked:
//! `cargo run --release -p diffuse-models --example block_bench -- [--tokens 4608] [--reps 20] [--bounded]`.
//!
//! The block is the single-stream block of FLUX.2 Klein (`diffuse_models::flux2`) with random weights. With 512
//! tokens or fewer, rows of the result are compared with the same block computed on the CPU in doubles, rounded
//! to bf16 where the kernels round, and again rounded as often as the reference implementation rounds. It loads
//! the GPU fully for a few seconds: not for a machine whose GPU drives a display that must stay up.

use std::collections::HashMap;

use anyhow::{Result, ensure};
use diffuse_models::flux2::{SingleBlock, Slot};
use diffuse_vk::{Buffer, Gpu, Step};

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

/// A number as a bf16 holds it.
fn r(v: f64) -> f64 {
    half::bf16::from_f32(v as f32).to_f64()
}

/// `count` numbers in -`size` to `size`, as a bf16 holds them.
fn numbers(count: usize, size: f32, rng: &mut Rng) -> Vec<f32> {
    (0..count).map(|_| half::bf16::from_f32(size * rng.unit()).to_f32()).collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `a` (rows of `k`) times the rows `outs` of `w` (rows of `k`), rounded to bf16 or not, on every core.
fn linear(a: &[f64], w: &[f32], k: usize, outs: std::ops::Range<usize>, round: bool) -> Vec<f64> {
    let n = outs.len();
    let mut c = vec![0.0f64; a.len() / k * n];
    let threads = std::thread::available_parallelism().map_or(8, |p| p.get());
    let rows_each = (a.len() / k).div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk, rows) in c.chunks_mut(rows_each * n).zip(a.chunks(rows_each * k)) {
            let outs = outs.clone();
            scope.spawn(move || {
                for (c_row, a_row) in chunk.chunks_mut(n).zip(rows.chunks(k)) {
                    for (c, o) in c_row.iter_mut().zip(outs.clone()) {
                        let sum = a_row.iter().zip(&w[o * k..(o + 1) * k]).map(|(x, y)| x * *y as f64).sum();
                        *c = if round { r(sum) } else { sum };
                    }
                }
            });
        }
    });
    c
}

fn arg(name: &str, default: u32) -> u32 {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() -> Result<()> {
    let (tokens, reps) = (arg("--tokens", 4608), arg("--reps", 20));
    let bounded = std::env::args().any(|a| a == "--bounded");
    let block = SingleBlock::klein(tokens, bounded);
    let (width, heads, dim) = (block.width, block.heads, block.dim());
    let (wide, joined) = (9 * width, 4 * width);
    let (t, w, d) = (tokens as usize, width as usize, dim as usize);

    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let x = numbers(t * w, 3.0, &mut rng);
    // Shift, scale and gate.
    let mods = numbers(3 * w, 0.5, &mut rng);
    let w1 = numbers(wide as usize * w, 0.03, &mut rng);
    let w2 = numbers(w * joined as usize, 0.02, &mut rng);
    let scales = numbers(2 * d, 1.5, &mut rng);
    let turns: Vec<f32> = (0..t * d / 2).map(|_| (3.0 * rng.unit()).sin_cos()).flat_map(|(sin, cos)| [cos, sin]).collect();
    let bound = block.score_bound(&scales[..d], &scales[d..]);
    ensure!(!bounded || bound < SingleBlock::BOUNDED_UNDER, "the scores may reach {bound}: too large for the bounded softmax");

    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let flop = block.flops();
    println!("{tokens} tokens of {width}, {heads} heads: {:.0} GFLOP of products a block; scores under {bound:.1}", flop / 1e9);
    let mut buffers: HashMap<Slot, Buffer> = HashMap::new();
    let given: [(Slot, Vec<u8>); 7] = [
        (Slot::Input, bf16_bytes(&x)),
        (Slot::Mods, bf16_bytes(&mods)),
        (Slot::First, bf16_bytes(&w1)),
        (Slot::Second, bf16_bytes(&w2)),
        (Slot::QueryScale, bf16_bytes(&scales[..d])),
        (Slot::KeyScale, bf16_bytes(&scales[d..])),
        (Slot::Turns, f32_bytes(&turns)),
    ];
    for (slot, bytes) in &given {
        ensure!(bytes.len() as u64 == block.bytes(*slot), "{slot:?} is not the size the block expects");
        let b = gpu.buffer(bytes.len() as u64)?;
        gpu.upload(&b, 0, bytes)?;
        buffers.insert(*slot, b);
    }
    for slot in SingleBlock::WRITTEN {
        buffers.insert(slot, gpu.buffer(block.bytes(slot))?);
    }
    // What the block holds in the card's memory: its weights, and what it writes on the way to its result.
    let mb = |slots: &[Slot]| slots.iter().map(|s| block.bytes(*s)).sum::<u64>() as f64 / (1 << 20) as f64;
    println!(
        "memory: {:.0} MB of weights, {:.0} MB of input, {:.0} MB written (the result among it)",
        mb(&[Slot::Mods, Slot::First, Slot::Second, Slot::QueryScale, Slot::KeyScale, Slot::Turns]),
        mb(&[Slot::Input]),
        mb(&SingleBlock::WRITTEN)
    );
    let parts = block.parts();
    let pipelines = parts.iter().map(|p| gpu.pipeline(&p.kernel)).collect::<Result<Vec<_>>>()?;
    let bound_buffers: Vec<Vec<&Buffer>> = parts.iter().map(|p| p.buffers.iter().map(|s| &buffers[s]).collect()).collect();
    let steps: Vec<Step> = (0..parts.len())
        .map(|i| Step { pipeline: &pipelines[i], buffers: &bound_buffers[i], groups: parts[i].groups, offsets: &[], beside: false })
        .collect();

    // The card runs faster for a moment after resting, then settles at its power limit: a time is taken fresh
    // (the first run) and settled (the median of five runs after a second and a half of the same work).
    let run = |steps: &[Step]| -> Result<f64> { Ok(gpu.run(steps, reps)?.as_secs_f64() * 1e3 / reps as f64) };
    let settled = |steps: &[Step]| -> Result<f64> {
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f64() < 1.5 {
            run(steps)?;
        }
        let mut all = (0..5).map(|_| run(steps)).collect::<Result<Vec<f64>>>()?;
        all.sort_by(f64::total_cmp);
        Ok(all[2])
    };
    gpu.run(&steps, 1)?;
    let fresh = run(&steps)?;
    let whole = settled(&steps)?;
    println!("{:<36} {whole:>8.3} ms settled ({:.0} TFLOPS), {fresh:.3} ms fresh", "the block", flop / (whole * 1e-3) / 1e12);
    // What each kernel adds to the kernels before it, settled: the least of five runs, because a chain cut short
    // after some kernels runs many times slower for a few runs on driver 621.61 (the whole block never did).
    let least = |steps: &[Step]| -> Result<f64> {
        settled(steps)?;
        Ok((0..5).map(|_| run(steps)).collect::<Result<Vec<f64>>>()?.into_iter().fold(f64::MAX, f64::min))
    };
    let mut before = 0.0;
    for i in 0..steps.len() {
        let chain = least(&steps[..=i])?;
        println!("  {:<34} {:>8.3} ms", parts[i].name, chain - before);
        before = chain;
    }

    if tokens <= 512 {
        gpu.run(&steps, 1)?;
        let got = gpu.download(&buffers[&Slot::Output], 0, block.bytes(Slot::Output))?;
        let have = |at: usize| half::bf16::from_bits(u16::from_le_bytes([got[2 * at], got[2 * at + 1]])).to_f64();
        // The same block on the CPU, for every token up to the keys and values and for a few tokens after that.
        let mut xn = vec![0.0f64; t * w];
        for (row, out) in x.chunks(w).zip(xn.chunks_mut(w)) {
            let mean = row.iter().map(|v| *v as f64).sum::<f64>() / w as f64;
            let var = row.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / w as f64;
            for i in 0..w {
                out[i] = r((row[i] as f64 - mean) / (var + 1e-6).sqrt() * (1.0 + mods[w + i] as f64) + mods[i] as f64);
            }
        }
        // A head's numbers normed, scaled and turned by its token's angles.
        let ready = |v: &mut [f64], token: usize, which: usize| {
            for head in v.chunks_mut(d) {
                let by = 1.0 / (head.iter().map(|a| a * a).sum::<f64>() / d as f64 + 1e-6).sqrt();
                for p in 0..d / 2 {
                    let (a, b) = (head[2 * p] * by * scales[which * d + 2 * p] as f64, head[2 * p + 1] * by * scales[which * d + 2 * p + 1] as f64);
                    let (cos, sin) = (turns[token * d + 2 * p] as f64, turns[token * d + 2 * p + 1] as f64);
                    (head[2 * p], head[2 * p + 1]) = (r(a * cos - b * sin), r(a * sin + b * cos));
                }
            }
        };
        let mut keys_values = linear(&xn, &w1, w, w..3 * w, true);
        for (token, row) in keys_values.chunks_mut(2 * w).enumerate() {
            ready(&mut row[..w], token, 1);
        }
        // Two references. The kernels round the MLP's pairs and the block's result once each; the reference
        // implementation also rounds the MLP's two halves and the second layer's result on the way.
        let (mut sq, mut ref_sq, mut worst, mut sq_often) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let sampled = [0, 1, t / 2 + 7, t - 1];
        for token in sampled {
            let mut queries = linear(&xn[token * w..(token + 1) * w], &w1, w, 0..w, true);
            ready(&mut queries, token, 0);
            let mlp = linear(&xn[token * w..(token + 1) * w], &w1, w, 3 * w..9 * w, false);
            let mut join = vec![0.0f64; 4 * w];
            for head in 0..heads as usize {
                let q = &queries[head * d..(head + 1) * d];
                let key = |j: usize| &keys_values[j * 2 * w + head * d..][..d];
                let scores: Vec<f64> = (0..t).map(|j| q.iter().zip(key(j)).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt()).collect();
                let top = scores.iter().cloned().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for i in 0..d {
                    join[head * d + i] = r((0..t).map(|j| weights[j] * keys_values[j * 2 * w + w + head * d + i]).sum::<f64>() / total);
                }
            }
            let mut join_often = join.clone();
            for i in 0..3 * w {
                let (a, b) = (mlp[i], mlp[3 * w + i]);
                join[w + i] = r(a / (1.0 + (-a).exp()) * b);
                let (a, b) = (r(a), r(b));
                join_often[w + i] = r(r(a / (1.0 + (-a).exp())) * b);
            }
            let y2 = linear(&join, &w2, 4 * w, 0..w, false);
            let y2_often = linear(&join_often, &w2, 4 * w, 0..w, true);
            for i in 0..w {
                let gate = mods[2 * w + i] as f64;
                let want = r(x[token * w + i] as f64 + gate * y2[i]);
                let diff = (have(token * w + i) - want).abs();
                sq += diff * diff;
                ref_sq += want * want;
                worst = worst.max(diff);
                sq_often += (have(token * w + i) - r(x[token * w + i] as f64 + r(gate * y2_often[i]))).powi(2);
            }
        }
        let n = (sampled.len() * w) as f64;
        let (rms, ref_rms) = ((sq / n).sqrt(), (ref_sq / n).sqrt());
        let verdict = if rms.is_finite() && rms < 0.02 * ref_rms { "right" } else { "WRONG" };
        println!("against the CPU in doubles, {} rows: error {rms:.5} (worst {worst:.5}) of results of rms {ref_rms:.3}: {verdict}", sampled.len());
        println!("against the CPU rounding as often as the reference implementation: error {:.5}", (sq_often / n).sqrt());
    }
    for p in pipelines {
        gpu.free_pipeline(p);
    }
    for (_, b) in buffers {
        gpu.free(b);
    }
    Ok(())
}
