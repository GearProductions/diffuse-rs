//! The attention that computes only the blocks that matter (`diffuse_spirv::sparse`) on the card, against the same
//! written out on the processor, and against the whole attention's time:
//! `cargo run --release -p diffuse-models --example sparse_check [tokens]`.

use anyhow::{Result, ensure};
use diffuse_models::flux2::{from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::sparse::{BLOCK, Sparse};
use diffuse_vk::{Buffer, Gpu, Pipeline, Step};

const DIM: usize = 128;

/// Tokens x 3 x heads x `DIM` numbers: blocks near each other in the row look alike, as a video's do.
fn numbers(tokens: usize, heads: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let width = heads * DIM;
    // A few directions; a block's queries and keys lean on two of them, a token's on noise besides.
    let kinds: Vec<f32> = (0..12 * width).map(|_| next()).collect();
    let mut out = vec![0f32; tokens * 3 * width];
    for t in 0..tokens {
        let block = t / BLOCK as usize;
        for i in 0..width {
            let (a, b) = (kinds[(block / 5 % 12) * width + i], kinds[(block * 7 % 12) * width + i]);
            out[t * 3 * width + i] = 1.1 * a + 0.4 * b + 0.5 * next();
            out[t * 3 * width + width + i] = 1.1 * a + 0.4 * b + 0.5 * next();
            out[t * 3 * width + 2 * width + i] = 0.6 * b + 0.8 * next();
        }
    }
    out.iter_mut().for_each(|v| *v = from_bf16(to_bf16(*v)));
    out
}

/// The kernels' result written out: a head's rows, and how many blocks its rows keep in all.
fn written_out(s: &Sparse, x: &[f32], count: usize, head: usize) -> (Vec<f32>, usize) {
    let (width, size) = (s.heads as usize * DIM, BLOCK as usize);
    let row = |t: usize, at: u32| &x[t * s.stride as usize + at as usize + head * DIM..][..DIM];
    let blocks = count.div_ceil(size);
    let of = |b: usize| b * size..((b + 1) * size).min(count);
    let mean = |at: u32| -> Vec<Vec<f32>> {
        (0..blocks).map(|b| (0..DIM).map(|d| from_bf16(to_bf16(of(b).map(|t| row(t, at)[d]).sum::<f32>() / of(b).len() as f32))).collect()).collect()
    };
    let (mq, mk, mv) = (mean(s.q_at), mean(s.k_at), mean(s.v_at));
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
    let mut out = vec![0f32; s.tokens as usize * DIM];
    let mut kept = 0;
    for i in 0..blocks {
        let scores: Vec<f32> = mk.iter().map(|k| dot(&mq[i], k)).collect();
        let m = scores.iter().sum::<f32>() / blocks as f32;
        let deviation = (scores.iter().map(|v| (v - m).powi(2)).sum::<f32>() / blocks as f32).sqrt();
        let keep: Vec<bool> = scores.iter().enumerate().map(|(j, v)| j == i || *v > m + s.tau * deviation).collect();
        kept += keep.iter().filter(|k| **k).count();
        for t in of(i) {
            let q = row(t, s.q_at);
            let mut all: Vec<(f32, &[f32])> = Vec::new();
            for j in 0..blocks {
                if keep[j] {
                    all.extend(of(j).map(|u| (dot(q, row(u, s.k_at)) * s.scale, row(u, s.v_at))));
                } else {
                    all.push((dot(q, &mk[j]) * s.scale + (of(j).len() as f32).ln(), &mv[j]));
                }
            }
            let largest = all.iter().map(|a| a.0).fold(f32::MIN, f32::max);
            let total: f32 = all.iter().map(|a| (a.0 - largest).exp()).sum();
            for (score, v) in all {
                let weight = (score - largest).exp() / total;
                out[t * DIM..][..DIM].iter_mut().zip(v).for_each(|(o, v)| *o += weight * v);
            }
        }
    }
    let _ = width;
    (out, kept)
}

fn apart(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (a, b) in a.iter().zip(b) {
        d += (*a as f64 - *b as f64).powi(2);
        n += (*b as f64).powi(2);
    }
    (d / n).sqrt()
}

struct Card<'a> {
    gpu: &'a Gpu,
    input: Buffer,
    counts: Buffer,
    out: Buffer,
}

impl Card<'_> {
    /// The four kernels' result, how many blocks are kept, and the milliseconds of each.
    fn sparse(&self, s: &Sparse, count: u32) -> Result<(Vec<f32>, usize, Vec<f64>)> {
        let gpu = self.gpu;
        let pipelines = [s.pool(), s.score(), s.choose(), s.attend()].iter().map(|k| gpu.pipeline(k)).collect::<Result<Vec<Pipeline>>>()?;
        let (means, map) = (gpu.buffer(s.pooled_bytes())?, gpu.buffer(s.map_bytes())?);
        let binds: [&[&Buffer]; 4] =
            [&[&self.input, &means, &self.counts], &[&means, &map], &[&map, &self.counts], &[&self.input, &means, &map, &self.counts, &self.out]];
        let groups = [s.pool_groups(), s.score_groups(), s.choose_groups(), s.attend_groups()];
        let mut took = vec![f64::MAX; 4];
        for _ in 0..3 {
            for i in 0..4 {
                let step = Step { pipeline: &pipelines[i], buffers: binds[i], groups: groups[i], offsets: &[], beside: false };
                took[i] = took[i].min(gpu.run(&[step], 1)?.as_secs_f64() * 1e3);
            }
        }
        let words = gpu.download(&map, 0, map.size)?;
        let words: Vec<u32> = words.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let row = words.len() / (s.heads * s.blocks()) as usize;
        // (Of the blocks of queries that hold a token.)
        let (all, held) = (s.blocks() as usize, count.div_ceil(BLOCK) as usize);
        let kept = words.chunks(row).enumerate().filter(|(i, _)| i % all < held).map(|(_, r)| r[all] as usize).sum();
        let out = self.result(s.tokens, s.heads)?;
        [means, map].into_iter().for_each(|b| gpu.free(b));
        pipelines.into_iter().for_each(|p| gpu.free_pipeline(p));
        Ok((out, kept, took))
    }

    fn whole(&self, s: &Sparse) -> Result<(Vec<f32>, f64)> {
        let a = Attention {
            heads: s.heads,
            tokens: s.tokens,
            dim: s.dim,
            elem: s.elem,
            scale: s.scale,
            stride: s.stride,
            q_at: s.q_at,
            k_at: s.k_at,
            v_at: s.v_at,
            out_stride: s.out_stride,
            out_offset: 0,
            threads: 128,
            rows: 64,
            keys: 64,
            narrow: 64,
            bounded: false,
            shift: 0.0,
            reload: false,
            kv_group: 1,
            causal: false,
            limit: true,
            parts: 1,
            walk: 1,
            kv_tokens: 0,
            kv_stride: 0,
            int8: false,
        };
        let pipeline = self.gpu.pipeline(&a.kernel())?;
        let mut took = f64::MAX;
        for _ in 0..3 {
            let buffers = [&self.input, &self.input, &self.input, &self.out, &self.counts];
            let step = Step { pipeline: &pipeline, buffers: &buffers, groups: a.groups(), offsets: &[], beside: false };
            took = took.min(self.gpu.run(&[step], 1)?.as_secs_f64() * 1e3);
        }
        self.gpu.free_pipeline(pipeline);
        Ok((self.result(s.tokens, s.heads)?, took))
    }

    fn result(&self, tokens: u32, heads: u32) -> Result<Vec<f32>> {
        let bytes = self.gpu.download(&self.out, 0, tokens as u64 * heads as u64 * DIM as u64 * 2)?;
        Ok(bytes.chunks(2).map(|c| from_bf16(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
}

fn run(gpu: &Gpu, heads: u32, tokens: u32, count: u32, taus: &[f32], check: bool) -> Result<()> {
    let width = heads * DIM as u32;
    let sized = |tau: f32| Sparse {
        heads,
        tokens,
        dim: DIM as u32,
        elem: Elem::Bf16,
        scale: (DIM as f32).powf(-0.5),
        stride: 3 * width,
        q_at: 0,
        k_at: width,
        v_at: 2 * width,
        out_stride: width,
        tau,
    };
    let x = numbers(tokens as usize, heads as usize);
    let bytes: Vec<u8> = x.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect();
    let card = Card { gpu, input: gpu.buffer(bytes.len() as u64)?, counts: gpu.buffer(16)?, out: gpu.buffer(bytes.len() as u64 / 3)? };
    gpu.upload(&card.input, 0, &bytes)?;
    gpu.upload(&card.counts, 0, &[count.to_le_bytes(), [0; 4], [0; 4], [0; 4]].concat())?;
    let (whole, dense) = card.whole(&sized(0.0))?;
    let seen = (count as usize) * width as usize;
    println!("{tokens} tokens ({count} counted) of {heads} heads: the whole attention {dense:.2} ms");
    for &tau in taus {
        let s = sized(tau);
        let (ours, kept, took) = card.sparse(&s, count)?;
        let blocks = count.div_ceil(BLOCK) as usize;
        let share = kept as f64 / (heads as usize * blocks * blocks) as f64;
        // (The few tokens of the check are too few to time.)
        let time = if check {
            String::new()
        } else {
            format!(
                " {:.2} ms (means {:.2}, scores {:.2}, choice {:.2}, attention {:.2}),",
                took.iter().sum::<f64>(),
                took[0],
                took[1],
                took[2],
                took[3]
            )
        };
        println!("  tau {tau}: {:.1} % of the blocks kept,{time} {:.4} of rms from the whole", 100.0 * share, apart(&ours[..seen], &whole[..seen]));
        if tau < -100.0 {
            ensure!(share == 1.0 && apart(&ours[..seen], &whole[..seen]) < 0.004, "WRONG: with every block kept, not the whole attention");
        }
        if check {
            let mut of_all = 0;
            for head in 0..heads as usize {
                let (theirs, n) = written_out(&s, &x, count as usize, head);
                let ours: Vec<f32> = (0..count as usize).flat_map(|t| ours[t * width as usize + head * DIM..][..DIM].iter().copied()).collect();
                let far = apart(&ours, &theirs[..count as usize * DIM]);
                println!("    head {head}: {far:.5} of rms from the processor's");
                ensure!(far < 0.004, "WRONG: the card's is not the processor's");
                of_all += n;
            }
            ensure!(kept.abs_diff(of_all) * 500 <= of_all, "WRONG: {kept} blocks kept, {of_all} on the processor");
        }
    }
    [card.input, card.counts, card.out].into_iter().for_each(|b| gpu.free(b));
    Ok(())
}

fn main() -> Result<()> {
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    run(&gpu, 4, 4096, 4001, &[-1e9, 0.0, 1.0, 1.3], true)?;
    let tokens = match std::env::args().nth(1) {
        Some(n) => n.parse::<u32>()?.next_multiple_of(128),
        None => 16384,
    };
    run(&gpu, 32, tokens, tokens, &[-1e9, 0.5, 1.0, 1.3], false)
}
