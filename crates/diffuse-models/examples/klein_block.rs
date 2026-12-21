//! One real block of FLUX.2 Klein, from the model's own weight file, against the reference implementation:
//! `cargo run --release -p diffuse-models --example klein_block -- <weights.safetensors> <reference.safetensors>
//! [--block 0] [--reps 10]`.
//!
//! The reference file is written by PyTorch from the same weights (`scripts/reference/klein_block.py`): a seeded
//! input, the modulation, the angles, the block's result in bf16 as the reference computes it, and the same block
//! in doubles, rounded nowhere. This runs the block's kernels on the input and says how far each result is from
//! the doubles'. It loads the GPU for a few seconds: not for a machine whose GPU drives a display.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{SingleBlock, Slot, single_block_weights};
use diffuse_vk::{Buffer, Gpu, Step};
use diffuse_weights::{Dtype, WeightFile};

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| half::bf16::from_bits(u16::from_le_bytes(*b)).to_f32()).collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The root mean square of `a - b`, and the largest difference.
fn apart(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut sq, mut worst) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        sq += d * d;
        worst = worst.max(d);
    }
    ((sq / a.len() as f64).sqrt(), worst)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number =
        |name: &str, default: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 2, "give the model's weight file, then the reference file");
    let (index, reps) = (number("--block", 0), number("--reps", 10));
    let weights = WeightFile::open(paths[0])?;
    let reference = WeightFile::open(paths[1])?;

    // The reference's input says how many tokens; everything else is checked against the block's sizes.
    let x = reference.get("x").context("the reference file has no input")?;
    ensure!(x.dtype == Dtype::parse("BF16") && x.shape.len() == 2 && x.shape[1] == 3072, "the reference's input is not tokens of 3072 in bf16");
    let tokens = x.shape[0] as u32;
    let query_scales = bf16s(weights.bytes(&single_block_weights(index)[2].1)?);
    let key_scales = bf16s(weights.bytes(&single_block_weights(index)[3].1)?);
    let bound = SingleBlock::klein(tokens, false).score_bound(&query_scales, &key_scales);
    let block = SingleBlock::klein(tokens, bound < SingleBlock::BOUNDED_UNDER);
    let (w, d) = (block.width as usize, block.dim() as usize);

    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    println!(
        "single-stream block {index} of {}, {tokens} tokens; scores under {bound:.1}: the softmax {}",
        weights.path().display(),
        if block.bounded { "needs no largest score" } else { "keeps a largest score" }
    );

    // The modulation as the block reads it (shift, scale, gate), and the angles as turns (cos, sin).
    let mods: Vec<u8> = ["shift", "scale", "gate"].iter().map(|n| reference.bytes(n)).collect::<Result<Vec<_>>>()?.concat();
    let turns: Vec<u8> = f32s(reference.bytes("angles")?).iter().flat_map(|a| [a.cos().to_le_bytes(), a.sin().to_le_bytes()]).flatten().collect();
    ensure!(turns.len() == tokens as usize * d * 4, "the reference's angles are not one for each pair of a head's numbers");
    let mut buffers: HashMap<Slot, Buffer> = HashMap::new();
    let mut give = |slot: Slot, bytes: &[u8]| -> Result<()> {
        ensure!(bytes.len() as u64 == block.bytes(slot), "{slot:?} holds {} bytes, the block expects {}", bytes.len(), block.bytes(slot));
        let b = gpu.buffer(bytes.len() as u64)?;
        gpu.upload(&b, 0, bytes)?;
        buffers.insert(slot, b);
        Ok(())
    };
    let loading = std::time::Instant::now();
    for (slot, name) in single_block_weights(index) {
        let tensor = weights.get(&name).with_context(|| format!("the weight file has no {name}"))?;
        ensure!(tensor.dtype == Dtype::parse("BF16"), "{name} is not bf16");
        give(slot, weights.bytes(&name)?)?;
    }
    println!("weights to the card: {:.2} s", loading.elapsed().as_secs_f64());
    give(Slot::Input, reference.bytes("x")?)?;
    give(Slot::Mods, &mods)?;
    give(Slot::Turns, &turns)?;
    for slot in SingleBlock::WRITTEN {
        buffers.insert(slot, gpu.buffer(block.bytes(slot))?);
    }

    let parts = block.parts();
    let pipelines = parts.iter().map(|p| gpu.pipeline(&p.kernel)).collect::<Result<Vec<_>>>()?;
    let bound_buffers: Vec<Vec<&Buffer>> = parts.iter().map(|p| p.buffers.iter().map(|s| &buffers[s]).collect()).collect();
    let steps: Vec<Step> = (0..parts.len())
        .map(|i| Step { pipeline: &pipelines[i], buffers: &bound_buffers[i], groups: parts[i].groups, offsets: &[], beside: false })
        .collect();
    gpu.run(&steps, 1)?;
    let ours = bf16s(&gpu.download(&buffers[&Slot::Output], 0, block.bytes(Slot::Output))?);

    let theirs = bf16s(reference.bytes("out")?);
    let exact = f32s(reference.bytes("exact")?);
    ensure!(
        ours.len() == exact.len() && theirs.len() == exact.len() && ours.len() == tokens as usize * w,
        "the reference's results are not the block's size"
    );
    let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
    let ((us, us_worst), (them, them_worst), (between, _)) = (apart(&ours, &exact), apart(&theirs, &exact), apart(&ours, &theirs));
    println!("the block's result, of rms {size:.4}, against the same block in doubles:");
    println!("  diffuse-rs      error {us:.5} (worst {us_worst:.4})");
    println!("  PyTorch, bf16   error {them:.5} (worst {them_worst:.4})");
    println!("  diffuse-rs against PyTorch: {between:.5}");
    let verdict = if us.is_finite() && us < 0.01 * size && us <= 1.5 * them { "right" } else { "WRONG" };
    println!("{verdict}");

    // Settled: the median of five runs after a second and a half of the same work.
    let run = || -> Result<f64> { Ok(gpu.run(&steps, reps)?.as_secs_f64() * 1e3 / reps as f64) };
    let start = std::time::Instant::now();
    while start.elapsed().as_secs_f64() < 1.5 {
        run()?;
    }
    let mut all = (0..5).map(|_| run()).collect::<Result<Vec<f64>>>()?;
    all.sort_by(f64::total_cmp);
    println!("the block: {:.3} ms settled ({:.0} TFLOPS)", all[2], block.flops() / (all[2] * 1e-3) / 1e12);

    drop(steps);
    drop(bound_buffers);
    for p in pipelines {
        gpu.free_pipeline(p);
    }
    for (_, b) in buffers {
        gpu.free(b);
    }
    Ok(())
}
