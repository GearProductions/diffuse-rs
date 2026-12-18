//! FLUX.2 Klein's text encoder (or Z-Image's: the same Qwen3-4B, its state after layer 35, when the reference file
//! says `model: z-image`) on the model's own weight file, against the reference implementation:
//! `cargo run --release -p diffuse-models --example qwen3_states -- <qwen_3_4b.safetensors> <reference.safetensors>
//! [--reps 10] [--threads 8]`.
//!
//! The reference file is written by `transformers` under PyTorch (`scripts/reference/qwen3_states.py`): a prompt,
//! its ids, the states Klein reads in bf16 as the reference computes them, and the same in f32. This makes the
//! ids from the prompt with the engine's own tokenizer, runs the 27 layers the states need, and says how far
//! each result is from the f32 one, then times it. It loads the GPU for a few seconds and holds 6 GB of its
//! memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::SingleBlock;
use diffuse_models::load;
use diffuse_models::qwen3::{Qwen3, Size};
use diffuse_spirv::plan::Kind;
use diffuse_text::Tokenizer;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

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
    ((sq / a.len().max(1) as f64).sqrt(), worst)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number =
        |name: &str, default: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 2, "give the text encoder's weight file, then the reference file");
    let (reps, threads) = (number("--reps", 10), number("--threads", 8) as usize);
    let weights = WeightFile::open(paths[0])?;
    let reference = WeightFile::open(paths[1])?;

    // The prompt, through the engine's tokenizer: the ids must be the reference's.
    let prompt = reference.metadata().get("prompt").context("the reference file does not say its prompt")?;
    let their_ids: Vec<u32> = reference.bytes("ids")?.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b) as u32).collect();
    let tokens = their_ids.len() as u32;
    // FLUX.2 Klein's three states, or Z-Image's one (the reference says which it wrote).
    let z_image = reference.metadata().get("model").is_some_and(|m| m == "z-image");
    let tokenizer = Tokenizer::qwen3()?;
    let (ids, mask) = match z_image {
        true => tokenizer.pad_to(tokenizer.encode_z_image(prompt), tokens as usize),
        false => tokenizer.encode_klein(prompt, tokens as usize),
    };
    let count = mask.iter().sum::<u32>();
    let states = if z_image { Qwen3::Z_IMAGE } else { Qwen3::KLEIN };
    println!("\"{prompt}\": {count} tokens, padded to {tokens}; ids {}", if ids == their_ids { "as the reference's" } else { "NOT the reference's" });
    ensure!(ids == their_ids, "the tokenizer's ids differ from the reference's");

    let mut bound = 0f32;
    let layout = Qwen3 { tokens, bounded: false, states, size: Size::QWEN3_4B };
    for (queries, keys) in layout.attention_scales() {
        bound =
            bound.max(SingleBlock::klein(128, false).score_bound(&Qwen3::numbers(weights.bytes(&queries)?), &Qwen3::numbers(weights.bytes(&keys)?)));
    }
    // Opened first: the products' walks are written for this card as the plan is made (`Gpu::rolled_walks`).
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let plan = Qwen3 { bounded: bound < SingleBlock::BOUNDED_UNDER, ..layout }.plan();
    let flops = plan.flops();
    let (held, written, given) = (plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output), plan.bytes(Kind::Input));

    println!("Qwen3-4B's first {} layers, {tokens} tokens: {:.2} TFLOP of products; scores under {bound:.1}", layout.layers(), flops / 1e12);
    println!("{} kernels compiled for {} runs", plan.kernels.len(), plan.calls.len());
    println!("memory: {} MB of weights, {} MB of inputs, {} MB written (the results among it)", held >> 20, given >> 20, written >> 20);
    let loaded = gpu.load(plan)?;
    println!("buffers: {:.2} s; kernels: {:.2} s", loaded.allocating.as_secs_f64(), loaded.compiling.as_secs_f64());

    let result = (|| -> Result<()> {
        println!("weights to the card: {}", load::weights(&gpu, &loaded, &weights, threads)?);
        let embeddings = Qwen3::embeddings(&ids, weights.bytes("model.embed_tokens.weight")?);
        let turns: Vec<u8> = Qwen3::turns(tokens).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "embeddings", &embeddings)?;
        gpu.fill(&loaded, "turns", &turns)?;
        gpu.fill(&loaded, "prompt", &count.to_le_bytes())?;

        let all = 0..loaded.plan.calls.len();
        gpu.run_plan(&loaded, all.clone(), 1)?;
        let read = states.iter().map(|n| gpu.read(&loaded, &format!("states.{n}"))).collect::<Result<Vec<_>>>()?;
        let ours = Qwen3::numbers(&match &read[..] {
            [a, b, c] => Qwen3::context([a, b, c]),
            _ => read.concat(),
        });
        let theirs = Qwen3::numbers(reference.bytes("states")?);
        let exact = f32s(reference.bytes("exact")?);
        ensure!(ours.len() == exact.len() && theirs.len() == exact.len(), "the reference's states are not the encoder's size");
        // All the tokens, then the prompt's alone: Klein reads the padding's states too, Z-Image not.
        let row = states.len() * Qwen3::WIDTH as usize;
        let mut right = true;
        for (what, end) in [("all the tokens", tokens as usize * row), ("the prompt's tokens", count as usize * row)] {
            let (ours, theirs, exact) = (&ours[..end], &theirs[..end], &exact[..end]);
            let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
            let ((us, us_worst), (them, them_worst), (between, _)) = (apart(ours, exact), apart(theirs, exact), apart(ours, theirs));
            println!("the states of {what}, of rms {size:.3}, against the same in f32:");
            println!("  diffuse-rs      error {us:.5} (worst {us_worst:.3})");
            println!("  PyTorch, bf16   error {them:.5} (worst {them_worst:.3})");
            println!("  diffuse-rs against PyTorch: {between:.5}");
            // (Z-Image reads the prompt's tokens alone: the padding's states are said, not judged.)
            if !(z_image && end != count as usize * row) {
                right &= us.is_finite() && us < 0.05 * size && us <= 1.5 * them;
            }
        }
        println!("{}", if right { "right" } else { "WRONG" });

        // Settled: the median of five runs after two seconds of the same work.
        let run = || -> Result<f64> { Ok(gpu.run_plan(&loaded, all.clone(), reps)?.as_secs_f64() * 1e3 / reps as f64) };
        let start = std::time::Instant::now();
        while start.elapsed().as_secs_f64() < 2.0 {
            run()?;
        }
        let mut times = (0..5).map(|_| run()).collect::<Result<Vec<f64>>>()?;
        times.sort_by(f64::total_cmp);
        println!("the encoder: {:.2} ms settled ({:.0} TFLOPS)", times[2], flops / (times[2] * 1e-3) / 1e12);
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
