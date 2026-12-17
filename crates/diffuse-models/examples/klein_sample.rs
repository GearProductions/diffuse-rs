//! A whole sampling of FLUX.2 Klein 4B (base) from a prompt to the final latents, against the reference:
//! `cargo run --release -p diffuse-models --example klein_sample -- <qwen_3_4b.safetensors>
//! <flux-2-klein-base-4b.safetensors> <reference.safetensors> [--threads 8] [--their-states]`.
//!
//! The reference file is written by PyTorch (`scripts/reference/klein_sample.py`): a prompt, the noise, the
//! timesteps, the final latents of the published model's guided sampling in bf16, and the same sampling in f32.
//! This makes the prompt's and the empty prompt's states with the engine's text encoder, frees it, loads the
//! transformer and runs the same steps (each one submission: the two passes of a guided step together), then says
//! how far the final latents are from the f32 ones and what each part took. `--their-states` samples from the
//! reference's states instead of the engine's own. It loads the GPU for half a minute and holds up to 8 GB of
//! its memory: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, ensure};
use diffuse_models::flux2::{Klein, SingleBlock, TimeIn, to_bf16};
use diffuse_models::load;
use diffuse_models::qwen3::Qwen3;
use diffuse_spirv::plan::Kind;
use diffuse_text::Tokenizer;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

/// The root mean square of `a - b`.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64).sqrt()
}

/// The states Klein reads of each prompt, one prompt after the other, by the engine's text encoder; the encoder
/// is loaded for this and freed after.
fn states(gpu: &Gpu, file: &WeightFile, prompts: &[&str], tokens: u32, threads: usize) -> Result<Vec<u8>> {
    let start = Instant::now();
    let mut bound = 0f32;
    for (queries, keys) in Qwen3::attention_scales() {
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&Qwen3::numbers(file.bytes(&queries)?), &Qwen3::numbers(file.bytes(&keys)?)));
    }
    let loaded = gpu.load(Qwen3 { tokens, bounded: bound < SingleBlock::BOUNDED_UNDER }.plan())?;
    let result = (|| -> Result<Vec<u8>> {
        let weights = load::weights(gpu, &loaded, file, threads)?;
        let ready = start.elapsed().as_secs_f64();
        let tokenizer = Tokenizer::qwen3()?;
        let turns: Vec<u8> = Qwen3::turns(tokens).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "turns", &turns)?;
        let (mut all, encoding) = (Vec::new(), Instant::now());
        for prompt in prompts {
            let (ids, mask) = tokenizer.encode_klein(prompt, tokens as usize);
            gpu.fill(&loaded, "embeddings", &Qwen3::embeddings(&ids, file.bytes("model.embed_tokens.weight")?))?;
            gpu.fill(&loaded, "prompt", &mask.iter().sum::<u32>().to_le_bytes())?;
            gpu.run_plan(&loaded, 0..loaded.plan.calls.len(), 1)?;
            let [a, b, c] = Qwen3::STATES.map(|n| gpu.read(&loaded, &format!("states.{n}")));
            all.extend(Qwen3::context([&a?, &b?, &c?]));
        }
        println!(
            "text encoder: ready in {ready:.2} s (kernels {:.2} s, weights {:.2} s); {} prompts' states in {:.0} ms",
            loaded.compiling.as_secs_f64(),
            weights.took.as_secs_f64(),
            prompts.len(),
            encoding.elapsed().as_secs_f64() * 1e3
        );
        Ok(all)
    })();
    gpu.unload(loaded);
    result
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let number =
        |name: &str, default: u32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
    let paths: Vec<&String> = args.iter().skip(1).filter(|a| a.ends_with(".safetensors")).collect();
    ensure!(paths.len() == 3, "give the text encoder's weight file, the transformer's, then the reference file");
    let (threads, their_states) = (number("--threads", 8) as usize, args.iter().any(|a| a == "--their-states"));
    let (encoder, weights, reference) = (WeightFile::open(paths[0])?, WeightFile::open(paths[1])?, WeightFile::open(paths[2])?);
    let meta = |name: &str| reference.metadata().get(name).with_context(|| format!("the reference file does not say its {name}"));
    let (prompt, guidance, side): (&String, f32, u32) = (meta("prompt")?, meta("guidance")?.parse()?, meta("side")?.parse()?);
    let timesteps: Vec<f64> = reference.bytes("timesteps")?.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect();
    let (steps, img, txt) = (timesteps.len() as u32 - 1, side * side, 512);
    let mut latents = f32s(reference.bytes("noise")?);
    ensure!(latents.len() == (img * Klein::LATENT) as usize, "the reference's noise is not {img} tokens of {}", Klein::LATENT);
    // The schedule is the engine's own; the reference's says whether it is the same.
    let schedule = Klein::schedule(steps, img);
    let drift = schedule.iter().zip(&timesteps).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    ensure!(drift < 1e-6, "the engine's timesteps differ from the reference's by {drift}");

    let whole = Instant::now();
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    println!("\"{prompt}\", {steps} steps at guidance {guidance}, {txt} text + {img} image tokens");
    // The empty prompt's states first, then the prompt's: a guided step's two passes.
    let context = if their_states { reference.bytes("ctx")?.to_vec() } else { states(&gpu, &encoder, &["", prompt], txt, threads)? };

    let start = Instant::now();
    let mut bound = 0f32;
    for (queries, keys) in Klein::attention_scales() {
        let all = |names: &[String]| -> Result<Vec<f32>> {
            Ok(names.iter().map(|n| weights.bytes(n).map(Qwen3::numbers)).collect::<Result<Vec<_>>>()?.concat())
        };
        bound = bound.max(SingleBlock::klein(128, false).score_bound(&all(&queries)?, &all(&keys)?));
    }
    let plan = Klein { txt, img, batch: 2, bounded: bound < SingleBlock::BOUNDED_UNDER, sampling: Some(steps) }.plan();
    let (flops, held, written) = (plan.flops(), plan.bytes(Kind::Weight), plan.bytes(Kind::Scratch) + plan.bytes(Kind::Output));
    let loaded = gpu.load(plan)?;
    let result = (|| -> Result<()> {
        let filled = load::weights(&gpu, &loaded, &weights, threads)?;
        println!(
            "transformer: ready in {:.2} s (kernels {:.2} s, weights {:.2} s); {} MB of weights, {} MB written by a step",
            start.elapsed().as_secs_f64(),
            loaded.compiling.as_secs_f64(),
            filled.took.as_secs_f64(),
            held >> 20,
            written >> 20
        );
        let time_in = TimeIn::new(weights.bytes("time_in.in_layer.weight")?, weights.bytes("time_in.out_layer.weight")?);
        let turns: Vec<u8> = Klein::turns(&Klein::places(txt, side, side)).iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.fill(&loaded, "turns", &turns)?;
        gpu.fill(&loaded, "context", &context)?;

        // Everything a sampling reads is on the card before its first step: the noise (in floats, and rounded as
        // the first pass's input), every step's timestep vector and its step in time. A step is then one
        // submission bound to its rows, and nothing is read back until the last.
        let sampling = Instant::now();
        let vecs: Vec<u8> = std::thread::scope(|threads| {
            let started: Vec<_> = schedule[..steps as usize].iter().map(|t| threads.spawn(|| time_in.vec(*t as f32))).collect();
            started.into_iter().flat_map(|t| t.join().expect("a timestep's vector")).collect()
        });
        gpu.fill(&loaded, "vec", &vecs)?;
        gpu.fill(&loaded, "steps", &Klein::steps(&schedule, guidance))?;
        gpu.fill(&loaded, "state", &latents.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        gpu.fill(&loaded, "latents", &latents.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>())?;
        let mut on_card = 0.0;
        for step in 0..steps as u64 {
            let shifts = [("vec", step * Klein::VEC_STEP), ("steps", step * Klein::STEP_ROW)];
            on_card += gpu.run_plan_shifted(&loaded, 0..loaded.plan.calls.len(), 1, &shifts)?.as_secs_f64();
        }
        latents = f32s(&gpu.read(&loaded, "state")?);
        let took = sampling.elapsed().as_secs_f64();
        println!(
            "the sampling: {took:.2} s, {:.1} ms a step ({:.1} ms of it the kernels, at {:.0} TFLOPS)",
            took / steps as f64 * 1e3,
            on_card / steps as f64 * 1e3,
            flops * steps as f64 / on_card / 1e12
        );
        println!("from the command's start to the final latents: {:.2} s", whole.elapsed().as_secs_f64());

        let theirs = Qwen3::numbers(reference.bytes("out")?);
        let exact = f32s(reference.bytes("exact")?);
        ensure!(latents.len() == exact.len() && theirs.len() == exact.len(), "the reference's latents are not the sampling's size");
        let size = (exact.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / exact.len() as f64).sqrt();
        let (us, them, between) = (apart(&latents, &exact), apart(&theirs, &exact), apart(&latents, &theirs));
        println!("the final latents, of rms {size:.4}, against the same sampling in f32:");
        println!("  diffuse-rs      error {us:.5}");
        println!("  PyTorch, bf16   error {them:.5}");
        println!("  diffuse-rs against PyTorch: {between:.5}");
        // Guidance multiplies what rounding to bf16 does to a pass, in both engines: right is no further from the
        // f32 sampling than the reference's own bf16 is (a quarter more allowed), not a fixed distance.
        println!("{}", if us.is_finite() && us <= 1.25 * them { "right" } else { "WRONG" });
        Ok(())
    })();
    gpu.unload(loaded);
    result
}
