//! MOSS-Image on the card against its makers' pipeline (`scripts/reference/moss_ref.py`):
//! `moss_check states|pass|picture|samplers <transformer> <text encoder> <autoencoder> <states.safetensors> [<reference.safetensors>]
//! [--i8 | --f8] [--kinds attention,MLP] [--exact exact.safetensors] [-o picture.png]`, each model a file or a folder of shards.
//!
//! `states`: both prompts' ids and states. `pass`: both passes of a guided step. `picture`: a whole sampling from the
//! reference's noise and its picture, against bf16's and, with `--exact`, against the sampling in f32. What is measured
//! is the distance from the makers' code in f32, beside the makers' own in bf16. `samplers`: each sampler, and a sampling from
//! a picture of which a part is kept, against ComfyUI's from the same noises (`scripts/reference/walk_ref.py`), whose passes
//! leave no block out; the picture's latents against its encoder's.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::{Products, from_bf16, to_bf16};
use diffuse_models::flux2_vae::Latents;
use diffuse_models::inputs::{Encoder, Picture};
use diffuse_models::klein::Decoder;
use diffuse_models::load::opened;
use diffuse_models::moss::Moss;
use diffuse_models::moss_pipeline::{Layout, TextEncoder, Transformer, ids};
use diffuse_models::sampler::called;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::Path;
use std::time::Instant;

#[path = "shared/samplers.rs"]
mod samplers;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}

fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// The root mean square of `a - b`, NaN where they are not of a size.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::NAN;
    }
    rms(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>())
}

/// Says how far each is from the makers' in f32, and whether ours is right: no further than `most` times theirs.
fn judged(what: &str, ours: &[f32], bf: &[f32], exact: &[f32], most: f64) {
    let (us, them) = (apart(ours, exact), apart(bf, exact));
    println!("{what}, of rms {:.4}, against the same in f32:", rms(exact));
    println!("  diffuse-rs      error {us:.5}");
    println!("  PyTorch, bf16   error {them:.5}");
    println!(
        "  diffuse-rs against PyTorch: {:.5}; {:.2} times its error: {}",
        apart(ours, bf),
        us / them,
        if us <= most * them { "right" } else { "WRONG" }
    );
}

fn main() -> Result<()> {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| all.iter().position(|a| a == name).and_then(|i| all.get(i + 1));
    let flag = |name: &str| all.iter().any(|a| a == name);
    let products = if flag("--i8") {
        Products::I8
    } else if flag("--f8") {
        Products::F8
    } else {
        Products::Bf16
    };
    let mut args = Vec::new();
    let mut i = 0;
    while i < all.len() {
        i += match all[i].as_str() {
            "--i8" | "--f8" => 1,
            "--exact" | "-o" | "--kinds" => 2,
            _ => {
                args.push(&all[i]);
                1
            }
        };
    }
    ensure!(
        args.len() >= 5,
        "states|pass|picture|samplers <transformer> <text encoder> <autoencoder> <states.safetensors> [<reference.safetensors>]"
    );
    let states_file = WeightFile::open(args[4])?;
    let reference = || -> Result<WeightFile> { WeightFile::open(args.get(5).context("give the reference file")?) };
    let (threads, gpu) = (8, Gpu::open()?);
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let transformer = |rows: u32, cols: u32, sigmas: Vec<f32>, guided: bool| -> Result<Transformer> {
        let tokens = |i: usize| (states_file.get(&format!("states.{i}")).map_or(0, |t| t.shape[0])) as u32;
        let layout = Layout { rows, cols, negative: guided.then(|| tokens(0)), prompt: tokens(1), sigmas, skipped: Some(Moss::SKIPPED), products };
        let transformer = Transformer::load(&gpu, &opened(Path::new(args[1]))?, layout, threads)?;
        println!(
            "the transformer ready in {:.2} s (kernels {:.2} s, weights {:.2} s, {:.2} GB; {:.2} GB written; {:?} streamed); {} blocks' scores bounded; products {products:?}",
            transformer.loading.ready.as_secs_f64(),
            transformer.loading.compiling.as_secs_f64(),
            transformer.loading.weights.as_secs_f64(),
            transformer.weights as f64 / 1e9,
            transformer.written as f64 / 1e9,
            transformer.streamed(),
            transformer.bounded()
        );
        Ok(transformer)
    };
    let states = [states_file.bytes("states.0")?, states_file.bytes("states.1")?];
    // (8 bits are approximate: judged against 12 times bf16's error.)
    let most = if products == Products::Bf16 { 1.25 } else { 12.0 };
    match args[0].as_str() {
        "states" => {
            let theirs: Vec<Vec<u32>> = (0..2)
                .map(|i| Ok(states_file.bytes(&format!("ids.{i}"))?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()))
                .collect::<Result<_>>()?;
            let prompt = states_file.metadata().get("prompt").context("the reference does not say its prompt")?;
            println!("the prompts' ids: {}", if ids(&["", prompt])? == theirs { "the same" } else { "WRONG" });
            let files = opened(Path::new(args[2]))?;
            let encoder = TextEncoder::load(&gpu, &files, theirs[1].len(), threads)?;
            println!(
                "the encoder ready in {:.2} s (kernels {:.2} s, weights {:.2} s), in {} part(s)",
                encoder.loading.ready.as_secs_f64(),
                encoder.loading.compiling.as_secs_f64(),
                encoder.loading.weights.as_secs_f64(),
                encoder.parts()
            );
            for (i, ids) in theirs.iter().enumerate() {
                let start = Instant::now();
                let ours = encoder.states(ids)?;
                let first = start.elapsed().as_secs_f64();
                let start = Instant::now();
                for _ in 0..5 {
                    encoder.states(ids)?;
                }
                println!(
                    "prompt {i}, {} tokens: {:.1} ms the first time, {:.1} ms settled",
                    ids.len(),
                    first * 1e3,
                    start.elapsed().as_secs_f64() * 200.0
                );
                let (bf, exact) = (bf16s(states[i]), f32s(states_file.bytes(&format!("exact.{i}"))?));
                judged(&format!("the states of prompt {i}"), &bf16s(&ours), &bf, &exact, most);
            }
        }
        "pass" => {
            let reference = reference()?;
            let side = |name: &str| -> Result<u32> {
                Ok(reference.metadata().get(name).context("the reference does not say its size")?.parse::<u32>()? / 16)
            };
            let transformer = transformer(side("height")?, side("width")?, vec![f32s(reference.bytes("sigma")?)[0], 0.0], true)?;
            let noise = f32s(reference.bytes("noise")?);
            let ours = transformer.predictions(&states, &noise)?;
            for (i, ours) in ours.iter().enumerate() {
                let (bf, exact) = (f32s(reference.bytes(&format!("out.{i}"))?), f32s(reference.bytes(&format!("exact.{i}"))?));
                judged(["the velocity without the prompt", "the velocity with it"][i], ours, &bf, &exact, most);
            }
            let steps: Vec<f64> =
                (0..5).map(|_| Ok(transformer.sample(&states, &noise, 3.0)?.steps[0].as_secs_f64() * 1e3)).collect::<Result<_>>()?;
            let least = steps.iter().copied().fold(f64::MAX, f64::min);
            println!("a guided pass: {least:.1} ms settled ({:.0} TFLOPS)", transformer.step_flops() / least / 1e9);
            // What each kind of call costs: the calls whose label holds it, alone; then those of no kind.
            if let Some(kinds) = option("--kinds") {
                let kinds: Vec<&str> = kinds.split(',').collect();
                let said = |what: &str, (calls, flops, took): (usize, f64, std::time::Duration)| {
                    println!("  {what:<24} {calls:3} calls: {:6.1} ms, {:.0} TFLOPS", took.as_secs_f64() * 1e3, flops / took.as_secs_f64() / 1e12);
                };
                for (i, kind) in kinds.iter().enumerate() {
                    said(kind, transformer.step_of(|label| kinds.iter().position(|k| label.contains(k)) == Some(i))?);
                }
                said("the rest", transformer.step_of(|label| !kinds.iter().any(|k| label.contains(k)))?);
            }
        }
        "picture" => {
            let reference = reference()?;
            let meta = |name: &str| reference.metadata().get(name).with_context(|| format!("the reference does not say its {name}"));
            let (side, guidance): (u32, f32) = (meta("size")?.parse::<u32>()? / 16, meta("guidance")?.parse()?);
            let (theirs, guided) = (f32s(reference.bytes("sigmas")?), guidance != 1.0);
            let sigmas = Moss::schedule(theirs.len() as u32 - 1, Moss::SHIFT);
            println!("the noise levels: {}", if sigmas == theirs { "the same" } else { "WRONG" });
            let latents = {
                let transformer = transformer(side, side, theirs, guided)?;
                let sampled = transformer.sample(&states[usize::from(!guided)..], &f32s(reference.bytes("noise")?), guidance)?;
                let steps = sampled.steps.len() as f64;
                println!(
                    "the sampling: {:.2} s, {:.1} ms a step ({})",
                    sampled.took.as_secs_f64(),
                    sampled.on_card.as_secs_f64() * 1e3 / steps,
                    sampled.slow_steps()
                );
                sampled.latents
            };
            let bf = f32s(reference.bytes("latents")?);
            match option("--exact") {
                Some(path) => judged("the final latents", &latents, &bf, &f32s(WeightFile::open(path)?.bytes("latents")?), 1.5 * most),
                None => println!("the final latents, of rms {:.4}: {:.5} from PyTorch's in bf16", rms(&bf), apart(&latents, &bf)),
            }
            let vae = opened(Path::new(args[3]))?;
            let decoder = Decoder::load(&gpu, &vae[0], side, side)?;
            let (ours, theirs) = (decoder.decode(&latents)?, decoder.decode(&bf)?);
            let levels = |d: &[u8]| d.iter().map(|b| *b as f32).collect::<Vec<_>>();
            let picture = levels(reference.bytes("picture")?);
            let decoded = apart(&levels(&theirs.rgb), &picture);
            println!(
                "the picture: {:.2} levels from theirs; decoded in {:.1} ms",
                apart(&levels(&ours.rgb), &picture),
                theirs.took.as_secs_f64() * 1e3
            );
            println!("their latents decoded here: {decoded:.3} levels from their picture: {}", if decoded < 1.0 { "right" } else { "WRONG" });
            if let Some(out) = option("-o") {
                let mut encoder = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(out)?), ours.width, ours.height);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_depth(png::BitDepth::Eight);
                encoder.write_header()?.write_image_data(&ours.rgb)?;
            }
        }
        "samplers" => {
            let reference = reference()?;
            let side = reference.bytes("side")?.first_chunk().map(|b| u32::from_le_bytes(*b)).context("the reference does not say its size")?;
            let picture = Picture::new(reference.bytes("picture")?.to_vec(), 16 * side, 16 * side)?;
            let ours = Encoder::load(&gpu, &opened(Path::new(args[3]))?[0], Latents::Flux2, 16 * side, 16 * side)?.klein(&picture)?;
            let (exact, bf) = (f32s(reference.bytes("kept.latents")?), f32s(reference.bytes("kept.latents.bf16")?));
            judged("the picture's latents", &ours, &bf, &exact, 1.5);
            // (The states ComfyUI was given, in bf16 as it runs them.)
            let state = |i: usize| -> Result<Vec<u8>> {
                Ok(f32s(states_file.bytes(&format!("exact.{i}"))?).iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect())
            };
            let (states, tokens) = ([state(0)?, state(1)?], Moss::CONTEXT as usize * 2);
            let states = [&states[0][..], &states[1][..]];
            let files = opened(Path::new(args[1]))?;
            let right = samplers::right(&reference, Moss::LATENT as usize, |_, schedule, moves, starts| {
                let [negative, prompt] = states.map(|s| (s.len() / tokens) as u32);
                let sigmas = called(moves, schedule).iter().map(|s| *s as f32).collect();
                let layout = Layout { rows: side, cols: side, negative: Some(negative), prompt, sigmas, skipped: None, products };
                let transformer = Transformer::load(&gpu, &files, layout, threads)?;
                let walk =
                    |start: &samplers::Start| transformer.walk(&states, &start.x, moves, Moss::GUIDANCE, start.kept.as_ref(), None, start.fresh());
                starts.iter().map(|start| Ok(walk(start)?.latents)).collect()
            })?;
            println!("the samplers: {}", if right { "right" } else { "WRONG" });
        }
        other => bail!("{other}: states, pass, picture or samplers"),
    }
    Ok(())
}
