//! Krea 2 on the card against its makers' code and ComfyUI's (`scripts/reference/krea2_ref.py`), part by part:
//!
//! `cargo run --release -p diffuse-models --example krea2_check -- states <qwen3vl_4b.safetensors> <states.safetensors> ["the prompt"]`
//!     the 12 states of the reference's prompt against the reference's, in bf16 and in f32; with the prompt, whether
//!     this engine's tokenizer gives the reference's ids
//! `... -- pass <transformer.safetensors> <states.safetensors> <pass.safetensors> [--without a,b] [--size 1024x1024]`
//!     one pass of the transformer on the reference's states, picture tokens and time; with `--without`, what the
//!     calls whose label holds each word cost in it; with `--size`, a pass of that size to time only
//! `... -- picture <transformer.safetensors> <states.safetensors> <picture.safetensors> <qwen_image_vae.safetensors> [out.png]`
//!     the sampling from the reference's noise and states (guided where the file is Raw's), its final latents, the
//!     decoded picture
//! `... -- samplers <transformer.safetensors> <states.safetensors> <samplers.safetensors> <qwen_image_vae.safetensors>`
//!     each sampler, and a sampling from a picture of which a part is kept, against ComfyUI's from the same noises
//!     (`scripts/reference/walk_ref.py`); the picture's latents against its encoder's
//!
//! `--i8` (or `--f8`): the transformer's large products in 8-bit integers (floats). It holds up to 27 GB of the card's
//! memory and loads it for seconds: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::{Products, from_bf16};
use diffuse_models::inputs::Picture;
use diffuse_models::krea2::{Krea2, RAW_GUIDANCE};
use diffuse_models::krea2_pipeline::{Decoder, Transformer, Variant, encoded, ids, states, text_encoder};
use diffuse_models::sampler::called;
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

#[path = "shared/samplers.rs"]
mod samplers;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
}

fn whole(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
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

fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

/// The reference's 12 states of the prompt (`states`) or of the empty prompt (`empty.states`).
fn states_of(reference: &WeightFile, which: &str) -> Result<Vec<Vec<u8>>> {
    (0..12).map(|n| Ok(reference.bytes(&format!("{which}.{n}"))?.to_vec())).collect()
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut flag = |name: &str| args.iter().position(|a| a == name).map(|i| args.remove(i)).is_some();
    let products = if flag("--i8") {
        Products::I8
    } else if flag("--f8") {
        Products::F8
    } else {
        Products::Bf16
    };
    let mut option = |name: &str| {
        let at = args.iter().position(|a| a == name)?;
        args.remove(at);
        (at < args.len()).then(|| args.remove(at))
    };
    let (without, size) = (option("--without"), option("--size"));
    ensure!(args.len() >= 3, "states|pass|picture|samplers <weights.safetensors> <states.safetensors>...");
    let threads = 8;
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let files = [WeightFile::open(&args[1])?];
    let given = WeightFile::open(&args[2])?;
    let tokens = |states: &[Vec<u8>]| diffuse_models::krea2_pipeline::tokens(states);
    match args[0].as_str() {
        "states" => {
            let theirs = [("", whole(given.bytes("ids")?)), ("empty.", whole(given.bytes("empty.ids")?))];
            let encoder = text_encoder(&gpu, &files[0], theirs[0].1.len().max(theirs[1].1.len()), threads)?;
            println!("the encoder ready in {:.2} s, in {} part(s)", encoder.loading.ready.as_secs_f64(), encoder.parts());
            for (which, ids) in &theirs {
                let start = Instant::now();
                let states = states(&encoder, ids)?;
                let first = start.elapsed();
                let start = Instant::now();
                for _ in 0..3 {
                    diffuse_models::krea2_pipeline::states(&encoder, ids)?;
                }
                let after = start.elapsed().as_secs_f64() * 1e3 / 3.0;
                println!("{} ids, {} read: {:.0} ms the first time, {after:.0} ms after", ids.len(), tokens(&states), first.as_secs_f64() * 1e3);
                for (n, state) in states.iter().enumerate() {
                    let of = |kind: &str| given.bytes(&format!("{which}{kind}.{n}"));
                    let (ours, bf, exact) = (bf16s(state), bf16s(of("states")?), f32s(of("exact")?));
                    println!(
                        "{which}state {n:2} (rms {:8.3}): diffuse-rs {:.5}, ComfyUI bf16 {:.5}, apart {:.5}",
                        rms(&exact),
                        apart(&ours, &exact).0,
                        apart(&bf, &exact).0,
                        apart(&ours, &bf).0
                    );
                }
            }
            if let Some(prompt) = args.get(3) {
                let same = ids(prompt)? == theirs[0].1 && ids("")? == theirs[1].1;
                println!("the tokenizer: {}", if same { "the same ids" } else { "OTHER ids" });
            }
        }
        "pass" => {
            let reference = WeightFile::open(args.get(3).context("the pass's file")?)?;
            let sides = match &size {
                Some(size) => {
                    size.split_once('x').and_then(|(w, h)| Some([h.parse().ok()?, w.parse().ok()?])).context("a size is written 1024x1024")?
                }
                None => <[u32; 2]>::try_from(whole(reference.bytes("size")?)).ok().context("two sides")?,
            };
            let (rows, cols) = (sides[0] / 16, sides[1] / 16);
            let states = vec![states_of(&given, "states")?];
            let t = f32s(reference.bytes("t")?)[0];
            let transformer = Transformer::load(&gpu, &files, rows, cols, &[tokens(&states[0])], &[t, 0.0], products, threads)?;
            let (blocks, bytes) = transformer.streamed();
            println!(
                "the transformer ready in {:.2} s (weights {:.2} s, {:.2} GB; {:.2} GB written; {blocks} blocks, {:.2} GB, streamed); {} blocks of 28 with bounded scores; products {products:?}",
                transformer.loading.ready.as_secs_f64(),
                transformer.loading.weights.as_secs_f64(),
                transformer.weights as f64 / 1e9,
                transformer.written as f64 / 1e9,
                bytes as f64 / 1e9,
                transformer.bounded()
            );
            let x =
                if size.is_some() { diffuse_models::klein::noise(7, (rows * cols * Krea2::LATENT) as usize) } else { f32s(reference.bytes("x")?) };
            let (out, first) = transformer.pass(&states, &x)?;
            let settled = (0..3).map(|_| Ok(transformer.pass(&states, &x)?.1)).collect::<Result<Vec<_>>>()?;
            let took = settled.iter().min().expect("three passes").as_secs_f64();
            println!(
                "a pass at t = {t}, {} x {}: {:.0} ms the first time, {:.1} ms settled",
                sides[1],
                sides[0],
                first.as_secs_f64() * 1e3,
                took * 1e3
            );
            if let Some(kinds) = &without {
                let (all, whole) = transformer.pass_without(None)?;
                println!("the pass's {all} calls: {:.1} ms", whole.as_secs_f64() * 1e3);
                for kind in kinds.split(',') {
                    let (left, took) = transformer.pass_without(Some(kind))?;
                    println!("without the {} calls \"{kind}\": {:.1} ms less", all - left, (whole.as_secs_f64() - took.as_secs_f64()) * 1e3);
                }
            }
            if size.is_none() {
                let (bf, exact) = (f32s(reference.bytes("out")?), f32s(reference.bytes("exact")?));
                let ((a, worst_a), (b, worst_b)) = (apart(&out[0], &exact), apart(&bf, &exact));
                println!(
                    "velocity (rms {:.3}): diffuse-rs {a:.5} (worst {worst_a:.3}), PyTorch bf16 {b:.5} (worst {worst_b:.3}), apart {:.5}",
                    rms(&exact),
                    apart(&out[0], &bf).0
                );
            }
        }
        "picture" => {
            ensure!(args.len() >= 5, "picture <transformer> <states> <picture.safetensors> <autoencoder> [out.png]");
            let reference = WeightFile::open(&args[3])?;
            let sides = whole(reference.bytes("size")?);
            let (rows, cols) = (sides[0] / 16, sides[1] / 16);
            let times = f32s(reference.bytes("times")?);
            let steps = times.len() as u32 - 1;
            let raw = args[1].contains("raw");
            let ours = if raw { Variant::Raw } else { Variant::Turbo }.times(steps, rows * cols);
            println!("times: {:.6} apart at most", apart(&ours, &times).1);
            let mut prompts = vec![states_of(&given, "states")?];
            if raw {
                prompts.insert(0, states_of(&given, "empty.states")?);
            }
            let lengths: Vec<u32> = prompts.iter().map(|p| tokens(p)).collect();
            let latents = {
                let transformer = Transformer::load(&gpu, &files, rows, cols, &lengths, &ours, products, threads)?;
                println!("the transformer ready in {:.2} s", transformer.loading.ready.as_secs_f64());
                let sampled = transformer.sample(&prompts, &f32s(reference.bytes("noise")?), RAW_GUIDANCE)?;
                println!(
                    "{steps} steps in {:.2} s ({}; {:.1} TFLOPS)",
                    sampled.took.as_secs_f64(),
                    sampled.slow_steps(),
                    sampled.flops / sampled.on_card.as_secs_f64() / 1e12
                );
                sampled.latents
            };
            let (want, exact) = (f32s(reference.bytes("latents")?), f32s(reference.bytes("exact")?));
            println!(
                "final latents (rms {:.3}): diffuse-rs {:.5}, PyTorch bf16 {:.5}, apart {:.5}",
                rms(&exact),
                apart(&latents, &exact).0,
                apart(&want, &exact).0,
                apart(&latents, &want).0
            );
            let decoder = Decoder::load(&gpu, &WeightFile::open(&args[4])?, rows, cols)?;
            let (mine, from_theirs) = (decoder.decode(&latents)?, decoder.decode(&want)?);
            let bytes = |d: &[u8]| -> Vec<f32> { d.iter().map(|b| *b as f32).collect() };
            let picture = bytes(reference.bytes("picture")?);
            println!(
                "picture: ours {:.2} levels rms from theirs; their latents decoded here {:.2} levels from their picture; decoding {:.3} s",
                apart(&bytes(&mine.rgb), &picture).0,
                apart(&bytes(&from_theirs.rgb), &picture).0,
                from_theirs.took.as_secs_f64()
            );
            if let Some(out) = args.get(5) {
                let file = std::fs::File::create(out).with_context(|| format!("{out} cannot be written"))?;
                let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), mine.width, mine.height);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_depth(png::BitDepth::Eight);
                encoder.write_header()?.write_image_data(&mine.rgb)?;
            }
        }
        "samplers" => {
            ensure!(args.len() >= 5, "samplers <transformer> <states> <samplers.safetensors> <autoencoder>");
            let reference = WeightFile::open(&args[3])?;
            let side = whole(reference.bytes("side")?)[0];
            let picture = Picture::new(reference.bytes("picture")?.to_vec(), 16 * side, 16 * side)?;
            let ours = encoded(&gpu, &WeightFile::open(&args[4])?, &picture)?;
            let (exact, bf) = (f32s(reference.bytes("kept.latents")?), f32s(reference.bytes("kept.latents.bf16")?));
            let (a, b) = (apart(&ours, &exact).0, apart(&bf, &exact).0);
            let encoded_right = a <= 1.5 * b;
            println!(
                "the picture's latents (rms {:.3}): diffuse-rs {a:.5}, ComfyUI bf16 {b:.5}: {}",
                rms(&exact),
                if encoded_right { "right" } else { "WRONG" }
            );
            let raw = args[1].contains("raw");
            let mut prompts = vec![states_of(&given, "states")?];
            if raw {
                prompts.insert(0, states_of(&given, "empty.states")?);
            }
            let lengths: Vec<u32> = prompts.iter().map(|p| tokens(p)).collect();
            let right = samplers::right(&reference, Krea2::LATENT as usize, |_, schedule, moves, starts| {
                let times: Vec<f32> = called(moves, schedule).iter().map(|t| *t as f32).collect();
                let transformer = Transformer::load(&gpu, &files, side, side, &lengths, &times, products, threads)?;
                let walk =
                    |start: &samplers::Start| transformer.walk(&prompts, &start.x, moves, RAW_GUIDANCE, start.kept.as_ref(), None, start.fresh());
                starts.iter().map(|start| Ok(walk(start)?.latents)).collect()
            })?;
            println!("the samplers: {}", if right && encoded_right { "right" } else { "WRONG" });
        }
        other => bail!("{other}: states, pass, picture or samplers"),
    }
    Ok(())
}
