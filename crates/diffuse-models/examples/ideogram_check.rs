//! Ideogram 4.6 dev on the card against its makers' code (`scripts/reference/ideogram_ref.py`), part by part:
//!
//! `cargo run --release -p diffuse-models --example ideogram_check -- states <model folder> <states.safetensors>`
//!     the 13 states of the reference's prompt ids against the reference's, in bf16 and in f32
//! `... -- pass <model folder> <states.safetensors> <pass.safetensors> [height] [width] [--without a,b]`
//!     one pass of the transformer on the reference's states, picture tokens and time; with `--without`, what
//!     the calls whose label holds each word cost in it
//! `... -- picture <model folder> <picture.safetensors> [height] [width] [out.png] ["the prompt"] [--exact f32.safetensors]`
//!     the sampling from the reference's noise and states, its final latents, the decoded picture; with the
//!     prompt, whether this engine's tokenizer gives the reference's ids; with `--exact`, both samplings against
//!     the same in f32
//!
//! `--i8` (or `--f8`) with `pass` or `picture`: the transformer's large products in 8-bit integers (floats), the
//! attentions' scores from bytes too with `--i8`.
//!
//! `<model folder>` is the published `Ideogram-4.6-dev` folder. It holds up to 19 GB of the card's memory and
//! loads it for seconds: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::{Products, from_bf16};
use diffuse_models::ideogram::Ideogram;
use diffuse_models::ideogram_pipeline::{Decoder, TextEncoder, Transformer, ids};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bf16s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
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

/// The transformer's shards in a folder, in their names' order.
fn shards(folder: &Path) -> Result<Vec<WeightFile>> {
    let mut paths: Vec<PathBuf> =
        std::fs::read_dir(folder)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "safetensors")).collect();
    paths.sort();
    ensure!(!paths.is_empty(), "{} holds no .safetensors file", folder.display());
    paths.iter().map(WeightFile::open).collect()
}

fn ids_of(reference: &WeightFile) -> Result<Vec<u32>> {
    Ok(reference.bytes("ids")?.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b) as u32).collect())
}

/// The reference's 13 states, as the bytes the transformer reads.
fn states_of(reference: &WeightFile) -> Result<Vec<Vec<u8>>> {
    (0..13).map(|n| Ok(reference.bytes(&format!("states.{n}"))?.to_vec())).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let products = if args.iter().any(|a| a == "--i8") {
        Products::I8
    } else if args.iter().any(|a| a == "--f8") {
        Products::F8
    } else {
        Products::Bf16
    };
    // (Numbers given after the files: the flags are not among them.)
    let args: Vec<String> = args.into_iter().filter(|a| a != "--i8" && a != "--f8").collect();
    ensure!(args.len() >= 3, "states|pass|picture <model folder> <reference.safetensors>...");
    let (mode, folder) = (args[0].as_str(), Path::new(&args[1]));
    let threads = 8;
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    match mode {
        "states" => {
            let reference = WeightFile::open(&args[2])?;
            let theirs = ids_of(&reference)?;
            println!("{} prompt tokens", theirs.len());
            let file = WeightFile::open(folder.join("text_encoder/model.safetensors"))?;
            let encoder = TextEncoder::load(&gpu, &file, theirs.len() as u32, threads)?;
            println!(
                "the encoder ready in {:.2} s (weights {:.2} s), in {} part(s)",
                encoder.loading.ready.as_secs_f64(),
                encoder.loading.weights.as_secs_f64(),
                encoder.parts()
            );
            let start = Instant::now();
            let states = encoder.states(&theirs)?;
            let first = start.elapsed();
            let start = Instant::now();
            for _ in 0..3 {
                encoder.states(&theirs)?;
            }
            println!(
                "the prompt read in {:.0} ms the first time, {:.0} ms after",
                first.as_secs_f64() * 1e3,
                start.elapsed().as_secs_f64() * 1e3 / 3.0
            );
            for (n, state) in states.iter().enumerate() {
                let (ours, bf, exact) =
                    (bf16s(state), bf16s(reference.bytes(&format!("states.{n}"))?), f32s(reference.bytes(&format!("exact.{n}"))?));
                let (a, worst_a) = apart(&ours, &exact);
                let (b, worst_b) = apart(&bf, &exact);
                println!(
                    "state {:2} (rms {:8.3}): diffuse-rs {:.5} (worst {:.2}), PyTorch bf16 {:.5} (worst {:.2}), apart {:.5}",
                    n,
                    rms(&exact),
                    a,
                    worst_a,
                    b,
                    worst_b,
                    apart(&ours, &bf).0
                );
            }
        }
        "pass" => {
            let (states_file, reference) = (WeightFile::open(&args[2])?, WeightFile::open(&args[3])?);
            let height: u32 = args.get(4).map(|v| v.parse()).transpose()?.unwrap_or(512);
            let width: u32 = args.get(5).map(|v| v.parse()).transpose()?.unwrap_or(height);
            let states = states_of(&states_file)?;
            let tokens = ids_of(&states_file)?.len() as u32;
            let files = shards(&folder.join("transformer"))?;
            let transformer = Transformer::load(&gpu, &files, height / 16, width / 16, tokens, 1, products, threads)?;
            println!(
                "the transformer ready in {:.2} s (weights {:.2} s, {:.2} GB; {:.2} GB written); attention bounded: {:?}; products {products:?}",
                transformer.loading.ready.as_secs_f64(),
                transformer.loading.weights.as_secs_f64(),
                transformer.weights as f64 / 1e9,
                transformer.written as f64 / 1e9,
                transformer.bounded()
            );
            // (A reference of another size is a pass to time only: its tokens drawn here, nothing compared.)
            let (mut x, t) = (f32s(reference.bytes("x")?), f32s(reference.bytes("t")?)[0]);
            let compared = x.len() == (height / 16 * width / 16 * Ideogram::LATENT) as usize;
            if !compared {
                x = diffuse_models::klein::noise(7, (height / 16 * width / 16 * Ideogram::LATENT) as usize);
                println!("the reference is of another size: timed only");
            }
            let (out, first) = transformer.pass(&states, &x, t)?;
            let mut settled = Vec::new();
            for _ in 0..3 {
                settled.push(transformer.pass(&states, &x, t)?.1);
            }
            let took = settled.iter().min().unwrap().as_secs_f64();
            println!(
                "a pass at t = {t}: {:.0} ms the first time, {:.0} ms settled ({:.1} TFLOPS)",
                first.as_secs_f64() * 1e3,
                took * 1e3,
                transformer.step_flops() / took / 1e12
            );
            // What each kind of call costs among the others: the pass without the calls whose label holds it.
            if let Some(kinds) = args.iter().position(|a| a == "--without").and_then(|i| args.get(i + 1)) {
                let (all, whole) = transformer.pass_without(None)?;
                println!("the pass's {all} calls: {:.1} ms", whole.as_secs_f64() * 1e3);
                for kind in kinds.split(',') {
                    let (left, took) = transformer.pass_without(Some(kind))?;
                    println!("without the {} calls \"{kind}\": {:.1} ms less", all - left, (whole.as_secs_f64() - took.as_secs_f64()) * 1e3);
                }
            }
            if !compared {
                return Ok(());
            }
            let (bf, exact) = (f32s(reference.bytes("out")?), f32s(reference.bytes("exact")?));
            let (a, worst_a) = apart(&out, &exact);
            let (b, worst_b) = apart(&bf, &exact);
            println!(
                "velocity (rms {:.3}): diffuse-rs {:.5} (worst {:.3}), PyTorch bf16 {:.5} (worst {:.3}), apart {:.5}",
                rms(&exact),
                a,
                worst_a,
                b,
                worst_b,
                apart(&out, &bf).0
            );
        }
        "picture" => {
            let reference = WeightFile::open(&args[2])?;
            let height: u32 = args.get(3).map(|v| v.parse()).transpose()?.unwrap_or(1024);
            let width: u32 = args.get(4).map(|v| v.parse()).transpose()?.unwrap_or(height);
            let (rows, cols) = (height / 16, width / 16);
            let theirs = ids_of(&reference)?;
            let times = f32s(reference.bytes("times")?);
            let ours = Ideogram::schedule(12, height, width);
            println!("times: {:?}\nthe reference's: {:?} ({})", ours, times, if ours == times { "the same" } else { "OTHER" });
            let states = states_of(&reference)?;
            let noise = f32s(reference.bytes("noise")?);
            let latents = {
                let files = shards(&folder.join("transformer"))?;
                let transformer = Transformer::load(&gpu, &files, rows, cols, theirs.len() as u32, 12, products, threads)?;
                println!("the transformer ready in {:.2} s", transformer.loading.ready.as_secs_f64());
                let sampled = transformer.sample(&states, &noise)?;
                println!(
                    "12 steps in {:.2} s ({}; {:.1} TFLOPS)",
                    sampled.took.as_secs_f64(),
                    sampled.slow_steps(),
                    sampled.flops / sampled.on_card.as_secs_f64() / 1e12
                );
                sampled.latents
            };
            let want = f32s(reference.bytes("latents")?);
            let (a, worst) = apart(&latents, &want);
            println!("final latents (rms {:.3}): {:.5} apart, worst {:.3}", rms(&want), a, worst);
            // With the same sampling in f32 (`ideogram_ref.py exact`): how far each bf16 sampling ends from it.
            if let Some(path) = args.iter().position(|a| a == "--exact").and_then(|i| args.get(i + 1)) {
                let exact = f32s(WeightFile::open(path)?.bytes("latents")?);
                let ((ours, ours_worst), (theirs, theirs_worst)) = (apart(&latents, &exact), apart(&want, &exact));
                println!(
                    "against f32 (rms {:.3}): diffuse-rs {ours:.5} (worst {ours_worst:.3}), PyTorch bf16 {theirs:.5} (worst {theirs_worst:.3})",
                    rms(&exact)
                );
            }
            let file = WeightFile::open(folder.join("vae/diffusion_pytorch_model.safetensors"))?;
            let decoder = Decoder::load(&gpu, &file, rows, cols)?;
            let mine = decoder.decode(&latents)?;
            let from_theirs = decoder.decode(&want)?;
            let picture: Vec<f32> = reference.bytes("picture")?.iter().map(|b| *b as f32).collect();
            let bytes = |d: &[u8]| -> Vec<f32> { d.iter().map(|b| *b as f32).collect() };
            println!(
                "picture: ours {:.2} levels rms from theirs; their latents decoded here {:.2} levels from their picture; decoding {:.2} s",
                apart(&bytes(&mine.rgb), &picture).0,
                apart(&bytes(&from_theirs.rgb), &picture).0,
                mine.took.as_secs_f64()
            );
            if let Some(out) = args.get(5) {
                let file = std::fs::File::create(out).with_context(|| format!("{out} cannot be written"))?;
                let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), mine.width, mine.height);
                encoder.set_color(png::ColorType::Rgb);
                encoder.set_depth(png::BitDepth::Eight);
                encoder.write_header()?.write_image_data(&mine.rgb)?;
            }
            // The prompt's ids as this engine's tokenizer makes them, against the reference's: printed when the
            // prompt is given after the picture's path.
            if let Some(prompt) = args.get(6).filter(|p| !p.starts_with("--")) {
                let mine = ids(prompt)?;
                println!(
                    "the tokenizer: {}",
                    if mine == theirs { "the same ids".to_string() } else { format!("OTHER ids: {mine:?} against {theirs:?}") }
                );
            }
        }
        other => bail!("{other}: states, pass or picture"),
    }
    Ok(())
}
