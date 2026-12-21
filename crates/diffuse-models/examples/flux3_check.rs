//! FLUX 3 Image Klein on the card against its makers' code (`scripts/reference/flux3_ref.py`), part by part:
//!
//! `cargo run --release -p diffuse-models --example flux3_check -- states <qwen3vl_4b.safetensors> <states.safetensors> ["the prompt"]`
//!     what the transformer reads of the reference's prompt against the reference's; with the prompt, whether this
//!     engine's tokenizer gives the reference's ids
//! `... -- pass <transformer.safetensors> <states.safetensors> <pass.safetensors> [flux2-vae.safetensors] [--without a,b] [--size 1024x1024]`
//!     one pass of the transformer on the reference's states, latents, times and references' tokens; with the
//!     autoencoder, those tokens made here from the reference's pictures against the reference's; with `--without`, what
//!     the calls whose label holds each word cost; with `--size`, a pass of that size to time only
//! `... -- picture <transformer.safetensors> <states.safetensors> <picture.safetensors> <flux2-vae.safetensors> [out.png]`
//!     the sampling from the reference's noise, states and references, its final latents, the decoded picture
//! `... -- samplers <transformer.safetensors> <states.safetensors> <samplers.safetensors>`
//!     every sampler, and a sampling that begins from a picture and keeps a part of it, against ComfyUI's from the same
//!     noises: a distance is of the final latents from ComfyUI's in f32, beside that of ComfyUI's own in bf16
//!
//! `--i8` (or `--f8`): the transformer's large products in 8-bit integers (floats). It holds up to 16 GB of the card's
//! memory and loads it for seconds: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::{Products, from_bf16, to_bf16};
use diffuse_models::flux3::{ALPHA, BASE_GUIDANCE, Klein3};
use diffuse_models::flux3_pipeline::{Sizes, TOKEN, Transformer, called, context, encoded, ids, text_encoder, tokens};
use diffuse_models::klein::Decoder;
use diffuse_models::sampler::{Kept, Sampler, begun};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::Instant;

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect()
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

/// The reference's context of the prompt (`exact`) or of the empty prompt (`empty.exact`), rounded to bf16.
fn context_of(given: &WeightFile, which: &str) -> Result<Vec<u8>> {
    Ok(f32s(given.bytes(which)?).iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect())
}

/// The references of a file: their pictures, and their tokens by the makers' encoder.
fn references(reference: &WeightFile) -> Result<(Vec<diffuse_models::inputs::Picture>, Vec<f32>)> {
    let (mut pictures, mut all) = (Vec::new(), Vec::new());
    while let Some(tensor) = reference.get(&format!("ref.{}.picture", pictures.len())) {
        let (height, width) = (tensor.shape[0] as u32, tensor.shape[1] as u32);
        all.extend(f32s(reference.bytes(&format!("ref.{}.tokens", pictures.len()))?));
        pictures.push(diffuse_models::inputs::Picture { rgb: reference.bytes(&format!("ref.{}.picture", pictures.len()))?.to_vec(), width, height });
    }
    Ok((pictures, all))
}

/// The references' tokens made here against the makers'.
fn encoder(gpu: &Gpu, autoencoder: &str, pictures: &[diffuse_models::inputs::Picture], theirs: &[f32]) -> Result<Vec<f32>> {
    let (ours, took) = encoded(gpu, &WeightFile::open(autoencoder)?, pictures)?;
    let (off, worst) = apart(&ours, theirs);
    println!("the references' {} tokens (rms {:.3}): {off:.5} apart (worst {worst:.3}), {:.2} s", ours.len() / 128, rms(theirs), took.as_secs_f64());
    Ok(ours)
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
    ensure!(args.len() >= 3, "states|pass|picture <weights.safetensors> <states.safetensors>...");
    let threads = 8;
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let files = [WeightFile::open(&args[1])?];
    let given = WeightFile::open(&args[2])?;
    match args[0].as_str() {
        "states" => {
            // (The reference's ids are padded; the padding is not the prompt's.)
            let theirs = ["ids", "empty.ids"].map(|name| given.bytes(name).map(whole));
            let theirs = theirs.into_iter().collect::<Result<Vec<_>>>()?;
            let theirs: Vec<Vec<u32>> = theirs.into_iter().map(|ids| ids.into_iter().take_while(|id| *id != 151643).collect()).collect();
            let encoder = text_encoder(&gpu, &files[0], theirs.iter().map(Vec::len).max().unwrap_or(0), threads)?;
            println!("the encoder ready in {:.2} s, in {} part(s)", encoder.loading.ready.as_secs_f64(), encoder.parts());
            for (name, ids) in ["exact", "empty.exact"].into_iter().zip(&theirs) {
                let start = Instant::now();
                let ours = context(&encoder, ids)?;
                let first = start.elapsed();
                let start = Instant::now();
                for _ in 0..3 {
                    context(&encoder, ids)?;
                }
                let after = start.elapsed().as_secs_f64() * 1e3 / 3.0;
                println!(
                    "{name}: {} ids, {} read: {:.0} ms the first time, {after:.0} ms after",
                    ids.len(),
                    tokens(&ours),
                    first.as_secs_f64() * 1e3
                );
                let (ours, exact) = (bf16s(&ours), f32s(given.bytes(name)?));
                ensure!(ours.len() == exact.len(), "{} numbers, the reference has {}", ours.len(), exact.len());
                for part in 0..8 {
                    let of = |all: &[f32], padding: bool| -> Vec<f32> {
                        let rows = all.chunks(20480).enumerate().filter(|(n, _)| (*n >= ids.len()) == padding);
                        rows.flat_map(|(_, row)| &row[part * 2560..(part + 1) * 2560]).copied().collect()
                    };
                    println!(
                        "{name} state {part} (rms {:7.3}): {:.5} apart; its padding (rms {:7.3}): {:.5}",
                        rms(&of(&exact, false)),
                        apart(&of(&ours, false), &of(&exact, false)).0,
                        rms(&of(&exact, true)),
                        apart(&of(&ours, true), &of(&exact, true)).0
                    );
                }
            }
            if let Some(prompt) = args.get(3) {
                let same = ids(prompt)? == theirs[0] && ids("")? == theirs[1];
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
            let picture = (sides[0] / TOKEN, sides[1] / TOKEN);
            let (pictures, refs) = references(&reference)?;
            if let Some(autoencoder) = args.get(4) {
                encoder(&gpu, autoencoder, &pictures, &refs)?;
            }
            let contexts = vec![context_of(&given, "exact")?];
            let times: Vec<f64> = f32s(reference.bytes("t")?).iter().map(|t| *t as f64).collect();
            let of_refs: Vec<(u32, u32)> = pictures.iter().map(|p| (p.height / TOKEN, p.width / TOKEN)).collect();
            let sizes = Sizes { picture, refs: &of_refs, prompts: &[tokens(&contexts[0])] };
            let transformer = Transformer::load(&gpu, &files, sizes, &times, products, threads)?;
            let (blocks, bytes) = transformer.streamed();
            println!(
                "the transformer ready in {:.2} s (weights {:.2} s, {:.2} GB; {:.2} GB written; {blocks} blocks, {:.2} GB, streamed); {} blocks of 43 with bounded scores; products {products:?}",
                transformer.loading.ready.as_secs_f64(),
                transformer.loading.weights.as_secs_f64(),
                transformer.weights as f64 / 1e9,
                transformer.written as f64 / 1e9,
                bytes as f64 / 1e9,
                transformer.bounded()
            );
            let x = if size.is_some() {
                diffuse_models::klein::noise(7, (picture.0 * picture.1 * Klein3::LATENT) as usize)
            } else {
                f32s(reference.bytes("x")?)
            };
            let (out, first) = transformer.pass(&contexts, &refs, &x)?;
            let settled = (0..5).map(|_| Ok(transformer.pass(&contexts, &refs, &x)?.1)).collect::<Result<Vec<_>>>()?;
            println!(
                "a pass at t = {:.4}, {} x {}, {} references: {:.0} ms the first time, {:.1} ms settled",
                times[0],
                sides[1],
                sides[0],
                pictures.len(),
                first.as_secs_f64() * 1e3,
                settled.iter().min().expect("five passes").as_secs_f64() * 1e3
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
            let (rows, cols) = (sides[0] / TOKEN, sides[1] / TOKEN);
            let schedule = f64s(reference.bytes("schedule")?);
            let steps = schedule.len() as u32 - 1;
            let ours = Klein3::schedule(steps, ALPHA);
            println!("times: {:.1e} apart at most", ours.iter().zip(&schedule).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
            let guided = files[0].get("ref_time_in.in_layer.weight").is_none();
            let mut contexts = vec![context_of(&given, "exact")?];
            if guided {
                contexts.insert(0, context_of(&given, "empty.exact")?);
            }
            let (pictures, theirs) = references(&reference)?;
            let refs = if pictures.is_empty() { Vec::new() } else { encoder(&gpu, &args[4], &pictures, &theirs)? };
            let lengths: Vec<u32> = contexts.iter().map(|c| tokens(c)).collect();
            let of_refs: Vec<(u32, u32)> = pictures.iter().map(|p| (p.height / TOKEN, p.width / TOKEN)).collect();
            let latents = {
                let sizes = Sizes { picture: (rows, cols), refs: &of_refs, prompts: &lengths };
                let transformer = Transformer::load(&gpu, &files, sizes, &ours, products, threads)?;
                println!("the transformer ready in {:.2} s", transformer.loading.ready.as_secs_f64());
                let sampled = transformer.sample(&contexts, &refs, &f32s(reference.bytes("x")?), BASE_GUIDANCE)?;
                println!(
                    "{steps} steps in {:.2} s ({}; {:.1} TFLOPS)",
                    sampled.took.as_secs_f64(),
                    sampled.slow_steps(),
                    sampled.flops / sampled.on_card.as_secs_f64() / 1e12
                );
                sampled.latents
            };
            let (want, exact) = (f32s(reference.bytes("out")?), f32s(reference.bytes("exact")?));
            println!(
                "final latents (rms {:.3}): diffuse-rs {:.5}, PyTorch bf16 {:.5}, apart {:.5}",
                rms(&exact),
                apart(&latents, &exact).0,
                apart(&want, &exact).0,
                apart(&latents, &want).0
            );
            let decoder = Decoder::load(&gpu, &WeightFile::open(&args[4])?, rows, cols)?;
            let (mine, from_theirs) = (decoder.decode(&latents)?, decoder.decode(&exact)?);
            let bytes = |d: &[u8]| -> Vec<f32> { d.iter().map(|b| *b as f32).collect() };
            let (picture, bf) = (bytes(reference.bytes("picture.exact")?), bytes(reference.bytes("picture.out")?));
            println!(
                "picture, levels of 255 rms from f32's: ours {:.2}, PyTorch's bf16 {:.2}; f32's latents decoded here {:.2}; decoding {:.3} s",
                apart(&bytes(&mine.rgb), &picture).0,
                apart(&bf, &picture).0,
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
            let reference = WeightFile::open(args.get(3).context("the samplers' file")?)?;
            let floats = |name: &str| reference.bytes(name).map(f32s);
            let side = whole(reference.bytes("side")?)[0];
            let guided = files[0].get("ref_time_in.in_layer.weight").is_none();
            let mut contexts = vec![context_of(&given, "exact")?];
            if guided {
                contexts.insert(0, context_of(&given, "empty.exact")?);
            }
            let lengths: Vec<u32> = contexts.iter().map(|c| tokens(c)).collect();
            let guidance = if guided { BASE_GUIDANCE } else { 1.0 };
            let load = |levels: &[f64]| {
                Transformer::load(&gpu, &files, Sizes { picture: (side, side), refs: &[], prompts: &lengths }, levels, products, threads)
            };
            let schedule = f64s(reference.bytes("sigmas")?);
            let noises: Vec<Vec<f32>> = (0..).map_while(|seed| floats(&format!("{seed}.noise")).ok()).collect();
            let mut wrong = false;
            for (name, sampler) in Sampler::ALL.into_iter().filter(|(name, _)| reference.get(&format!("0.{name}.exact")).is_some()) {
                let moves = sampler.moves(&schedule);
                let transformer = load(&called(&moves, &schedule))?;
                let (mut each, mut us, mut them, mut other) = (Vec::new(), 0.0, 0.0, f64::INFINITY);
                for (seed, noise) in noises.iter().enumerate() {
                    let exact = floats(&format!("{seed}.{name}.exact"))?;
                    let mut drawn = (0..).map_while(|i| floats(&format!("{seed}.{name}.noise.{i}")).ok());
                    let ours = transformer.walk(&contexts, &[], noise, &moves, guidance, None, |_| drawn.next().unwrap_or_default())?;
                    if sampler == Sampler::Euler {
                        let whole = transformer.sample(&contexts, &[], noise, guidance)?;
                        println!("seed {seed}: euler step by step {:.5} from the same on the card", apart(&ours.latents, &whole.latents).0);
                    }
                    let (a, b) = (apart(&ours.latents, &exact).0, apart(&floats(&format!("{seed}.{name}.out"))?, &exact).0);
                    each.push(format!("{a:.3}/{b:.3}"));
                    (us, them) = (us + a / noises.len() as f64, them + b / noises.len() as f64);
                    for (another, _) in Sampler::ALL.iter().filter(|(another, _)| *another != name) {
                        if let Ok(theirs) = floats(&format!("{seed}.{another}.exact")) {
                            other = other.min(apart(&theirs, &exact).0);
                        }
                    }
                }
                let right = us <= 1.5 * them || us <= other / 2.0;
                wrong |= !right;
                println!(
                    "{name}: diffuse-rs {us:.4}, ComfyUI bf16 {them:.4}, another sampler {other:.3} at least ({}): {}",
                    each.join(" "),
                    if right { "right" } else { "WRONG" }
                );
            }
            let (schedule, latents, mask) = (f64s(reference.bytes("kept.sigmas")?), floats("kept.latents")?, floats("kept.mask")?);
            let mask: Vec<f32> = mask.iter().flat_map(|m| std::iter::repeat_n(*m, Klein3::LATENT as usize)).collect();
            let moves = Sampler::Euler.moves(&schedule);
            let transformer = load(&called(&moves, &schedule))?;
            for (seed, noise) in noises.iter().enumerate() {
                let kept = Kept { latents: latents.clone(), noise: noise.clone(), mask: mask.clone() };
                let x = begun(schedule[0], noise, &latents);
                let ours = transformer.walk(&contexts, &[], &x, &moves, guidance, Some(&kept), |_| Vec::new())?;
                let exact = floats(&format!("{seed}.kept.exact"))?;
                let (a, b) = (apart(&ours.latents, &exact).0, apart(&floats(&format!("{seed}.kept.out"))?, &exact).0);
                wrong |= a > 1.5 * b;
                println!("kept, seed {seed}: diffuse-rs {a:.4}, ComfyUI bf16 {b:.4}, the picture given {:.3}", apart(&latents, &exact).0);
            }
            println!("the samplers: {}", if wrong { "WRONG" } else { "right" });
        }
        other => bail!("{other}: states, pass, picture or samplers"),
    }
    Ok(())
}
