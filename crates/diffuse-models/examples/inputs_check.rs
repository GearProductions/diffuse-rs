//! The pictures given to the image models, against ComfyUI's own code on the same inputs (`scripts/reference/inputs_ref.py`):
//!   - `inputs_check vae <flux2-vae> <Z-Image's vae> <vae.safetensors>`: FLUX's encoders, as Klein's tokens and Z-Image's
//!     latents;
//!   - `inputs_check klein <the distilled transformer> <klein.safetensors>`: a pass alone, with one reference and with two;
//!   - `inputs_check control <Z-Image's transformer folder> <the control> <Z-Image's vae> <control.safetensors>`: a pass
//!     alone, with a control picture, and with one and a picture to inpaint.
//!
//! Each is right when it is no further from the f32 result than 1.25 times ComfyUI's bf16 run. It loads the GPU for a few
//! seconds: not for a machine whose GPU drives a display.

use anyhow::{Context, Result, bail, ensure};
use diffuse_models::flux2::Products;
use diffuse_models::flux2_vae::Latents;
use diffuse_models::inputs::{Encoder, Picture, control_tokens};
use diffuse_models::sampler::Sampler;
use diffuse_models::{klein, load, zimage_pipeline};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::path::Path;

fn floats(file: &WeightFile, name: &str) -> Result<Vec<f32>> {
    Ok(file.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn shape(file: &WeightFile, name: &str) -> Result<Vec<u32>> {
    Ok(file.get(name).with_context(|| format!("the reference has no {name}"))?.shape.iter().map(|n| *n as u32).collect())
}

fn picture(file: &WeightFile, name: &str) -> Result<Picture> {
    let shape = shape(file, name)?;
    Picture::new(file.bytes(name)?.to_vec(), shape[1], shape[0])
}

/// The root mean square of `a - b` over that of `b`.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    let square = |v: &mut dyn Iterator<Item = f64>| v.map(|v| v * v).sum::<f64>();
    (square(&mut a.iter().zip(b).map(|(a, b)| (a - b) as f64)) / square(&mut b.iter().map(|b| *b as f64))).sqrt()
}

/// Whether `ours` is as near the exact result as ComfyUI's bf16 run, said.
fn judged(what: &str, ours: &[f32], theirs: &[f32], exact: &[f32]) -> Result<bool> {
    ensure!(ours.len() == exact.len() && theirs.len() == exact.len(), "{what}: {} numbers for {}", ours.len(), exact.len());
    let (us, them) = (apart(ours, exact), apart(theirs, exact));
    println!("{what}\n  diffuse-rs      error {us:.5}\n  ComfyUI, bf16   error {them:.5}");
    Ok(us.is_finite() && us <= 1.25 * them)
}

/// A pass's velocity from the picture a one-step sampling makes of it.
fn velocity(x: &[f32], picture: &[f32], sigma: f32) -> Vec<f32> {
    x.iter().zip(picture).map(|(x, p)| (x - p) / sigma).collect()
}

/// ComfyUI's latents of a token's numbers as channels, as Klein's tokens.
fn tokens(channels: &[f32], count: usize) -> Vec<f32> {
    let pixels = channels.len() / count;
    (0..channels.len()).map(|i| channels[(i % count) * pixels + i / count]).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(|a| a.as_str()).collect();
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let mut right = true;
    match words[..] {
        ["vae", flux2, flux1, reference] => {
            let reference = WeightFile::open(reference)?;
            for (file, latents, model) in [(flux2, Latents::Flux2, "klein"), (flux1, Latents::Flux1, "z_image")] {
                let file = WeightFile::open(file)?;
                for name in ["first", "second"] {
                    let picture = picture(&reference, name)?;
                    let encoder = Encoder::load(&gpu, &file, latents, picture.width, picture.height)?;
                    let start = std::time::Instant::now();
                    let ours = if model == "klein" { encoder.klein(&picture)? } else { encoder.z_image(&picture)? };
                    let took = start.elapsed().as_secs_f64() * 1e3;
                    let own = |kind: &str| -> Result<Vec<f32>> {
                        let latents = floats(&reference, &format!("{model}.{name}{kind}"))?;
                        Ok(if model == "klein" { tokens(&latents, 128) } else { latents })
                    };
                    let what = format!("{model}'s latents of {} x {}, encoded in {took:.0} ms", picture.width, picture.height);
                    right &= judged(&what, &ours, &own("")?, &own(".exact")?)?;
                }
            }
        }
        ["klein", transformer, reference] => {
            let (file, reference) = (WeightFile::open(transformer)?, WeightFile::open(reference)?);
            let (x, sigma) = (floats(&reference, "x")?, floats(&reference, "sigma")?[0]);
            let given = [floats(&reference, "reference.0")?, floats(&reference, "reference.1")?].concat();
            for (name, grids) in [("alone", &[][..]), ("one", &[(48, 64)]), ("two", &[(48, 64), (32, 40)])] {
                let transformer = klein::Transformer::with_references(&gpu, &file, 48, 64, grids, 1, false, Products::Bf16, 8)?;
                if !grids.is_empty() {
                    let numbers: u32 = grids.iter().map(|(rows, cols)| rows * cols * 128).sum();
                    transformer.references(&given[..numbers as usize])?;
                }
                let moves = Sampler::Euler.moves(&[sigma as f64, 0.0]);
                let context = reference.bytes("context")?;
                transformer.walk(context, &x, &moves, None, None, None, |_| Vec::new())?;
                let made = transformer.walk(context, &x, &moves, None, None, None, |_| Vec::new())?;
                let what = format!("a pass with references: {name}, {:.1} ms on the card", made.on_card.as_secs_f64() * 1e3);
                let theirs = floats(&reference, name)?;
                right &= judged(&what, &velocity(&x, &made.latents, sigma), &theirs, &floats(&reference, &format!("{name}.exact"))?)?;
            }
        }
        ["control", transformer, control, vae, reference] => {
            let (mut files, reference) = (load::opened(Path::new(transformer))?, WeightFile::open(reference)?);
            let (x, sigma, strength) = (floats(&reference, "x")?, floats(&reference, "sigma")?[0], floats(&reference, "strength")?[0]);
            let states = reference.bytes("states")?;
            let words = shape(&reference, "states")?[0];
            let (shown, own, mask) = (picture(&reference, "control")?, picture(&reference, "picture")?, floats(&reference, "mask")?);
            let vae = WeightFile::open(vae)?;
            // (The control's input as ComfyUI made it in floats, then as the engine makes it from the pictures.)
            let runs = [("alone", false), ("controlled", false), ("inpainted", false), ("controlled", true), ("inpainted", true)];
            for (name, own_input) in runs {
                let given = match name {
                    "alone" => None,
                    _ => {
                        if files.iter().all(|f| f.get("control_layers.0.after_proj.weight").is_none()) {
                            files.push(zimage_pipeline::control(WeightFile::open(control)?, strength)?);
                        }
                        let file = files.last().context("the control was just added")?;
                        let exact = floats(&reference, &format!("{name}.given.exact"))?;
                        let squares = exact.len() / 33;
                        if !own_input {
                            let (control, rest) = exact.split_at(16 * squares);
                            Some(control_tokens(file, control, &rest[..squares], &rest[squares..], shown.width / 16)?)
                        } else {
                            let encoder = Encoder::load(&gpu, &vae, Latents::Flux1, shown.width, shown.height)?;
                            Some(encoder.z_image_control(file, Some(&shown), (name == "inpainted").then_some((&own, &mask[..])))?)
                        }
                    }
                };
                let transformer = zimage_pipeline::Transformer::load(&gpu, &files, shown.height / 16, shown.width / 16, [words, words], 1, 8)?;
                if let Some(given) = &given {
                    transformer.controlled(given)?;
                }
                // (No guidance: the prompt's own prediction.)
                let moves = Sampler::Euler.moves(&[sigma as f64, 0.0]);
                transformer.walk([states, states], &x, &moves, 0.0, None, None, |_| Vec::new())?;
                let made = transformer.walk([states, states], &x, &moves, 0.0, None, None, |_| Vec::new())?;
                let from = if own_input { "its pictures encoded here" } else { "its latents ComfyUI's" };
                let from = if name == "alone" { "no control" } else { from };
                let what = format!("a guided step, {name}, {from}: {:.1} ms on the card", made.on_card.as_secs_f64() * 1e3);
                let theirs = floats(&reference, name)?;
                right &= judged(&what, &velocity(&x, &made.latents, sigma), &theirs, &floats(&reference, &format!("{name}.exact"))?)?;
            }
        }
        _ => bail!("inputs_check vae|klein|control, then the files (see the source)"),
    }
    println!("{}", if right { "right" } else { "WRONG" });
    Ok(())
}
