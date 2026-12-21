//! A model's samplings by each sampler, and from a picture of which a part is kept, against ComfyUI's own from the same
//! noises (`scripts/reference/walk_ref.py`, or `flux3_ref.py samplers`): what the checks of the models share.
//!
//! What a difference means: a sampling of few steps carries rounding a long way, by the noise, so ComfyUI's bf16 run is some way
//! from its f32 one too. A sampler is right when it is no further than 1.5 times that, or nearer than half the way to
//! any other sampler's result from the same noise.

use anyhow::Result;
use diffuse_models::sampler::{Kept, Move, Sampler, begun};
use diffuse_weights::WeightFile;

/// What a sampling starts from: its latents, what it keeps of a picture, and the fresh noises in the order they are drawn.
pub struct Start {
    pub x: Vec<f32>,
    pub kept: Option<Kept>,
    pub drawn: Vec<Vec<f32>>,
}

impl Start {
    /// The fresh noise of each call that asks for one.
    pub fn fresh(&self) -> impl FnMut(usize) -> Vec<f32> {
        let mut drawn = self.drawn.iter();
        move |_| drawn.next().cloned().unwrap_or_default()
    }
}

fn floats(file: &WeightFile, name: &str) -> Result<Vec<f32>> {
    Ok(file.bytes(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// The root mean square of `a - b`.
fn apart(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64).sqrt()
}

/// Whether every sampling is right, each said. `latent` is the numbers of a token. `sampled` samples along a schedule by a
/// sampler's moves, from each start: the latents each ends with.
pub fn right(
    reference: &WeightFile,
    latent: usize,
    mut sampled: impl FnMut(Sampler, &[f64], &[Move], &[Start]) -> Result<Vec<Vec<f32>>>,
) -> Result<bool> {
    let levels = |name: &str| -> Result<Vec<f64>> { Ok(reference.bytes(name)?.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect()) };
    let noises: Vec<Vec<f32>> = (0..).map_while(|seed| floats(reference, &format!("{seed}.noise")).ok()).collect();
    let (schedule, count, mut wrong) = (levels("sigmas")?, noises.len() as f64, noises.is_empty());
    for (name, sampler) in Sampler::ALL.into_iter().filter(|(name, _)| reference.get(&format!("0.{name}.exact")).is_some()) {
        let drawn = |seed: usize| (0..).map_while(|i| floats(reference, &format!("{seed}.{name}.noise.{i}")).ok()).collect();
        let starts: Vec<Start> = noises.iter().enumerate().map(|(seed, x)| Start { x: x.clone(), kept: None, drawn: drawn(seed) }).collect();
        let (mut each, mut us, mut them, mut other) = (Vec::new(), 0.0, 0.0, f64::INFINITY);
        for (seed, ours) in sampled(sampler, &schedule, &sampler.moves(&schedule), &starts)?.iter().enumerate() {
            let exact = floats(reference, &format!("{seed}.{name}.exact"))?;
            let (a, b) = (apart(ours, &exact), apart(&floats(reference, &format!("{seed}.{name}.out"))?, &exact));
            each.push(format!("{a:.3}/{b:.3}"));
            (us, them) = (us + a / count, them + b / count);
            for (another, _) in Sampler::ALL.iter().filter(|(another, _)| *another != name) {
                if let Ok(theirs) = floats(reference, &format!("{seed}.{another}.exact")) {
                    other = other.min(apart(&theirs, &exact));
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
    let (schedule, latents, mask) = (levels("kept.sigmas")?, floats(reference, "kept.latents")?, floats(reference, "kept.mask")?);
    // (A number a token, or laid out as the latents.)
    let mask: Vec<f32> = if mask.len() == latents.len() { mask } else { mask.iter().flat_map(|m| std::iter::repeat_n(*m, latent)).collect() };
    let start = |noise: &Vec<f32>| Start {
        x: begun(schedule[0], noise, &latents),
        kept: Some(Kept { latents: latents.clone(), noise: noise.clone(), mask: mask.clone() }),
        drawn: Vec::new(),
    };
    let starts: Vec<Start> = noises.iter().map(start).collect();
    for (seed, ours) in sampled(Sampler::Euler, &schedule, &Sampler::Euler.moves(&schedule), &starts)?.iter().enumerate() {
        let exact = floats(reference, &format!("{seed}.kept.exact"))?;
        let (a, b, given) = (apart(ours, &exact), apart(&floats(reference, &format!("{seed}.kept.out"))?, &exact), apart(&latents, &exact));
        // (Outside the mask the latents are the picture's own.)
        let own = ours.iter().zip(&latents).zip(&mask).filter(|(_, m)| **m == 0.0).map(|((a, b), _)| (a - b).abs()).fold(0.0, f32::max);
        let right = (a <= 1.5 * b || a <= given / 4.0) && own < 1e-4;
        wrong |= !right;
        println!(
            "kept, seed {seed}: diffuse-rs {a:.4}, ComfyUI bf16 {b:.4}, the picture given {given:.3}, where it is kept {own:.6} from it at most: {}",
            if right { "right" } else { "WRONG" }
        );
    }
    Ok(!wrong)
}
