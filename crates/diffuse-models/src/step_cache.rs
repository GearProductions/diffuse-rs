//! Steps skipped: a call of the model whose answer is expected to be what the last ones say it will be is not made
//! (EasyCache, https://arxiv.org/abs/2507.02860). Off unless asked for: the picture is no longer the one the model
//! would have made, only near it.
//!
//! The model's velocity changes with the latents it is given, and by how much for how much is a ratio that settles
//! after the first steps. So the change since the last call is guessed before a call is made: the ratio last measured,
//! times how far the latents have moved, over the velocity's own size. The guesses add up from one skipped call to
//! the next, and when their sum reaches the threshold the model is called again. A skipped call's velocity is its
//! latents plus the last difference seen between the velocity and the latents.
//!
//! What is cached is the velocity a step follows, after the guidance: a guided step's passes are all made or all
//! skipped, and since the guided velocity is a sum of theirs whose weights add up to one, the reuse is the same as
//! pass by pass.

use anyhow::{Result, ensure};

use crate::sampler::Move;

/// A sampling's cache: made for its calls, and asked for each in order.
#[derive(Clone, Debug)]
pub struct StepCache {
    threshold: f64,
    calls: usize,
    /// The calls asked for so far, how many of them the model made, and which were skipped.
    asked: usize,
    made: usize,
    skipped: Vec<usize>,
    /// One, or the picture's and the sound's.
    streams: Vec<Stream>,
}

#[derive(Clone, Debug, Default)]
struct Stream {
    /// The latents of the call before.
    before: Vec<f32>,
    /// The latents and the velocity of the last call the model made.
    latents: Vec<f32>,
    velocity: Vec<f32>,
    /// The size (mean of absolute values) of the velocity the call before gave.
    size: f64,
    /// How much the velocity changed for how much the latents did, between the last two calls the model made.
    ratio: f64,
    /// The guesses since the last call the model made, summed.
    drift: f64,
}

fn mean(of: impl Iterator<Item = f32>, count: usize) -> f64 {
    of.map(|v| v.abs() as f64).sum::<f64>() / count.max(1) as f64
}

fn apart(a: &[f32], b: &[f32]) -> f64 {
    mean(a.iter().zip(b).map(|(a, b)| a - b), a.len())
}

impl StepCache {
    /// The threshold when none is said: `docs/BENCH.md` has what it costs.
    pub const THRESHOLD: f64 = 0.05;

    /// The fewest calls a sampling is cached at: with fewer, each step moves so far that nothing is like the one before.
    pub const CALLS: usize = 12;

    /// For a sampling of so many calls. `threshold` is how far the velocity may be expected to have changed, as a part of
    /// its size, before the model is asked again.
    pub fn new(threshold: f64, calls: usize) -> Result<StepCache> {
        ensure!(threshold > 0.0 && threshold <= 1.0, "the cache's threshold is over 0 and up to 1, not {threshold}");
        ensure!(
            calls >= Self::CALLS,
            "steps are skipped in samplings of {} calls of the model or more, not of {calls}: in so few, every one counts",
            Self::CALLS
        );
        Ok(StepCache { threshold, calls, asked: 0, made: 0, skipped: Vec::new(), streams: Vec::new() })
    }

    /// For the calls of a sampler. Those that draw fresh noise are refused: it moves the latents each step by far more
    /// than the model does, and the velocity points away from that very noise, so that no call is like the one before.
    pub fn of(threshold: f64, moves: &[Move]) -> Result<StepCache> {
        ensure!(moves.iter().all(|m| m.noise == 0.0), "steps are not skipped with a sampler that draws fresh noise: use euler, res-2m or res-2s");
        Self::new(threshold, moves.len())
    }

    /// The first calls, always made: the picture is laid out there.
    fn first(&self) -> usize {
        (self.calls / 5).max(3)
    }

    /// The calls skipped, by their places.
    pub fn skipped(&self) -> &[usize] {
        &self.skipped
    }

    /// The calls there have been, and will be when the sampling is done.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// The next call's velocity of the latents `x`: `model`'s, or what the last ones say it is.
    pub fn velocity(&mut self, x: &[f32], model: impl FnOnce(&[f32]) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        let [velocity] = self.velocities([x], || Ok([model(x)?]))?;
        Ok(velocity)
    }

    /// The same of latents in several streams: the one expected to have changed the most decides for all.
    pub fn velocities<const N: usize>(&mut self, x: [&[f32]; N], model: impl FnOnce() -> Result<[Vec<f32>; N]>) -> Result<[Vec<f32>; N]> {
        let call = self.asked;
        self.asked += 1;
        self.streams.resize_with(N, Stream::default);
        for (stream, x) in self.streams.iter_mut().zip(x).filter(|(s, _)| s.size > 0.0) {
            stream.drift += stream.ratio * apart(x, &stream.before) / stream.size;
        }
        let drift = self.streams.iter().map(|s| s.drift).fold(0.0, f64::max);
        let skip = self.made >= 2 && call >= self.first() && call + 1 < self.calls && drift < self.threshold;
        let velocities = if skip {
            self.skipped.push(call);
            std::array::from_fn(|s| self.streams[s].reused(x[s]))
        } else {
            let velocities = model()?;
            for ((stream, x), velocity) in self.streams.iter_mut().zip(x).zip(&velocities) {
                ensure!(velocity.len() == x.len(), "a velocity of {} numbers for latents of {}", velocity.len(), x.len());
                if self.made > 0 {
                    let moved = apart(x, &stream.latents);
                    stream.ratio = if moved > 0.0 { apart(velocity, &stream.velocity) / moved } else { 0.0 };
                }
                (stream.latents, stream.velocity, stream.drift) = (x.to_vec(), velocity.clone(), 0.0);
            }
            self.made += 1;
            velocities
        };
        for ((stream, x), velocity) in self.streams.iter_mut().zip(x).zip(&velocities) {
            stream.size = mean(velocity.iter().copied(), velocity.len());
            stream.before = x.to_vec();
        }
        Ok(velocities)
    }
}

impl Stream {
    fn reused(&self, x: &[f32]) -> Vec<f32> {
        // (Trying the ways: DIFFUSE_CACHE_WAY.)
        let each = x.iter().zip(&self.velocity).zip(&self.latents);
        match std::env::var("DIFFUSE_CACHE_WAY").as_deref() {
            Ok("same") => self.velocity.clone(),
            Ok("sum") => each.map(|((x, v), l)| v + (l - x)).collect(),
            _ => each.map(|((x, v), l)| x + (v - l)).collect(),
        }
    }
}
