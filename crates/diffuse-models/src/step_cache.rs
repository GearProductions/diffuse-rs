//! Steps skipped: a call of the model whose answer is expected to be what the last ones say it will be is not made. When,
//! is EasyCache's rule (https://arxiv.org/abs/2507.02860). Off unless asked for: the picture is no longer the one the
//! model would have made, only near it.
//!
//! The model's velocity changes with the latents it is given, and by how much for how much is a ratio that settles
//! after the first steps. So the change since the last call is guessed before a call is made: the ratio last measured,
//! times how far the latents have moved, over the velocity's own size. The guesses add up from one skipped call to
//! the next, and when their sum reaches the threshold the model is called again.
//!
//! A skipped call's velocity goes on along the line through the last two calls the model made, as far as the latents have
//! moved. (EasyCache's own takes the last difference between the velocity and the latents as it was: with the same calls
//! skipped, a picture further from the whole sampling's by 1.5 to 3.7 dB on FLUX.2 Klein, and on MOSS-Image as near at 0.1
//! and 1.1 dB further at 0.2; `docs/BENCH.md`.)
//!
//! What is cached and what decides is the velocity a step follows, after the guidance, where EasyCache looks at the
//! prompt's own pass: a guided step's passes are all made or all skipped either way, and one velocity a step is read from
//! the card in place of two.

use anyhow::{Result, ensure};

use crate::sampler::{Kept, Move};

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
    /// How far the latents had moved before the last call the model made, and the velocity's change with it.
    moved: f64,
    change: Vec<f32>,
    /// The size (mean of absolute values) of the velocity the call before gave.
    size: f64,
    /// How much the velocity changed for how much the latents did, between the last two calls the model made.
    ratio: f64,
    /// The guesses since the last call the model made, summed.
    drift: f64,
}

/// A call's velocity of the latents `x`, by a `model` that is shown what is `kept` of a picture at the call's noise level, if
/// anything is, and is not asked where the `cache` skips it.
pub(crate) fn velocity(
    kept: Option<&Kept>,
    cache: Option<&mut StepCache>,
    level: f64,
    x: &[f32],
    model: impl FnOnce(&[f32]) -> Result<Vec<f32>>,
) -> Result<Vec<f32>> {
    let model = |x: &[f32]| match cache {
        Some(cache) => cache.velocity(x, model),
        None => model(x),
    };
    match kept {
        Some(kept) => kept.velocity(level, x, model),
        None => model(x),
    }
}

fn mean(of: impl Iterator<Item = f32>, count: usize) -> f64 {
    of.map(|v| v.abs() as f64).sum::<f64>() / count.max(1) as f64
}

fn apart(a: &[f32], b: &[f32]) -> f64 {
    mean(a.iter().zip(b).map(|(a, b)| a - b), a.len())
}

impl StepCache {
    /// The threshold when none is said: `docs/BENCH.md` has what it costs. (The paper's 0.05 skipped nothing in
    /// FLUX.2 Klein's 50 steps.)
    pub const THRESHOLD: f64 = 0.1;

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
                    stream.moved = moved;
                    stream.change = velocity.iter().zip(&stream.velocity).map(|(now, was)| now - was).collect();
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
    /// The velocity at the latents `x`, on the straight line through the last two calls the model made.
    fn reused(&self, x: &[f32]) -> Vec<f32> {
        let by = if self.moved > 0.0 { apart(x, &self.latents) / self.moved } else { 0.0 } as f32;
        self.velocity.iter().zip(&self.change).map(|(v, change)| v + by * change).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::Sampler;

    /// A sampling's latents, one number, along `xs`, by a model whose velocity is `of` them: what each call gave, and those
    /// skipped.
    fn along(cache: &mut StepCache, xs: &[f32], of: impl Fn(f32) -> f32) -> Vec<f32> {
        xs.iter().map(|&x| cache.velocity(&[x], |x| Ok(vec![of(x[0])])).unwrap()[0]).collect()
    }

    #[test]
    fn a_call_is_skipped_while_the_guessed_changes_add_up_to_less_than_the_threshold() {
        // Fifteen calls, the first three always made. The latents fall by 1 a call from 20; the velocity is 10 and half of
        // them, so that the ratio is 0.5 for good.
        let xs: Vec<f32> = (0..15).map(|i| 20.0 - i as f32).collect();
        let mut cache = StepCache::new(0.1, 15).unwrap();
        let made = along(&mut cache, &xs, |x| 10.0 + 0.5 * x);
        // By hand: call 2's velocity is 19. Call 3 is guessed 0.5 * 1 / 19 = 0.0263 away: skipped, and its velocity
        // 19 - 0.5 = 18.5. Call 4, 0.0263 + 0.5 / 18.5 = 0.0533: skipped, 18. Call 5, 0.0533 + 0.5 / 18 = 0.0811: skipped.
        // Call 6, 0.0811 + 0.5 / 17.5 = 0.1097: made, 17. From there 0.0294, 0.0597, 0.0910, 0.1232: made at call 10, 15.
        // Then 0.0333, 0.0678, 0.1035: made at call 13. The last is made whatever is guessed. (A line is followed exactly.)
        assert_eq!(made, (0..15).map(|i| 20.0 - 0.5 * i as f32).collect::<Vec<_>>());
        assert_eq!((cache.skipped(), cache.calls()), (&[3, 4, 5, 7, 8, 9, 11, 12][..], 15));
    }

    #[test]
    fn a_skipped_call_goes_on_along_the_last_two_by_how_far_the_latents_have_moved() {
        let mut cache = StepCache::new(0.5, 15).unwrap();
        // The squares of 20, 19 and 18 are 400, 361 and 324: 37 less for each 1, a change of 0.114 expected at 17 (whose
        // square is 289), and at 14.5, 0.114 + 2.5 * 37 / 287 = 0.436.
        assert_eq!(along(&mut cache, &[20.0, 19.0, 18.0, 17.0, 14.5], |x| x * x), [400.0, 361.0, 324.0, 287.0, 324.0 - 3.5 * 37.0]);
        assert_eq!(cache.skipped(), [3, 4]);
    }

    #[test]
    fn a_velocity_that_does_not_change_is_not_asked_for_again_and_one_that_does_is() {
        let xs: Vec<f32> = (0..20).map(|i| 1.0 - i as f32 / 20.0).collect();
        let mut still = StepCache::new(0.05, 20).unwrap();
        along(&mut still, &xs, |_| 3.0);
        // (A fifth of the calls, and the last, are made.)
        assert_eq!(still.skipped(), (4..19).collect::<Vec<_>>());
        let mut wild = StepCache::new(0.05, 20).unwrap();
        let made = along(&mut wild, &xs, |x| (-8.0 * x).exp());
        assert!(wild.skipped().is_empty() && made.iter().zip(&xs).all(|(v, x)| *v == (-8.0 * x).exp()));
    }

    #[test]
    fn of_two_streams_the_one_that_changes_most_decides_and_one_kept_as_it_is_says_nothing() {
        let mut cache = StepCache::new(0.05, 20).unwrap();
        for i in 0..20 {
            let (still, wild) = ([1.0 - i as f32 / 20.0], [2.0 - i as f32 / 10.0]);
            cache.velocities([&still, &wild], || Ok([vec![3.0], vec![(-4.0 * wild[0]).exp()]])).unwrap();
        }
        assert!(cache.skipped().is_empty());
        // (A stream given whole: its latents do not move and its velocity is nothing.)
        let mut cache = StepCache::new(0.05, 20).unwrap();
        for i in 0..20 {
            let [_, given] = cache.velocities([&[1.0 - i as f32 / 20.0], &[0.7]], || Ok([vec![3.0], vec![0.0]])).unwrap();
            assert_eq!(given, [0.0]);
        }
        assert_eq!(cache.skipped().len(), 15);
    }

    #[test]
    fn few_steps_fresh_noise_and_a_threshold_of_nothing_are_refused() {
        let levels: Vec<f64> = (0..=20).rev().map(|i| i as f64 / 20.0).collect();
        for (name, sampler) in Sampler::ALL {
            assert_eq!(StepCache::of(0.05, &sampler.moves(&levels)).is_err(), sampler.draws(), "{name}");
        }
        assert!(StepCache::new(0.05, 11).is_err() && StepCache::new(0.05, 12).is_ok());
        assert!(StepCache::new(0.0, 20).is_err() && StepCache::new(1.5, 20).is_err() && StepCache::new(f64::NAN, 20).is_err());
    }
}
