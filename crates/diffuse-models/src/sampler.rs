//! How a sampling moves from the noise to the picture, for the models trained on straight paths (`x = (1 - sigma)
//! picture + sigma noise`, the velocity `noise - picture`): Euler's steps, and ComfyUI's `euler_ancestral`, `lcm`,
//! `er_sde` and `res_multistep`, and the two-call `res_2s`.
//!
//! Each is a table of `Move`s, one a call of the model: what level to call it at, and the weights with which the
//! latents, the pictures it has predicted and a fresh noise add up to the latents of the next call. The table is made
//! before the first step, from the noise levels alone. `walk` follows one with a model given as a function.

use anyhow::{Result, bail, ensure};

/// A way to sample. Euler's is what every model here is published with; the others trade a step's cost, its accuracy
/// and fresh noise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sampler {
    /// A straight line along each prediction.
    #[default]
    Euler,
    /// Each step goes further down than its level and comes back up with fresh noise (ComfyUI's
    /// `sample_euler_ancestral_RF`, eta 1).
    EulerAncestral,
    /// Each prediction noised afresh to the next level: for models distilled to consistency.
    Lcm,
    /// The reverse-time equation solved to the third order with the two predictions before, and fresh noise (the VP
    /// ER-SDE-Solver-3, https://arxiv.org/abs/2309.06169).
    ErSde,
    /// The exponential integrator of the second order in two calls a step: the second at the level halfway in
    /// logarithm (https://arxiv.org/abs/2308.02157; RES4LYF's `res_2s`, LTX's `res2s`, without fresh noise).
    Res2s,
    /// The same in one call a step, with the prediction before (ComfyUI's `res_multistep`, RES4LYF's `res_2m`).
    Res2m,
}

/// One call of the model and what follows it: the latents become `latents` times the ones the model was given, plus
/// `start` times those the step began with, plus the predicted pictures by their weights (`pictures`: this call's,
/// the one before's, the one before that's), plus `noise` times a fresh noise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    /// The noise level the model is called at.
    pub sigma: f64,
    pub latents: f64,
    pub start: f64,
    pub pictures: [f64; 3],
    pub noise: f64,
    /// Whether the call ends a step: what follows begins the next one.
    pub ends: bool,
}

/// A level this near the picture is its end: the second-order samplers step to it straight, as they do to 0. (Ideogram's
/// schedule ends at 0.00055: over a step of so many noise levels' logarithms they would weigh one prediction 8 times and
/// take away the one before 7 times.)
const END: f64 = 1e-3;

/// `(e^z - 1) / z`.
fn phi1(z: f64) -> f64 {
    if z.abs() < 1e-10 { 1.0 } else { z.exp_m1() / z }
}

/// `(e^z - 1 - z) / z^2`.
fn phi2(z: f64) -> f64 {
    // (Its series where the difference has lost its digits.)
    if z.abs() < 1e-3 { 0.5 + z / 6.0 + z * z / 24.0 } else { (z.exp_m1() - z) / (z * z) }
}

impl Sampler {
    pub const ALL: [(&'static str, Sampler); 6] = [
        ("euler", Sampler::Euler),
        ("euler-ancestral", Sampler::EulerAncestral),
        ("lcm", Sampler::Lcm),
        ("er-sde", Sampler::ErSde),
        ("res-2s", Sampler::Res2s),
        ("res-2m", Sampler::Res2m),
    ];

    /// The sampler of that name, ComfyUI's spelling of it (`euler_ancestral`, `res_multistep`) taken too.
    pub fn named(name: &str) -> Result<Sampler> {
        let plain = name.replace('_', "-");
        let plain = if plain == "res-multistep" { "res-2m" } else { &plain };
        match Self::ALL.iter().find(|(n, _)| *n == plain) {
            Some((_, sampler)) => Ok(*sampler),
            None => bail!("{name} is not a sampler: {}", Self::ALL.map(|(n, _)| n).join(", ")),
        }
    }

    pub fn name(self) -> &'static str {
        Self::ALL.iter().find(|(_, s)| *s == self).expect("every sampler has a name").0
    }

    /// Whether it draws fresh noise on the way.
    pub fn draws(self) -> bool {
        matches!(self, Sampler::EulerAncestral | Sampler::Lcm | Sampler::ErSde)
    }

    /// The calls of the model that `steps` steps make, at most: what a transformer is laid out for.
    pub fn calls(self, steps: u32) -> u32 {
        if self == Sampler::Res2s { 2 * steps } else { steps }
    }

    /// The calls along `sigmas`: noise levels from the first call's down to the last, usually 0.
    pub fn moves(self, sigmas: &[f64]) -> Vec<Move> {
        assert!(sigmas.len() >= 2, "a sampling is at least one step");
        assert!(sigmas.windows(2).all(|w| w[0] > w[1]) && sigmas[sigmas.len() - 1] >= 0.0, "noise levels go down, to 0 at least");
        let plain = |sigma: f64| Move { sigma, latents: 0.0, start: 0.0, pictures: [0.0; 3], noise: 0.0, ends: true };
        // The last step, to no noise at all, is the prediction itself, whatever the sampler.
        let whole = |sigma: f64| Move { pictures: [1.0, 0.0, 0.0], ..plain(sigma) };
        let euler = |from: f64, to: f64| Move { latents: to / from, pictures: [1.0 - to / from, 0.0, 0.0], ..plain(from) };
        let steps = sigmas.windows(2).map(|w| (w[0], w[1]));
        match self {
            Sampler::Euler => steps.map(|(from, to)| euler(from, to)).collect(),
            Sampler::Lcm => {
                let step = |(from, to): (f64, f64)| Move { pictures: [1.0 - to, 0.0, 0.0], noise: to, ..plain(from) };
                steps.map(step).collect()
            }
            Sampler::EulerAncestral => {
                let step = |(from, to): (f64, f64)| {
                    if to == 0.0 {
                        return whole(from);
                    }
                    let down = to * to / from;
                    let (scale, ratio) = ((1.0 - to) / (1.0 - down), down / from);
                    let fresh = (to * to - (down * scale).powi(2)).max(0.0).sqrt();
                    Move { latents: scale * ratio, pictures: [scale * (1.0 - ratio), 0.0, 0.0], noise: fresh, ..plain(from) }
                };
                steps.map(step).collect()
            }
            Sampler::Res2m => {
                let step = |(i, (from, to)): (usize, (f64, f64))| {
                    if to == 0.0 {
                        return whole(from);
                    }
                    if i == 0 || to < END {
                        return euler(from, to);
                    }
                    let h = (from / to).ln();
                    let before = (from / sigmas[i - 1]).ln() / h;
                    let (one, two) = (phi1(-h), phi2(-h) / before);
                    Move { latents: to / from, pictures: [h * (one - two), h * two, 0.0], ..plain(from) }
                };
                steps.enumerate().map(step).collect()
            }
            Sampler::Res2s => {
                let step = |(from, to): (f64, f64)| {
                    if to == 0.0 {
                        return vec![whole(from)];
                    }
                    if to < END {
                        return vec![euler(from, to)];
                    }
                    let (h, middle) = ((from / to).ln(), (from * to).sqrt());
                    let second = h * phi2(-h) / 0.5;
                    let first = h * phi1(-h) - second;
                    vec![Move { ends: false, ..euler(from, middle) }, Move { start: to / from, pictures: [second, first, 0.0], ..plain(middle) }]
                };
                steps.flat_map(step).collect()
            }
            Sampler::ErSde => {
                // (Pure noise has no ratio of picture to noise: it is called a hair under, as ComfyUI does.)
                let mut sigmas = sigmas.to_vec();
                sigmas[0] = sigmas[0].min(1.0 - 1e-4);
                let ratio: Vec<f64> = sigmas.iter().map(|s| s / (1.0 - s)).collect();
                let scaler = |x: f64| x * (x.powf(0.3).exp() + 10.0);
                let step = |i: usize| {
                    let (from, to) = (sigmas[i], sigmas[i + 1]);
                    if to == 0.0 {
                        return whole(from);
                    }
                    let (s, t) = (ratio[i], ratio[i + 1]);
                    let picture = 1.0 - to;
                    let r = scaler(t) / scaler(s);
                    // By the order: what the prediction, its slope and the slope's slope weigh.
                    let mut pictures = [1.0 - r, 0.0, 0.0];
                    if i >= 1 {
                        let (dt, points) = (t - s, 200);
                        let part = -dt / points as f64;
                        let at = |k: i32| t + k as f64 * part;
                        let sum = |f: &dyn Fn(f64) -> f64| (0..points).map(|k| f(at(k)) / scaler(at(k))).sum::<f64>() * part;
                        let slope = dt + sum(&|_| 1.0) * scaler(t);
                        let a = slope / (s - ratio[i - 1]);
                        pictures[0] += a;
                        pictures[1] -= a;
                        if i >= 2 {
                            let bend = dt * dt / 2.0 + sum(&|x| x - s) * scaler(t);
                            let b = bend / ((s - ratio[i - 2]) / 2.0);
                            let (now, then) = (b / (s - ratio[i - 1]), b / (ratio[i - 1] - ratio[i - 2]));
                            pictures[0] += now;
                            pictures[1] -= now + then;
                            pictures[2] += then;
                        }
                    }
                    let fresh = (t * t - (s * r).powi(2)).max(0.0).sqrt();
                    Move { latents: (1.0 - to) / (1.0 - from) * r, pictures: pictures.map(|p| p * picture), noise: picture * fresh, ..plain(from) }
                };
                (0..sigmas.len() - 1).map(step).collect()
            }
        }
    }
}

/// The fresh noise of a sampling's call: the same for the same seed and call on every machine, and not the noise the
/// sampling starts from (`klein::noise(seed)`).
pub fn fresh(seed: u64, call: usize, count: usize) -> Vec<f32> {
    let mut z = seed ^ (call as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    z = (z ^ (z >> 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    crate::klein::noise(z ^ (z >> 32), count)
}

/// The noise levels of a sampling from a picture: `schedule` (of a number of steps) made finer and its last `steps` steps
/// kept, so that `strength` 1 begins from noise alone and 0.5 halfway along the schedule, always in `steps` steps
/// (ComfyUI's `denoise`).
pub fn levels(steps: u32, strength: f64, schedule: impl Fn(u32) -> Vec<f64>) -> Result<Vec<f64>> {
    ensure!(strength > 0.0 && strength <= 1.0, "the strength is over 0 and up to 1, not {strength}");
    if strength > 0.9999 {
        return Ok(schedule(steps));
    }
    let all = schedule((steps as f64 / strength) as u32);
    // (A schedule may have fewer levels than its steps: MOSS-Image's, past a few hundred.)
    Ok(all[all.len().saturating_sub(1 + steps as usize)..].to_vec())
}

/// The levels a transformer is laid out with for a sampler's calls: each call's, then the one the last lands on. (A model
/// distilled to jump is told where a call lands: on the next call's level, as ComfyUI tells it the schedule's next.)
pub fn called(moves: &[Move], schedule: &[f64]) -> Vec<f64> {
    moves.iter().map(|m| m.sigma).chain(schedule.last().copied()).collect()
}

/// What a sampling from a picture begins with at a noise level: the picture's latents and noise, mixed.
pub fn begun(level: f64, noise: &[f32], latents: &[f32]) -> Vec<f32> {
    let s = level as f32;
    noise.iter().zip(latents).map(|(n, l)| s * n + (1.0 - s) * l).collect()
}

/// What a sampling keeps of a picture (inpainting): each number of the latents is made anew by as much as `mask` says, 1
/// wholly and 0 not at all. All three laid out as the sampling's latents.
#[derive(Clone, Debug)]
pub struct Kept {
    pub latents: Vec<f32>,
    pub noise: Vec<f32>,
    pub mask: Vec<f32>,
}

impl Kept {
    /// The same laid out otherwise (a model's tokens).
    pub fn laid_out(&self, by: impl Fn(&[f32]) -> Vec<f32>) -> Kept {
        Kept { latents: by(&self.latents), noise: by(&self.noise), mask: by(&self.mask) }
    }

    /// The velocity of `model` at a noise level, for latents of which it is shown the picture's own, noised to that level,
    /// where they are kept, and whose prediction there is the picture itself (ComfyUI's `KSamplerX0Inpaint`).
    pub fn velocity(&self, level: f64, x: &[f32], model: impl FnOnce(&[f32]) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        let count = x.len();
        ensure!([&self.latents, &self.noise, &self.mask].iter().all(|v| v.len() == count), "what is kept is not laid out as the latents");
        let s = level as f32;
        let kept = || self.mask.iter().zip(&self.latents).zip(&self.noise);
        let shown: Vec<f32> = x.iter().zip(kept()).map(|(x, ((m, l), n))| m * x + (1.0 - m) * (s * n + (1.0 - s) * l)).collect();
        let mut velocity = model(&shown)?;
        ensure!(velocity.len() == count, "a velocity of {} numbers for latents of {count}", velocity.len());
        for (((v, x), shown), ((m, l), _)) in velocity.iter_mut().zip(x).zip(&shown).zip(kept()) {
            let picture = m * (shown - s * *v) + (1.0 - m) * l;
            *v = (x - picture) / s;
        }
        Ok(velocity)
    }
}

/// Follows `moves` from the latents `x`. `velocity` is the model: of a call's place in the table, and the latents;
/// `noise` draws a call's fresh noise. The latents after the last call.
pub fn walk(
    moves: &[Move],
    mut x: Vec<f32>,
    mut velocity: impl FnMut(usize, &[f32]) -> Result<Vec<f32>>,
    mut noise: impl FnMut(usize) -> Vec<f32>,
) -> Result<Vec<f32>> {
    let mut start = moves.iter().any(|m| m.start != 0.0).then(|| x.clone());
    let mut before: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let deep = moves.iter().map(|m| if m.pictures[2] != 0.0 { 2 } else { u8::from(m.pictures[1] != 0.0) }).max().unwrap_or(0);
    for (call, m) in moves.iter().enumerate() {
        let mut picture = velocity(call, &x)?;
        ensure!(picture.len() == x.len(), "a velocity of {} numbers for latents of {}", picture.len(), x.len());
        let sigma = m.sigma as f32;
        picture.iter_mut().zip(&x).for_each(|(v, x)| *v = x - sigma * *v);
        let (keep, now) = (m.latents as f32, m.pictures[0] as f32);
        x.iter_mut().zip(&picture).for_each(|(x, p)| *x = keep * *x + now * p);
        let mut add = |by: f64, of: &[f32]| {
            if by != 0.0 {
                let by = by as f32;
                x.iter_mut().zip(of).for_each(|(x, v)| *x += by * v);
            }
        };
        add(m.pictures[1], &before[0]);
        add(m.pictures[2], &before[1]);
        if let Some(start) = &start {
            add(m.start, start);
        }
        if m.noise != 0.0 {
            let drawn = noise(call);
            ensure!(drawn.len() == picture.len(), "a noise of {} numbers for latents of {}", drawn.len(), picture.len());
            add(m.noise, &drawn);
        }
        if deep >= 1 {
            before.swap(0, 1);
            before[0] = picture;
        }
        if let Some(start) = start.as_mut().filter(|_| m.ends) {
            start.copy_from_slice(&x);
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEVELS: [f64; 6] = [1.0, 0.9, 0.75, 0.5, 0.2, 0.0];

    #[test]
    fn a_strength_keeps_the_end_of_a_finer_schedule() {
        let schedule = |steps: u32| (0..=steps).map(|i| 1.0 - i as f64 / steps as f64).collect::<Vec<_>>();
        assert_eq!(levels(4, 1.0, schedule).unwrap(), schedule(4));
        assert_eq!(levels(4, 0.5, schedule).unwrap(), [0.5, 0.375, 0.25, 0.125, 0.0]);
        // (Four steps at 0.6 are the last four of six.)
        assert_eq!(levels(4, 0.6, schedule).unwrap(), schedule(6)[2..]);
        assert!(levels(4, 0.0, schedule).is_err() && levels(4, 1.5, schedule).is_err());
        // (One that has no more than three levels however many steps are asked for.)
        assert_eq!(levels(4, 0.5, |_| vec![1.0, 0.5, 0.0]).unwrap(), [1.0, 0.5, 0.0]);
        assert_eq!(begun(0.25, &[4.0, 0.0], &[0.0, 8.0]), [1.0, 6.0]);
    }

    #[test]
    fn a_call_lands_on_the_next_one_s_level() {
        let schedule = [1.0, 0.64, 0.25, 0.0];
        assert_eq!(called(&Sampler::Euler.moves(&schedule), &schedule), schedule);
        // (Two calls a step, the second halfway in logarithm; the last step one.)
        let calls = called(&Sampler::Res2s.moves(&schedule), &schedule);
        assert!(calls.iter().zip([1.0, 0.8, 0.64, 0.4, 0.25, 0.0]).all(|(a, b)| (a - b).abs() < 1e-12) && calls.len() == 6, "{calls:?}");
    }

    #[test]
    fn what_is_kept_ends_as_it_was_and_is_shown_noised() {
        let kept = Kept { latents: vec![0.5, -1.0, 2.0], noise: vec![1.0, 0.25, -0.5], mask: vec![1.0, 0.0, 0.5] };
        for (name, sampler) in Sampler::ALL {
            let moves = sampler.moves(&LEVELS);
            let mut shown = Vec::new();
            let velocity = |call: usize, x: &[f32]| {
                kept.velocity(moves[call].sigma, x, |given| {
                    shown.push(given[1]);
                    Ok(given.iter().map(|x| x.sin()).collect())
                })
            };
            let end = walk(&moves, kept.noise.clone(), velocity, |_| vec![0.1, 0.2, 0.3]).unwrap();
            assert!((end[1] + 1.0).abs() < 1e-6, "{name} ends with {end:?}");
            // (The kept number is shown as the picture's own at the call's level.)
            for (given, m) in shown.iter().zip(&moves) {
                let own = m.sigma * 0.25 - (1.0 - m.sigma);
                assert!((*given as f64 - own).abs() < 1e-6, "{name}: {given} at {}", m.sigma);
            }
        }
        // One call by hand: x 0.8 at 0.5 with a velocity of 0.2 is a picture of 0.7; half of it is kept, 2.
        let half = Kept { latents: vec![2.0], noise: vec![-0.5], mask: vec![0.5] };
        let v = half.velocity(0.5, &[0.8], |given| Ok(vec![(given[0] - 0.7) / 0.5])).unwrap();
        assert!((0.8 - 0.5 * v[0] - (0.5 * 0.7 + 0.5 * 2.0)).abs() < 1e-6);
    }

    /// A made-up model of three numbers, and noises of its own for each draw.
    fn toy(sampler: Sampler, levels: &[f64]) -> Vec<f32> {
        let moves = sampler.moves(levels);
        let velocity = |call: usize, x: &[f32]| {
            let s = moves[call].sigma as f32;
            Ok(x.iter().map(|x| (1.3 * x + s).sin() + 0.4 * x * s).collect())
        };
        let mut drawn = 0;
        let noise = |_: usize| {
            let i = drawn;
            drawn += 1;
            [0.5f32, -0.25, 1.5].iter().map(|v| v * if i % 2 == 0 { 1.0 } else { -0.75 } + 0.1 * i as f32).collect()
        };
        walk(&moves, vec![0.3, -1.2, 2.0], velocity, noise).unwrap()
    }

    #[test]
    fn each_sampler_ends_where_comfyuis_does() {
        // ComfyUI's functions run in double precision on the same model, levels and noises: down to 0, and stopping at
        // the level before it (`res_2s` is its `sample_seeds_2` without noise, r 0.5, `phi_2`, on logarithms of the
        // levels; `res_2m` its `sample_res_multistep`).
        let theirs = [
            (Sampler::EulerAncestral, [-0.160036715, -0.179252482, 0.140141439], [-0.165796395, -0.192331918, 0.242594912]),
            (Sampler::Lcm, [-0.167925696, -0.154409162, -0.113173436], [-0.176691744, -0.158023697, -0.101083137]),
            (Sampler::ErSde, [-0.118356065, -0.208653038, 0.20902317], [-0.108236205, -0.232896245, 0.332545767]),
            (Sampler::Res2m, [-0.027156061, -0.538980444, 1.222053275], [0.017235002, -0.675191786, 1.422368495]),
            (Sampler::Res2s, [-0.133406233, -0.487543365, 1.311178567], [-0.129015683, -0.608794227, 1.502270769]),
        ];
        for (sampler, whole, above) in theirs {
            for (levels, want) in [(&LEVELS[..], whole), (&LEVELS[..5], above)] {
                let got = toy(sampler, levels);
                let far = got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
                assert!(far < 1e-6, "{sampler:?} over {} levels: {got:?}, not {want:?}", levels.len());
            }
        }
    }

    #[test]
    fn a_schedule_that_ends_a_hair_over_nothing_ends_as_one_that_ends_there() {
        for (name, sampler) in Sampler::ALL {
            let (to_none, to_hair) = (sampler.moves(&[0.9, 0.6, 0.2, 0.0]), sampler.moves(&[0.9, 0.6, 0.2, 0.00055]));
            assert_eq!(to_none.len(), to_hair.len(), "{name}");
            let (a, b) = (to_none[to_none.len() - 1], to_hair[to_hair.len() - 1]);
            // (The third order's own weights are 1.2 and -0.2; what must not be is large ones that cancel.)
            let most = if sampler == Sampler::ErSde { 0.25 } else { 0.02 };
            assert!(a.pictures.iter().zip(b.pictures).all(|(a, b)| (a - b).abs() < most), "{name}: {a:?}, {b:?}");
        }
    }

    #[test]
    fn eulers_walk_is_the_straight_line_and_every_sampler_ends_on_the_picture() {
        // A model that has the picture right from the start: Euler's steps go straight to it, and so does every other.
        let (picture, noise) = (vec![0.25f32, -0.5], vec![1.5f32, 0.75]);
        for (name, sampler) in Sampler::ALL {
            assert_eq!((Sampler::named(name).unwrap(), sampler.name()), (sampler, name));
            let moves = sampler.moves(&LEVELS);
            let velocity = |call: usize, x: &[f32]| Ok(x.iter().zip(&picture).map(|(x, p)| (x - p) / moves[call].sigma as f32).collect());
            let end = walk(&moves, noise.clone(), velocity, |call| fresh(3, call, 2)).unwrap();
            assert!(end.iter().zip(&picture).all(|(a, b)| (a - b).abs() < 1e-6), "{name}: {end:?}");
            assert_eq!(moves.iter().any(|m| m.noise != 0.0), sampler.draws(), "{name}");
            assert_eq!(moves.len(), if sampler == Sampler::Res2s { 9 } else { 5 }, "{name}");
            assert_eq!(moves.iter().filter(|m| m.ends).count(), 5, "{name}");
            assert!(moves.len() <= sampler.calls(5) as usize && sampler.moves(&LEVELS[..5]).len() == sampler.calls(4) as usize);
        }
        assert!(Sampler::named("euler_ancestral").is_ok() && Sampler::named("res_multistep").unwrap() == Sampler::Res2m);
        assert!(Sampler::named("dpm").is_err());
    }

    #[test]
    fn the_second_order_ones_are_nearer_the_exact_path() {
        // A curved path with a known end: many Euler steps. Of the same few levels, the second order's end is nearer.
        let model = |s: f64, x: f32| ((1.3 * x as f64 + s).sin() + 0.4 * x as f64 * s) as f32;
        let run = |sampler: Sampler, steps: usize| {
            let levels: Vec<f64> = (0..=steps).map(|i| 0.95 - 0.9 * i as f64 / steps as f64).collect();
            let moves = sampler.moves(&levels);
            walk(&moves, vec![0.8], |call, x| Ok(vec![model(moves[call].sigma, x[0])]), |_| unreachable!()).unwrap()[0]
        };
        let exact = run(Sampler::Euler, 20_000);
        let far = |sampler| (run(sampler, 12) - exact).abs();
        assert!(far(Sampler::Res2m) < far(Sampler::Euler) && far(Sampler::Res2s) < far(Sampler::Euler) / 4.0);
    }

    #[test]
    fn fresh_noises_differ_by_call_and_from_the_start() {
        let all = [crate::klein::noise(5, 4), fresh(5, 0, 4), fresh(5, 1, 4), fresh(6, 0, 4)];
        for i in 0..4 {
            assert!((0..i).all(|j| all[i] != all[j]));
        }
        assert_eq!(fresh(5, 1, 4), all[2]);
    }
}
