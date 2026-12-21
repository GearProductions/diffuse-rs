//! A sound as LTX-2.5's transformer reads it: resampled to 16 kHz, its log-mel spectrogram, and the makers' audio
//! encoder (`AudioEncoder`) to latent tokens, 25 a second. Written from the makers' code (`ltx-core`'s
//! `AudioProcessor`, `AudioEncoder`, `encode_audio`; torchaudio's `resample` and `MelSpectrogram`, which it calls).
//!
//! The resampling and the spectrogram are computed on the CPU, the encoder on the card in bf16, as the makers run it.

use crate::flux2::{from_bf16, to_bf16};
use crate::klein::Held;
use crate::ltx_audio::AudioEncoder;
use crate::ltx_pipeline::Stereo;
use anyhow::{Result, ensure};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::f64::consts::PI;

/// The rate the encoder listens at, its spectrogram's window, hop and bins.
const RATE: u32 = 16000;
const WINDOW: usize = 1024;
const HOP: usize = 160;
const MELS: usize = 64;
/// The frequencies of a window.
const FREQS: usize = WINDOW / 2 + 1;

/// A sound at another rate (torchaudio's `resample`: a windowed sinc, `sinc_interp_hann`, 6 zeros wide, rolloff 0.99).
pub fn resampled(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let gcd = |mut a: u32, mut b: u32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let by = gcd(from, to);
    let (from, to) = ((from / by) as usize, (to / by) as usize);
    let base = from.min(to) as f64 * 0.99;
    let width = (6.0 * from as f64 / base).ceil() as isize;
    let taps = 2 * width as usize + from;
    // A filter for each of the results that `from` samples make.
    let filters: Vec<Vec<f32>> = (0..to)
        .map(|phase| {
            let tap = |i: usize| {
                let t = (-(phase as f64) / to as f64 + (i as isize - width) as f64 / from as f64) * base;
                let t = t.clamp(-6.0, 6.0);
                let window = (t * PI / 12.0).cos().powi(2);
                let sinc = if t == 0.0 { 1.0 } else { (t * PI).sin() / (t * PI) };
                (sinc * window * base / from as f64) as f32
            };
            (0..taps).map(tap).collect()
        })
        .collect();
    let len = (to * samples.len()).div_ceil(from);
    (0..len)
        .map(|n| {
            let first = (n / to * from) as isize - width;
            let sample = |i: usize| usize::try_from(first + i as isize).ok().and_then(|at| samples.get(at)).copied().unwrap_or(0.0);
            filters[n % to].iter().enumerate().map(|(i, f)| f * sample(i)).sum()
        })
        .collect()
}

/// The mel filters (`melscale_fbanks`, Slaney's scale and norm, 0 to 8 kHz): 64 of 513 frequencies.
fn filters() -> Vec<Vec<f64>> {
    let step = 200.0 / 3.0;
    let log_step = 6.4f64.ln() / 27.0;
    let hertz = |mel: f64| if mel >= 15.0 { 1000.0 * ((mel - 15.0) * log_step).exp() } else { mel * step };
    let top = 15.0 + (RATE as f64 / 2.0 / 1000.0).ln() / log_step;
    let points: Vec<f64> = (0..MELS + 2).map(|i| hertz(top * i as f64 / (MELS + 1) as f64)).collect();
    let bin = |f: usize| f as f64 * RATE as f64 / 2.0 / (FREQS - 1) as f64;
    let filter = |m: usize| {
        let (low, mid, high) = (points[m], points[m + 1], points[m + 2]);
        let height = |f: f64| ((f - low) / (mid - low)).min((high - f) / (high - mid)).max(0.0) * 2.0 / (high - low);
        (0..FREQS).map(|f| height(bin(f))).collect()
    };
    (0..MELS).map(filter).collect()
}

/// The log-mel spectrogram of a 16 kHz sound (`MelSpectrogram`: a periodic Hann window of 1024 centred on each hop of
/// 160, the ends mirrored; magnitudes; `ln(max(mel, 1e-5))`): a row's 64 bins of the left, then of the right.
pub fn log_mel(sound: &Stereo, threads: usize) -> Result<Vec<f32>> {
    let len = sound[0].len();
    ensure!(sound[1].len() == len && len > WINDOW / 2, "a sound of {len} samples is too short to listen to");
    let window: Vec<f64> = (0..WINDOW).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / WINDOW as f64).cos()).collect();
    let turns: Vec<(f64, f64)> = (0..WINDOW).map(|i| (2.0 * PI * i as f64 / WINDOW as f64).sin_cos()).collect();
    let filters = filters();
    let spectrum = |side: &[f32], row: usize| -> Vec<f32> {
        // (Mirrored about the first and the last sample.)
        let sample = |i: isize| {
            let i = i.unsigned_abs();
            side[if i < len { i } else { 2 * (len - 1) - i }] as f64
        };
        let first = (row * HOP) as isize - (WINDOW / 2) as isize;
        let mut re: Vec<f64> = (0..WINDOW).map(|i| window[i] * sample(first + i as isize)).collect();
        let mut im = vec![0f64; WINDOW];
        transform(&mut re, &mut im, &turns);
        let magnitude: Vec<f64> = (0..FREQS).map(|f| re[f].hypot(im[f])).collect();
        filters.iter().map(|filter| filter.iter().zip(&magnitude).map(|(a, b)| a * b).sum::<f64>().max(1e-5).ln() as f32).collect()
    };
    let rows = len / HOP + 1;
    let mut out = vec![0f32; rows * 2 * MELS];
    let chunk = rows.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (c, part) in out.chunks_mut(chunk * 2 * MELS).enumerate() {
            let spectrum = &spectrum;
            scope.spawn(move || {
                for (r, line) in part.chunks_mut(2 * MELS).enumerate() {
                    line[..MELS].copy_from_slice(&spectrum(&sound[0], c * chunk + r));
                    line[MELS..].copy_from_slice(&spectrum(&sound[1], c * chunk + r));
                }
            });
        }
    });
    Ok(out)
}

/// The Fourier transform of as many numbers as `turns` (a power of two), in place.
fn transform(re: &mut [f64], im: &mut [f64], turns: &[(f64, f64)]) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut size = 2;
    while size <= n {
        for start in (0..n).step_by(size) {
            for k in 0..size / 2 {
                let (sin, cos) = turns[k * (n / size)];
                let (a, b) = (start + k, start + k + size / 2);
                let (r, i) = (re[b] * cos + im[b] * sin, im[b] * cos - re[b] * sin);
                (re[b], im[b]) = (re[a] - r, im[a] - i);
                (re[a], im[a]) = (re[a] + r, im[a] + i);
            }
        }
        size *= 2;
    }
}

/// A sound (at `rate`) as latent tokens (128 bf16 each: 8 channels of 16 bins), 25 a second: as many as the sound
/// makes.
pub fn encode(gpu: &Gpu, file: &WeightFile, sound: &Stereo, rate: u32, threads: usize) -> Result<Vec<u8>> {
    let sound = [0, 1].map(|s| resampled(&sound[s], rate, RATE));
    encode_mel(gpu, file, &log_mel(&sound, threads)?)
}

/// The same from the spectrogram (`log_mel`'s).
pub fn encode_mel(gpu: &Gpu, file: &WeightFile, mel: &[f32]) -> Result<Vec<u8>> {
    let model = AudioEncoder { rows: (mel.len() / (2 * MELS)) as u32 };
    let built = model.encoder();
    let held = Held::new(gpu, built.plan)?;
    crate::ltx_audio::weights(gpu, &held, &built.recipes, file)?;
    let bf16 = |v: &[f32]| v.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect::<Vec<u8>>();
    gpu.fill(&held, "mel", &bf16(mel))?;
    let as_is = (0..4 * MELS).flat_map(|i| if i < 2 * MELS { 1f32 } else { 0.0 }.to_le_bytes()).collect::<Vec<u8>>();
    gpu.fill(&held, "as_is", &as_is)?;
    gpu.run_plan(&held, 0..held.plan.calls.len(), 1)?;
    let bytes = gpu.read(&held, "encoded")?;
    let ((at, wide), video) = (model.result_at(), model.result());
    let [std, mean] = ["std-of-means", "mean-of-means"].map(|n| file.bytes(&format!("audio_vae.per_channel_statistics.{n}")));
    let (std, mean) = (std?, mean?);
    let number = |bytes: &[u8], i: usize| from_bf16(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
    let (bins, image) = (video.image.width, video.image);
    let mut out = Vec::with_capacity((video.frames * 8 * bins) as usize * 2);
    for f in 0..video.frames {
        for c in 0..8 {
            for m in 0..bins {
                // (Slot 0 is before the first frame.)
                let pixel = ((f + 1) * image.pixels() + image.at(0, m)) * wide + c;
                let i = (c * bins + m) as usize;
                // (Each step rounded, as theirs in bf16.)
                let v = from_bf16(to_bf16(number(&bytes[at as usize..], pixel as usize) - number(mean, i)));
                out.extend(to_bf16(v / number(std, i)).to_le_bytes());
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_is_loudest_in_its_bin_and_a_rate_change_keeps_it() {
        let tone = |rate: u32| -> Vec<f32> { (0..rate).map(|i| (2.0 * PI * 1000.0 * i as f64 / rate as f64).sin() as f32 * 0.5).collect() };
        let (low, high) = (tone(16000), resampled(&tone(48000), 48000, 16000));
        assert_eq!((low.len(), high.len(), resampled(&tone(44100), 44100, 16000).len()), (16000, 16000, 16000));
        // (Away from the ends, where the sound begins and stops.)
        assert!((100..15900).all(|i| (low[i] - high[i]).abs() < 1e-3));
        let mel = log_mel(&[low.clone(), vec![0.0; 16000]], 3).unwrap();
        assert_eq!(mel.len(), 101 * 128);
        let row = &mel[50 * 128..51 * 128];
        let loudest = (0..64).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap();
        // 1 kHz is mel 15 of 45.24 over 65 steps: the filter centred there.
        assert_eq!(loudest, 21);
        assert!(row[64..].iter().all(|v| (*v - 1e-5f32.ln()).abs() < 1e-4));
    }

    #[test]
    fn the_transform_is_the_sum_it_stands_for() {
        let n = 16;
        let turns: Vec<(f64, f64)> = (0..n).map(|i| (2.0 * PI * i as f64 / n as f64).sin_cos()).collect();
        let x: Vec<f64> = (0..n).map(|i| ((i * i) % 7) as f64 - 2.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; n]);
        transform(&mut re, &mut im, &turns);
        for f in 0..n {
            let (a, b) = (0..n).fold((0.0, 0.0), |(a, b), t| {
                let turn = 2.0 * PI * (f * t) as f64 / n as f64;
                (a + x[t] * turn.cos(), b - x[t] * turn.sin())
            });
            assert!((a - re[f]).abs() < 1e-9 && (b - im[f]).abs() < 1e-9);
        }
    }
}
