//! A song from a caption and lyrics with ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash), the makers' command
//! line's way (`acemusic generate`: no score, windows of a fixed size): their language model writes a plan (tempo,
//! a fuller caption, length, key, metre) then the music tokens; their DiT turns the tokens into latents a window
//! of 768 frames at a time, each window after the first redoing the last 256 frames of the one before (240 of them
//! held, 16 blended); their decoder makes 48 kHz stereo of the latents.
//!
//! One stage after another on the card, each unloaded before the next loads: the language model's 4 GB, then the
//! DiT's, then the decoder's.
//!
//! "ACE Music" (https://acemusic.ai): the weights are under the ACE Music v1 Flash Community License Agreement.

use crate::ace_decoder::SongDecoder;
use crate::ace_dit::{self, AceDit, AceText, Condition, Encoder, Tower};
use crate::ace_lm::{self, AceLm, Head, Rng, Sampling, ids};
use anyhow::{Context, Result, bail, ensure};
use diffuse_text::Tokenizer;
use diffuse_vk::{Gpu, Loaded};
use diffuse_weights::WeightFile;
use std::path::Path;
use std::time::Instant;

/// What a song is asked to be.
#[derive(Clone, Debug, Default)]
pub struct Request {
    pub caption: String,
    pub lyrics: String,
    /// Its length; the plan chooses one (30 s to 10 minutes) when none is given.
    pub seconds: Option<f32>,
    pub bpm: Option<u32>,
    /// "C major".
    pub key: Option<String>,
    /// The beats of a bar, "4".
    pub time_signature: Option<String>,
    /// The lyrics' language as a code, "en".
    pub language: Option<String>,
    pub seed: u64,
    /// The language model's layers' weights: 16 bits (bf16, as published) or 4 (packed as its makers' runtime
    /// packs them by default: about twice as fast, further from the published model); 0 for `LM_BITS`.
    pub lm_bits: u32,
}

/// The language model's weights' bits when a request names none: its makers' default.
pub const LM_BITS: u32 = 4;

/// A song made.
pub struct Song {
    /// 48 kHz, stereo, interleaved, as the decoder made it (before `master`).
    pub samples: Vec<f32>,
    /// The DiT's windows, each with its latents (frames x 128).
    pub windows: Vec<Window>,
    /// The plan as the language model wrote it (`<think>` to `</think>`).
    pub plan: String,
    /// The music tokens' codes, 25 a second.
    pub codes: Vec<u32>,
    pub condition: Condition,
}

/// The longest song, in seconds, and the shortest a plan chooses by itself.
const MAX_SECONDS: f32 = 600.0;
const MIN_SECONDS: f32 = 30.0;
/// The plan's fields, in the order the model writes them.
const FIELDS: [&str; 6] = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"];
/// A run of one music token this long stops the stage (with the penalty on), which starts again from before it.
const REPEAT_LIMIT: usize = 16;
const REPEAT_RECOVERIES: u32 = 3;
/// The DiT's windows: each after the first starts 256 frames before the last one's end.
const WINDOW: u32 = 768;
const OVERLAP: u32 = 256;
const REDO: u32 = 16;
/// The sampler's intervals (two passes each).
const STEPS: u32 = 16;

/// Makes a song. `say` is told what is being done.
pub fn make(gpu: &Gpu, folder: &Path, request: &Request, threads: usize, say: &mut dyn FnMut(String)) -> Result<Song> {
    ensure!(!request.caption.trim().is_empty(), "a song needs a caption");
    if let Some(s) = request.seconds {
        ensure!(s > 6.0 && s <= MAX_SECONDS, "a song of {s} s: more than 6 s and at most {MAX_SECONDS}");
    }
    let begun = Instant::now();
    let bits = if request.lm_bits == 0 { LM_BITS } else { request.lm_bits };
    ensure!(bits == 16 || bits == 4, "the language model's weights are of 16 or 4 bits, not {bits}");
    let mut lm = Lm::open(gpu, &folder.join("lm"), threads, bits)?;
    let (mut plan, meta) = lm.plan(request, say)?;
    // A length the plan's own was kept from is written in its place, as the makers' stage writes it.
    if let Some(written) = fields(&plan).iter().find(|f| f.1 == "duration")
        && written.2.parse::<f32>().ok() != Some(meta.duration)
    {
        let end = plan[written.0..].find('\n').map_or(plan.len(), |n| written.0 + n);
        plan = format!("{}duration: {}{}", &plan[..written.0], number_text(meta.duration as f64), &plan[end..]);
    }
    say(format!(
        "the plan ({:.1} s; {} tokens drawn in {:.1} s, the stages made ready in {:.2} s):\n{plan}",
        begun.elapsed().as_secs_f64(),
        lm.drawn,
        lm.drawing,
        lm.ready
    ));
    let seconds = meta.duration;
    let chat = ace_lm::chat(&ace_lm::user_prompt(&request.caption, &request.lyrics), false);
    let prefix = lm.tokenizer.encode(&format!("{chat}{plan}\n\n"));
    let limit = (request.seconds.unwrap_or(MAX_SECONDS) * 25.0).floor() as u32;
    let started = Instant::now();
    let codes = lm.music(&prefix, limit, request.seed, say)?;
    let took = started.elapsed().as_secs_f64();
    say(format!(
        "{} music tokens ({:.1} s of music) in {took:.1} s ({:.0} a second); the language model's stages made ready in {:.2} s in all",
        codes.len(),
        codes.len() as f64 / 25.0,
        codes.len() as f64 / took,
        lm.ready
    ));
    lm.close();
    ensure!(codes.len() >= 128, "the language model ended the song after {} tokens: too short to render", codes.len());

    let condition = Condition {
        caption: meta.caption.unwrap_or_else(|| request.caption.trim().to_string()),
        lyrics: request.lyrics.clone(),
        seconds,
        bpm: meta.bpm,
        time_signature: meta.time_signature,
        key: meta.key,
        language: meta.language,
    };
    if condition.language.is_none() && !condition.lyrics.trim().is_empty() {
        say(format!(
            "the plan names no language: the lyrics' is taken as {} from their script (--language sets it)",
            ace_dit::script_language(&condition.lyrics)
        ));
    }
    let started = Instant::now();
    let windows = render(gpu, &folder.join("dit"), &condition, &codes, request.seed, threads, say)?;
    say(format!("the DiT's {} windows in {:.1} s", windows.len(), started.elapsed().as_secs_f64()));
    let started = Instant::now();
    let decoder_file = WeightFile::open(folder.join("decoder").join("weights.safetensors")).context("the audio decoder's weights")?;
    let decoder = SongDecoder::load(gpu, &decoder_file, threads)?;
    say(format!("the decoder ready in {:.2} s", started.elapsed().as_secs_f64()));
    let mut timeline = Timeline::default();
    for w in &windows {
        timeline.accept(w, decoder.decode(&w.latents)?.samples);
    }
    drop(decoder);
    let samples = timeline.finish();
    say(format!("decoded in {:.1} s; the song in {:.1} s", started.elapsed().as_secs_f64(), begun.elapsed().as_secs_f64()));
    Ok(Song { samples, windows, plan, codes, condition })
}

/// A window of the DiT: its frames of the song, and its latents.
pub struct Window {
    pub start: u32,
    pub end: u32,
    /// The song's last window.
    pub last: bool,
    pub latents: Vec<f32>,
}

/// The song's samples as the makers' `Timeline` publishes them: a window's samples over the frames it shares
/// with the window before crossfaded linearly from that window's; the last `OVERLAP` frames of a window kept back
/// until the next comes.
#[derive(Default)]
struct Timeline {
    published: Vec<f32>,
    pending: Vec<f32>,
}

impl Timeline {
    const SAMPLES: usize = 1920;

    fn accept(&mut self, window: &Window, mut samples: Vec<f32>) {
        let offset = (self.published.len() / 2).checked_sub(window.start as usize * Self::SAMPLES).expect("windows in order") * 2;
        let mut continuation = samples.split_off(offset);
        let fade = self.pending.len().min(continuation.len()) / 2;
        for i in 0..fade {
            // numpy's linspace(0, 1, fade) in float32.
            let w = if fade > 1 { (i as f64 / (fade - 1) as f64) as f32 } else { 0.0 };
            for c in 0..2 {
                let k = i * 2 + c;
                continuation[k] = (1.0 - w) * self.pending[k] + w * continuation[k];
            }
        }
        let stable = if window.last { window.end } else { window.end.saturating_sub(OVERLAP) } as usize * Self::SAMPLES;
        let count = (continuation.len() / 2).min(stable.saturating_sub(self.published.len() / 2));
        self.pending = continuation.split_off(count * 2);
        self.published.extend_from_slice(&continuation);
    }

    fn finish(mut self) -> Vec<f32> {
        self.published.append(&mut self.pending);
        self.published
    }
}

/// The makers' listening master (`audio_output.write_wav`): one gain bringing the song to -16 LUFS (BS.1770,
/// gated), a soft knee from -2 dBFS, 4 times oversampled, then 24-bit samples. The WAV file's bytes and the gain.
pub fn master(samples: &[f32], threads: usize) -> (Vec<u8>, f32) {
    let gain = track_gain(samples) as f32;
    let frames = samples.len() / 2;
    let blocks: Vec<usize> = (0..frames).step_by(MASTER_BLOCK).collect();
    let mut pcm = vec![0u8; frames * 6];
    let per = blocks.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (group, out) in blocks.chunks(per).zip(pcm.chunks_mut(per * MASTER_BLOCK * 6)) {
            s.spawn(move || {
                let first = group[0];
                for &start in group {
                    let end = (start + MASTER_BLOCK).min(frames);
                    let left = start.saturating_sub(CLIP_CONTEXT);
                    let right = (end + CLIP_CONTEXT).min(frames);
                    let input: Vec<[f32; 2]> = (left..right).map(|i| [samples[i * 2] * gain, samples[i * 2 + 1] * gain]).collect();
                    let clipped = soft_clip(&input);
                    for (j, frame) in clipped[start - left..end - left].iter().enumerate() {
                        for (c, v) in frame.iter().enumerate() {
                            let int = (v * 8_388_608.0).round_ties_even().clamp(-8_388_608.0, 8_388_607.0) as i32;
                            let at = ((start - first + j) * 2 + c) * 3;
                            out[at..at + 3].copy_from_slice(&int.to_le_bytes()[..3]);
                        }
                    }
                }
            });
        }
    });
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    // PCM, two channels, 48000 a second, 6 bytes a frame, 24 bits.
    for v in [
        16u32.to_le_bytes().as_slice(),
        &1u16.to_le_bytes(),
        &2u16.to_le_bytes(),
        &48_000u32.to_le_bytes(),
        &288_000u32.to_le_bytes(),
        &6u16.to_le_bytes(),
        &24u16.to_le_bytes(),
    ] {
        out.extend_from_slice(v);
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(&pcm);
    (out, gain)
}

/// The master's blocks of samples, and how many samples on each side its two resamplers read.
const MASTER_BLOCK: usize = 48_000 * 4;
const CLIP_CONTEXT: usize = 70;

/// The 4x Hann-windowed sinc of the makers' master (width 32, rolloff 0.95), 271 taps.
fn clip_fir() -> Vec<f32> {
    (-135..=135)
        .map(|k| {
            let phase = k as f64 * (0.95 / 4.0);
            let sinc = if k == 0 { 1.0 } else { (std::f64::consts::PI * phase).sin() / (std::f64::consts::PI * phase) };
            (sinc * (phase.clamp(-32.0, 32.0) * std::f64::consts::PI / 64.0).cos().powi(2) * (0.95 / 4.0)) as f32
        })
        .collect()
}

/// The makers' `soft_clip`: up 4 times (scipy's `resample_poly` with that filter), a knee from -2 dBFS that no
/// sample passes -0.01 dBFS, down again, clamped to -1..1.
fn soft_clip(input: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let fir = clip_fir();
    let half = 135usize;
    let n = input.len();
    let (threshold, knee) = (10f64.powf(-0.01 / 20.0), 10f64.powf(-2.0 / 20.0));
    let room = (threshold - knee) as f32;
    let (threshold, knee) = (threshold as f32, knee as f32);
    // Up: u[m] = 4 sum_k x[k] h[m + half - 4k].
    let up: Vec<f32> = fir.iter().map(|v| v * 4.0).collect();
    let mut wide = vec![[0f32; 2]; n * 4];
    for (m, out) in wide.iter_mut().enumerate() {
        let top = (m + half) / 4;
        let low = (m + half).saturating_sub(fir.len() - 1).div_ceil(4);
        let mut acc = [0f32; 2];
        for k in low..=top.min(n - 1) {
            let h = up[m + half - 4 * k];
            acc[0] += input[k][0] * h;
            acc[1] += input[k][1] * h;
        }
        for c in 0..2 {
            let v = acc[c];
            let mag = v.abs();
            out[c] = if mag > knee { v.signum() * (threshold - room * (-(mag - knee) / room).exp()) } else { v };
        }
    }
    // Down: y[m] = sum_j u[j] h[4m + half - j].
    (0..n)
        .map(|m| {
            let centre = 4 * m + half;
            let mut acc = [0f32; 2];
            for j in centre.saturating_sub(fir.len() - 1)..=centre.min(wide.len() - 1) {
                let h = fir[centre - j];
                acc[0] += wide[j][0] * h;
                acc[1] += wide[j][1] * h;
            }
            acc.map(|v| v.clamp(-1.0, 1.0))
        })
        .collect()
}

/// The gain bringing the song to -16 LUFS (`track_gain`): K-weighted power over 400 ms blocks a 100 ms hop apart,
/// gated at -70 LUFS and 10 dB under the mean of the rest.
fn track_gain(samples: &[f32]) -> f64 {
    const HOP: usize = 4800;
    let frames = samples.len() / 2;
    if frames == 0 {
        return 1.0;
    }
    let sos = [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ];
    // Transposed direct form II, each channel its own state, kept over the blocks as scipy's `zi` keeps it.
    let mut state = [[[0f64; 2]; 2]; 2];
    let mut energies = Vec::new();
    for start in (0..frames).step_by(MASTER_BLOCK) {
        let end = (start + MASTER_BLOCK).min(frames);
        let mut power: Vec<f64> = (start..end)
            .map(|i| {
                (0..2)
                    .map(|c| {
                        let mut x = samples[i * 2 + c] as f64;
                        for (section, z) in sos.iter().zip(state.iter_mut()) {
                            let y = section[0] * x + z[c][0];
                            z[c][0] = section[1] * x - section[4] * y + z[c][1];
                            z[c][1] = section[2] * x - section[5] * y;
                            x = y;
                        }
                        x * x
                    })
                    .sum()
            })
            .collect();
        if frames < 4 * HOP {
            power.resize(4 * HOP, 0.0);
        }
        energies.extend(power.as_chunks::<HOP>().0.iter().map(|h| h.iter().sum::<f64>() / HOP as f64));
    }
    let blocks: Vec<f64> = energies.windows(4).map(|w| w.iter().map(|e| e * 0.25).sum()).collect();
    let audible: Vec<f64> = blocks.into_iter().filter(|b| *b > 10f64.powf((-70.0 + 0.691) / 10.0)).collect();
    if audible.is_empty() {
        return 1.0;
    }
    let mean = audible.iter().sum::<f64>() / audible.len() as f64;
    let gated: Vec<f64> = audible.into_iter().filter(|b| *b >= mean * 0.1).collect();
    let loudness = -0.691 + 10.0 * (gated.iter().sum::<f64>() / gated.len() as f64).log10();
    10f64.powf((-16.0 - loudness) / 20.0)
}

/// The plan's fields as the DiT is told them.
#[derive(Clone, Debug, Default)]
struct Meta {
    caption: Option<String>,
    bpm: Option<String>,
    key: Option<String>,
    time_signature: Option<String>,
    duration: f32,
    language: Option<String>,
}

/// The language model on the card, one stage after another.
struct Lm<'a> {
    gpu: &'a Gpu,
    file: WeightFile,
    loop_file: WeightFile,
    tokenizer: Tokenizer,
    loaded: Option<Loaded>,
    threads: usize,
    /// Seconds spent loading and laying out its stages.
    ready: f64,
    /// Tokens drawn so far, and the seconds their prompts and draws took.
    drawn: usize,
    drawing: f64,
    bits: u32,
}

/// Why a stage stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    Token(u32),
    Length,
    /// The same token `REPEAT_LIMIT` times; the run is not in what was written.
    Repeat,
}

impl<'a> Lm<'a> {
    fn open(gpu: &'a Gpu, folder: &Path, threads: usize, bits: u32) -> Result<Lm<'a>> {
        Ok(Lm {
            gpu,
            file: WeightFile::open(folder.join("model.safetensors")).context("the language model's weights")?,
            loop_file: WeightFile::open(folder.join("loop").join("weights.safetensors")).context("the loop's weights")?,
            tokenizer: Tokenizer::from_tokenizer_json(&folder.join("tokenizer.json"))?,
            loaded: None,
            threads,
            ready: 0.0,
            drawn: 0,
            drawing: 0.0,
            bits,
        })
    }

    fn close(mut self) {
        if let Some(l) = self.loaded.take() {
            self.gpu.unload(l);
        }
    }

    /// One stage: `prompt`, then tokens drawn after `written` (the stage's tokens so far, already in the prompt)
    /// until a stop token or `limit` of them in all. The tokens written, `written` first.
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        prompt: &[u32],
        written: &[u32],
        limit: usize,
        head: Head,
        sampling: Sampling,
        seed: u64,
        stops: &[u32],
        repeats: bool,
    ) -> Result<(Vec<u32>, Stop)> {
        let remaining = limit.saturating_sub(written.len()).min((ace_lm::CONTEXT as usize).saturating_sub(prompt.len()));
        if remaining == 0 {
            return Ok((written.to_vec(), Stop::Length));
        }
        let lm = AceLm { prompt: prompt.len() as u32, limit: remaining as u32, head, bits: self.bits };
        let begun = Instant::now();
        let loaded = match self.loaded.take() {
            Some(old) => lm.replan(self.gpu, old)?,
            None => lm.load(self.gpu, &self.file, &self.loop_file, self.threads)?,
        };
        self.ready += begun.elapsed().as_secs_f64();
        let loaded = self.loaded.insert(loaded);
        let drawing = Instant::now();
        let result = Self::draw(self.gpu, loaded, &lm, prompt, written, remaining, head, sampling, seed, stops, repeats);
        self.drawing += drawing.elapsed().as_secs_f64();
        if let Ok((out, _)) = &result {
            self.drawn += out.len() - written.len();
        }
        result
    }

    /// A stage's prompt run and its tokens drawn.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        gpu: &Gpu,
        loaded: &Loaded,
        lm: &AceLm,
        prompt: &[u32],
        written: &[u32],
        remaining: usize,
        head: Head,
        sampling: Sampling,
        seed: u64,
        stops: &[u32],
        repeats: bool,
    ) -> Result<(Vec<u32>, Stop)> {
        let mut out = written.to_vec();
        let (_, prompt_calls) = lm.plan();
        let calls = loaded.plan.calls.len();
        lm.start(gpu, loaded, prompt)?;
        gpu.run_plan(loaded, 0..prompt_calls, 1)?;
        let mut rng = Rng::new(seed);
        let allowed = |id: u32| match head {
            Head::Text => id < ids::MUSIC,
            Head::Music => id >= ids::MUSIC || stops.contains(&id),
        };
        let floats = |bytes: &[u8]| -> Vec<f32> { bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect() };
        let mut logits = floats(&gpu.read(loaded, "logits")?);
        // A token's step recorded once: the token in and the scores out in the same submission.
        let mut next = gpu.repeat_plan(loaded, prompt_calls..calls, "step", "logits")?;
        let mut run = 0usize;
        for i in 0..remaining {
            let id = ace_lm::pick(&logits, head.first(), allowed, &out, sampling, &mut rng);
            run = if out.last() == Some(&id) { run + 1 } else { 1 };
            out.push(id);
            if stops.contains(&id) {
                return Ok((out, Stop::Token(id)));
            }
            if repeats && run >= REPEAT_LIMIT {
                out.truncate(out.len() - run);
                return Ok((out, Stop::Repeat));
            }
            if i + 1 == remaining {
                break;
            }
            let step: Vec<u8> = [id, (prompt.len() + i) as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
            logits = floats(next.run(&step)?);
        }
        Ok((out, Stop::Length))
    }

    /// The plan stage as the makers' stages run it: the given tempo written first, the plan drawn until
    /// `</think>`, a given field the plan writes otherwise written as given and the plan drawn again from there,
    /// a plan that does not read drawn anew (5 times at most).
    fn plan(&mut self, r: &Request, say: &mut dyn FnMut(String)) -> Result<(String, Meta)> {
        let chat = ace_lm::chat(&ace_lm::user_prompt(&r.caption, &r.lyrics), false);
        let prefix = self.tokenizer.encode(&chat);
        let mut given: Vec<(&str, String)> = Vec::new();
        if let Some(b) = r.bpm {
            given.push(("bpm", b.to_string()));
        }
        if let Some(k) = &r.key {
            given.push(("keyscale", k.trim().to_string()));
        }
        if let Some(t) = &r.time_signature {
            given.push(("timesignature", t.trim().to_string()));
        }
        if let Some(l) = &r.language {
            given.push(("language", yaml_text(l.trim())));
        }
        if let Some(s) = r.seconds {
            given.push(("duration", number_text(s.min(MAX_SECONDS) as f64)));
        }
        let stops = [ids::THINK_END, ids::END_OF_TEXT, ids::IM_END];
        let mut attempt = 0u64;
        let mut corrections = 0;
        let mut written: Vec<u32> = Vec::new();
        loop {
            if let Some(bpm) = r.bpm
                && written.is_empty()
            {
                written = self.tokenizer.encode(&format!("<think>\nbpm: {bpm}\n"));
            }
            let prompt: Vec<u32> = prefix.iter().chain(&written).copied().collect();
            let seed = r.seed + attempt * 1_000_003;
            let (out, _) = self.stage(&prompt, &written, 1024, Head::Text, Sampling::PLAN, seed, &stops, false)?;
            let text = self.tokenizer.decode(&out);
            let failed = |why: String| -> Result<()> {
                if attempt + 1 >= 5 {
                    bail!("the language model wrote no plan that reads after 5 tries: {why}");
                }
                Ok(())
            };
            let Some(end) = text.find("</think>") else {
                failed("the plan was not closed".into())?;
                attempt += 1;
                corrections = 0;
                written.clear();
                say(format!("the plan did not close; drawn again ({attempt})"));
                continue;
            };
            let plan = text[..end + "</think>".len()].to_string();
            if let Some(forced) = forced_prefix(&plan, &given) {
                corrections += 1;
                ensure!(corrections <= given.len(), "the language model did not keep the plan's given fields");
                written = self.tokenizer.encode(&forced);
                continue;
            }
            match parse_plan(&plan, r.seconds.is_some()) {
                Ok(meta) => return Ok((plan, meta)),
                Err(e) => {
                    failed(e.to_string())?;
                    attempt += 1;
                    corrections = 0;
                    written.clear();
                    say(format!("the plan did not read ({e}); drawn again ({attempt})"));
                }
            }
        }
    }

    /// The music stage: tokens until the end of the song or `limit` of them; a stuck run cut and the stage started
    /// again from before it (3 times at most). The codes.
    fn music(&mut self, prefix: &[u32], limit: u32, seed: u64, say: &mut dyn FnMut(String)) -> Result<Vec<u32>> {
        let stops = [ids::END_OF_TEXT, ids::IM_END];
        let mut written: Vec<u32> = Vec::new();
        let mut recoveries = 0u32;
        loop {
            let prompt: Vec<u32> = prefix.iter().chain(&written).copied().collect();
            let (out, stop) =
                self.stage(&prompt, &written, limit as usize, Head::Music, Sampling::MUSIC, seed + 1 + recoveries as u64, &stops, true)?;
            written = out;
            if stop != Stop::Repeat {
                break;
            }
            ensure!(
                recoveries < REPEAT_RECOVERIES,
                "the language model wrote one token {REPEAT_LIMIT} times in a row, {} times in this song",
                recoveries + 1
            );
            recoveries += 1;
            say(format!("one token {REPEAT_LIMIT} times in a row after {} tokens: the music goes on from before that run", written.len()));
        }
        Ok(written.iter().filter(|id| **id >= ids::MUSIC).map(|id| id - ids::MUSIC).collect())
    }
}

/// A plan field's given value as YAML reads it back as text (a language code such as "no" quoted).
fn yaml_text(value: &str) -> String {
    let reserved = ["y", "n", "yes", "no", "on", "off", "true", "false", "null", "~", ""];
    if reserved.contains(&value.to_ascii_lowercase().as_str()) || value.parse::<f64>().is_ok() { format!("'{value}'") } else { value.to_string() }
}

/// A number as Python's `format(x, ".15g")` writes it, for the values a song's length takes.
fn number_text(v: f64) -> String {
    if v.fract() == 0.0 { format!("{}", v as i64) } else { format!("{}", (v * 1e12).round() / 1e12) }
}

/// The plan's `key: value` lines (place, key, value as written).
fn fields(text: &str) -> Vec<(usize, &str, &str)> {
    let mut out = Vec::new();
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let body = line.trim_end_matches('\n');
        if let Some((key, value)) = body.split_once(':')
            && !key.is_empty()
            && key.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
        {
            out.push((at, key, value.trim()));
        }
        at += line.len();
    }
    out
}

/// Where the plan departs from the given fields (`given_plan_prefix`): the plan cut at the first given field
/// written otherwise or missing, that field written as given, for the model to go on from.
fn forced_prefix(plan: &str, given: &[(&str, String)]) -> Option<String> {
    let written = fields(plan);
    for key in FIELDS {
        let Some((_, value)) = given.iter().find(|(k, _)| *k == key) else { continue };
        let found = written.iter().find(|f| f.1 == key);
        if let Some(f) = found
            && f.2 == value
        {
            continue;
        }
        let cut = match found {
            Some(f) => f.0,
            None => {
                let order = FIELDS.iter().position(|k| *k == key).unwrap();
                written
                    .iter()
                    .filter(|f| FIELDS.iter().position(|k| *k == f.1).is_some_and(|p| p > order))
                    .map(|f| f.0)
                    .min()
                    .unwrap_or_else(|| plan.find("</think>").unwrap_or(plan.len()))
            }
        };
        return Some(format!("{}{key}: {value}\n", &plan[..cut]));
    }
    None
}

/// The plan's fields as YAML reads them (`parse_cot_metadata`): a value runs on over the lines indented under it
/// (joined by spaces, as YAML folds a plain scalar); quotes are taken off. The length is required: as written
/// when it was given, otherwise kept between 30 s and 10 minutes.
fn parse_plan(plan: &str, given_length: bool) -> Result<Meta> {
    let body = plan.replace("<think>", "").replace("</think>", "");
    let mut values: Vec<(String, String)> = Vec::new();
    for line in body.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with([' ', '\t']) {
            let Some(last) = values.last_mut() else { bail!("the plan starts indented") };
            if !last.1.is_empty() {
                last.1.push(' ');
            }
            last.1.push_str(line.trim());
            continue;
        }
        let (key, value) = line.split_once(':').with_context(|| format!("the plan's line `{line}` is not a field"))?;
        ensure!(!values.iter().any(|(k, _)| k == key.trim()), "the plan writes {} twice", key.trim());
        values.push((key.trim().to_string(), value.trim().to_string()));
    }
    let get = |key: &str| -> Option<String> {
        let v = values.iter().find(|(k, _)| k == key)?.1.clone();
        let v = if v.len() >= 2 && ((v.starts_with('\'') && v.ends_with('\'')) || (v.starts_with('"') && v.ends_with('"'))) {
            v[1..v.len() - 1].replace("''", "'")
        } else {
            v
        };
        (!["", "~", "null", "Null", "NULL", "N/A"].contains(&v.as_str())).then_some(v)
    };
    let duration: f32 = get("duration").context("the plan gives no length")?.parse().context("the plan's length is not a number")?;
    ensure!(duration.is_finite(), "the plan's length is not a number");
    let duration = if given_length { duration } else { duration.clamp(MIN_SECONDS, MAX_SECONDS) };
    let caption =
        get("caption").map(|c| c.trim().to_string()).filter(|c| !c.is_empty() && !["n/a", "none", "null"].contains(&c.to_lowercase().as_str()));
    let language = get("language");
    Ok(Meta { caption, bpm: get("bpm"), key: get("keyscale"), time_signature: get("timesignature"), duration: duration.min(MAX_SECONDS), language })
}

/// The DiT over the song's codes, window after window, to the song's latents (frames x 128).
fn render(
    gpu: &Gpu,
    folder: &Path,
    condition: &Condition,
    codes: &[u32],
    seed: u64,
    threads: usize,
    say: &mut dyn FnMut(String),
) -> Result<Vec<Window>> {
    let file = WeightFile::open(folder.join("weights.safetensors")).context("the DiT's weights")?;
    let t = folder.join("tokenizer");
    let tokenizer = Tokenizer::from_files(&t.join("vocab.json"), &t.join("merges.txt"), &t.join("tokenizer_config.json"))?;
    let (prompt_text, lyric_text) = condition.texts();
    // The two texts' states.
    let begun = Instant::now();
    let mut states = Vec::new();
    for (encoder, text, limit) in [(Encoder::Prompt, &prompt_text, 512), (Encoder::Lyric, &lyric_text, 2048)] {
        let mut ids = tokenizer.encode(text);
        ids.truncate(limit);
        let enc = AceText { encoder, tokens: ids.len() as u32 };
        let loaded = enc.load(gpu, &file, threads)?;
        let rows = ace_dit::text_rows(enc.tokens);
        let run = (|| -> Result<Vec<u8>> {
            gpu.fill(&loaded, "embeddings", &enc.embeddings(&file, &ids)?)?;
            gpu.fill(&loaded, "turns", &Tower::turns(rows).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
            gpu.run_plan(&loaded, 0..loaded.plan.calls.len(), 1)?;
            gpu.read(&loaded, "states")
        })();
        gpu.unload(loaded);
        states.push((ids.len() as u32, run?));
    }
    say(format!("the caption's and the lyrics' encoders in {:.2} s", begun.elapsed().as_secs_f64()));
    let times: Vec<Vec<u8>> = ace_dit::midpoint_passes(STEPS).iter().map(|t| AceDit::time(&file, *t)).collect::<Result<_>>()?;
    let total = codes.len() as u32;
    let noise_all = ace_dit::seeded_noise(WINDOW, seed);
    let mut latent: Vec<f32> = Vec::new();
    let mut windows = Vec::new();
    let mut loaded: Option<(u32, Loaded)> = None;
    let mut prev = 0u32;
    let kept = |s: &diffuse_spirv::plan::Space| s.kind == diffuse_spirv::plan::Kind::Weight || s.name.starts_with("derived:");
    while prev < total {
        let overlap = prev.min(OVERLAP);
        let start = prev - overlap;
        let end = total.min(start + WINDOW);
        let frames = end - start;
        let dit = AceDit { prompt: states[0].0, lyric: states[1].0, frames };
        let begun = Instant::now();
        let window = match loaded.take() {
            Some((f, l)) if f == frames => l,
            Some((_, l)) => gpu.replan(l, dit.plan(), kept)?,
            None => dit.load(gpu, &file, threads)?,
        };
        let window = &loaded.insert((frames, window)).1;
        let ready = begun.elapsed().as_secs_f64();
        let rows = dit.tokens().next_multiple_of(128);
        gpu.fill(window, "prompt", &states[0].1)?;
        gpu.fill(window, "lyric", &states[1].1)?;
        gpu.fill(window, "turns", &Tower::turns(rows).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
        gpu.fill(window, "silence", &dit.silence(&file)?)?;
        gpu.fill(window, "music", &ace_dit::rows_of(&file, "model.embeddings.ace_music_token_embed.weight", &codes[start as usize..end as usize])?)?;
        gpu.fill(window, "tail", &dit.tail(&file, 0)?)?;
        gpu.run_plan(window, 0..AceDit::PREP, 1)?;
        let noise = &noise_all[..frames as usize * 128];
        let reference = &latent[start as usize * 128..prev as usize * 128];
        let redo = overlap.min(REDO);
        let locked = (overlap - redo) as usize;
        let mut result = ace_dit::sample_held(gpu, window, noise, STEPS, &times, &reference[..locked * 128])?;
        // The held rows as they were, the redone ones blended from the old to the new.
        result[..locked * 128].copy_from_slice(&reference[..locked * 128]);
        for r in 0..redo as usize {
            let w = if redo > 1 { r as f32 / (redo - 1) as f32 } else { 1.0 };
            let row = locked + r;
            for c in 0..128 {
                let (old, new) = (reference[row * 128 + c], result[row * 128 + c]);
                result[row * 128 + c] = old + w * (new - old);
            }
        }
        latent.truncate(start as usize * 128);
        latent.extend_from_slice(&result);
        windows.push(Window { start, end, last: end == total, latents: result });
        say(format!("frames {start} to {end} of {total}: {:.2} s ({ready:.2} s to make it ready)", begun.elapsed().as_secs_f64()));
        prev = end;
    }
    if let Some((_, l)) = loaded {
        gpu.unload(l);
    }
    Ok(windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &str = "<think>\nbpm: 120\ncaption: An energetic synth-pop track driven by an iconic 80s-style gated reverb drum\n  machine beat and bright synths.\nduration: 113\nkeyscale: G major\ntimesignature: 4\n</think>";

    #[test]
    fn a_plan_reads_as_yaml_reads_it() {
        let meta = parse_plan(PLAN, false).unwrap();
        assert_eq!(
            meta.caption.as_deref(),
            Some("An energetic synth-pop track driven by an iconic 80s-style gated reverb drum machine beat and bright synths.")
        );
        assert_eq!(
            (meta.bpm.as_deref(), meta.key.as_deref(), meta.time_signature.as_deref(), meta.duration),
            (Some("120"), Some("G major"), Some("4"), 113.0)
        );
        assert_eq!(parse_plan(&PLAN.replace("113", "12"), false).unwrap().duration, 30.0);
        assert!(parse_plan(&PLAN.replace("duration: 113\n", ""), false).is_err());
    }

    #[test]
    fn given_fields_are_written_in() {
        assert_eq!(forced_prefix(PLAN, &[("bpm", "120".into())]), None);
        let forced = forced_prefix(PLAN, &[("duration", "60".into())]).unwrap();
        assert!(forced.ends_with("drum\n  machine beat and bright synths.\nduration: 60\n"), "{forced}");
        let forced = forced_prefix(PLAN, &[("language", "en".into())]).unwrap();
        assert!(forced.ends_with("keyscale: G major\nlanguage: en\n"), "{forced}");
        assert_eq!(yaml_text("no"), "'no'");
        let script = ace_dit::script_language;
        assert_eq!(
            [script("City lights"), script("君の名は ずっと"), script("我们一起走"), script("사랑해"), script("Привет мир"), script("Привіт світ")],
            ["en", "ja", "zh", "ko", "ru", "uk"]
        );
        assert_eq!(number_text(30.0), "30");
    }
}
