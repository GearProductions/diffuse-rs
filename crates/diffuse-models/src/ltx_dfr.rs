//! LTX-2.5's DFR (Diffusion Fidelity Rendering; `ltx-pipelines`' `DFRPipeline`): the distilled model run in more
//! stages, for detail that holds in fast motion.
//!
//! The model makes keyframes beside the clip: slots of tokens that stand for one frame of the video each, where a
//! latent frame of the clip stands for 8, one at the end of every segment of 24 or 32 frames. The clip is seen with
//! them, and sharpened by them. The first stage makes both at half the size; the second, both twice as large, with
//! the detailing LoRA at half its strength (the Pixel-Spatial-Upscaler) and the first stage's clip as its guide.
//!
//! Then, if asked: rounds that double the frames a second, each the clip's latent through the temporal upscaler and
//! denoised from 0.975 again in parts cut at the keyframes, the keyframes held at 0.95 and new ones made halfway
//! between them; and a last pass at twice the size, the keyframes decoded, stretched and encoded again. A part after
//! the first begins on the last keyframe before the cut, with what the part before made between the two held as it
//! is, so that nothing has to be blended.
//!
//! The stages are walked twice: once over latents of zeros, to know every size the transformer will be laid out for
//! before its weights are on the card, then over the clip.

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;

use crate::flux2::{from_bf16, to_bf16};
use crate::ltx_chunks::{latent_frames, sound_frames};
use crate::ltx_pipeline::{
    Clip, Context, DECODE_OVERLAP, DECODE_TILE, Decoder, Gaussian, LoraWeights, STAGE1, STAGE2, Sampling, SoundDecoder, Still, Transformer,
    Upsampler, Way, encoder_for, lasting, noised, read_prompt, sampled,
};
use crate::ltx_tokens::{Scene, TOKEN, Tokens};
use crate::ltx_transformer::{Sparse, Transformer as Layout};
use crate::ltx_video::{Upsampler as UpsamplerPlan, VideoDecoder};
use crate::progress::{self, Watch};
use crate::tiles::Grid;

/// How strongly a round holds the keyframes it was given.
const ANCHOR: f32 = 0.95;
/// How much of a round's step is noise made anew.
const ROUND_ETA: f32 = 0.5;
/// The last pass's windows, and what they share, in latent cells.
const WINDOW: u32 = 32;
const SHARED: u32 = 2;

/// The keyframes made so far: a latent frame each, by the video's frame it is.
type Planes = BTreeMap<u32, Vec<u8>>;

/// A clip to make by DFR.
#[derive(Debug)]
pub struct Dfr {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    /// The clip's frames and frames a second before the rounds.
    pub frames: u32,
    pub fps: f32,
    pub seed: u64,
    /// The transformer's 8-bit weights (`Request::group`).
    pub group: u32,
    pub images: Vec<Still>,
    /// How many times the frames a second are doubled: 0 to 2.
    pub rounds: u32,
    /// The first two stages at half the size, and a last pass at the size.
    pub larger: bool,
    /// The diffusion decoder's file, to decode the pictures with it, which sees the keyframes, rather than with the
    /// convolutional one.
    pub diffusion: Option<WeightFile>,
    /// The passes after the first attend sparsely (`Request::sparse`).
    pub sparse: Option<f32>,
}

/// The detailing LoRA's strength (`DETAILING_LORA_STRENGTH`).
pub const DETAILING: f32 = 0.5;

impl Dfr {
    /// The clip's frames and frames a second after the rounds.
    pub fn result(&self) -> (u32, f32) {
        (((self.frames - 1) << self.rounds) + 1, self.fps * (1 << self.rounds) as f32)
    }

    fn check(&self) -> Result<()> {
        let cell = if self.larger { 128 } else { 64 };
        ensure!(
            self.width.is_multiple_of(cell) && self.height.is_multiple_of(cell) && self.width >= 2 * cell && self.height >= 2 * cell,
            "the sides are multiples of {cell}, {} or more: {}x{} is not",
            2 * cell,
            self.width,
            self.height
        );
        ensure!(self.frames % 8 == 1 && self.frames >= 9, "the frames are one more than a multiple of 8, 9 or more: {} is not", self.frames);
        ensure!(self.fps > 0.0 && sound_frames(self.frames, self.fps) >= 1, "at least a twenty-fifth of a second");
        ensure!(self.rounds <= 2, "the frames a second are doubled at most twice");
        self.images.iter().try_for_each(|image| image.check(self.frames))
    }

    /// Latent rows and columns of the clip at a stage: 0 the first, 1 the second (and the rounds), 2 the last pass.
    fn cells(&self, stage: u32) -> [u32; 2] {
        let smaller = 32 << (u32::from(self.larger) + 1 - stage);
        [self.height / smaller, self.width / smaller]
    }
}

/// The clip's frames made up to a whole number of segments, and the keyframes: every segment's last frame
/// (`resolve_canvas`). Segments are of 24 frames or of 32, whichever adds less (32 when neither does).
fn canvas(frames: u32) -> (u32, Vec<u32>) {
    let content = frames - 1;
    let added = |segment: u32| content.next_multiple_of(segment) - content;
    let segment = if added(24) < added(32) { 24 } else { 32 };
    let count = content.div_ceil(segment);
    (segment * count + 1, (1..=count).map(|i| i * segment).collect())
}

/// The frames a second the model is told: past 30 it knows only 60 (`conditioning_fps`).
fn told(fps: f32) -> f32 {
    if fps > 30.0 { 60.0 } else { fps }
}

/// A part of a round (`TemporalTile`): the latent frames that are its own, the keyframes in it, and those to make.
#[derive(Clone, Debug, PartialEq)]
struct Part {
    start: u32,
    end: u32,
    anchors: Vec<u32>,
    slots: Vec<u32>,
}

/// A clip of `frames` cut in `count` parts at its keyframes (`seams`, the last one its last frame): the segments dealt
/// out, the first parts taking those left over; new keyframes halfway along each segment.
fn parts(seams: &[u32], frames: u32, count: u32) -> Vec<Part> {
    if seams.is_empty() {
        return vec![Part { start: 0, end: latent_frames(frames), anchors: Vec::new(), slots: Vec::new() }];
    }
    let edges: Vec<u32> = std::iter::once(0).chain(seams.iter().map(|p| p / 8)).collect();
    let halfway: Vec<u32> = edges.iter().zip(seams).map(|(a, b)| (8 * a + b) / 2).collect();
    let segments = seams.len();
    let count = (count as usize).min(segments);
    let mut cursor = 0;
    (0..count)
        .map(|i| {
            let start = if i == 0 { 0 } else { edges[cursor] + 1 };
            cursor += segments / count + usize::from(i < segments % count);
            let end = edges[cursor] + 1;
            let inside = |all: &[u32]| all.iter().copied().filter(|p| (start * 8..=(end - 1) * 8).contains(p)).collect();
            Part { start, end, anchors: inside(seams), slots: inside(&halfway) }
        })
        .collect()
}

/// How a part after the first begins (`TilePrefix`): on the last keyframe before the cut, then the latent frames
/// between that and the cut, `cells` in all, held.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Lead {
    /// The keyframe, a frame of the video.
    plane: u32,
    /// The first latent frame after it.
    from: u32,
    cells: u32,
    /// The first frame of the video that is made.
    resumes: u32,
}

fn lead<'a>(part: &Part, planes: impl Iterator<Item = &'a u32>) -> Result<Lead> {
    let seam = (part.start - 1) * 8;
    let plane = planes.copied().filter(|&p| p < seam).max().context("a keyframe before the cut")?;
    ensure!(plane.is_multiple_of(8), "a keyframe at frame {plane}, inside a latent frame");
    Ok(Lead { plane, from: plane / 8 + 1, cells: 1 + (seam - plane) / 8, resumes: seam + 1 })
}

/// The first stage's sound over a part of a round: `tokens` latent frames read evenly between two times, given as
/// shares of the whole (`audio_latent_for_tile`, `resample_audio_time`: in bf16, each operation rounded).
fn heard(sound: &[u8], [from, to]: [f64; 2], tokens: u32) -> Vec<u8> {
    let b = |v: f32| from_bf16(to_bf16(v));
    let whole = sound.len() / TOKEN;
    let (from, to) = (from * whole as f64, to * whole as f64);
    let step = (to - from) / tokens as f64;
    let number = |frame: usize, i: usize| from_bf16(u16::from_le_bytes([sound[frame * TOKEN + 2 * i], sound[frame * TOKEN + 2 * i + 1]]));
    let mut out = Vec::with_capacity(tokens as usize * TOKEN);
    for t in 0..tokens {
        let at = (from as f32 + step as f32 * t as f32).clamp(0.0, (whole - 1) as f32);
        let low = at.floor() as usize;
        let high = (low + 1).min(whole - 1);
        let share = b(at - low as f32);
        for i in 0..TOKEN / 2 {
            out.extend(to_bf16(b(number(low, i) * b(1.0 - share)) + b(number(high, i) * share)).to_le_bytes());
        }
    }
    out
}

/// One run of the transformer over its levels: what it sees, and what it starts from.
pub struct Pass {
    pub scene: Scene,
    /// The tokens' latents before the noise: the clip's own, then the appended ones'.
    pub video: Vec<u8>,
    pub sound: Option<Vec<u8>>,
    pub sigmas: &'static [f32],
    pub eta: f32,
    /// With the detailing LoRA.
    pub detail: bool,
    pub what: String,
}

/// What the stages are walked with: the models, stand-ins that only see the sizes, or a reference's results.
pub trait Models {
    /// Both streams' tokens, denoised.
    fn sample(&mut self, pass: Pass) -> Result<(Vec<u8>, Vec<u8>)>;
    /// A latent at twice the rows and columns, or (`time`) of twice the frames less one.
    fn upscale(&mut self, latent: &[u8], shape: [u32; 3], time: bool) -> Result<Vec<u8>>;
    /// Single latent frames decoded, their pictures stretched to twice the size, and encoded again.
    fn redraw(&mut self, planes: &[&[u8]], cells: [u32; 2]) -> Result<Vec<Vec<u8>>>;
}

/// The clip's tokens with what conditions them, and what they start from.
struct Scenery {
    video: Tokens,
    latent: Vec<u8>,
    fps: f32,
}

impl Scenery {
    /// A clip of `grid` at the frames a second the model is told, from its latent or from nothing.
    fn new(grid: [u32; 3], fps: f32, latent: Option<Vec<u8>>) -> Scenery {
        let video = Tokens::video(grid, fps);
        let latent = latent.unwrap_or_else(|| vec![0; video.len() * TOKEN]);
        Scenery { video, latent, fps }
    }

    /// The keyframes to make at the video's `frames`, from `planes` or from nothing; where they are among the
    /// latents.
    fn slots(&mut self, frames: &[u32], planes: Option<Vec<u8>>) -> Result<std::ops::Range<usize>> {
        // (What is appended before them starts from nothing, as the makers' guides do.)
        let first = self.video.len() * TOKEN;
        self.latent.resize(first, 0);
        self.video.slots(frames, self.fps)?;
        self.latent.extend(planes.unwrap_or_else(|| vec![0; self.video.len() * TOKEN - first]));
        ensure!(self.latent.len() == self.video.len() * TOKEN, "a latent frame for each keyframe");
        Ok(first..self.latent.len())
    }

    /// Holds a part's first latent frames: the keyframe it starts on, then what the part before made up to the cut
    /// (`lead_in_carryover`; `before`: the latent frame of the clip that its first one stands for, and its latent).
    /// The bytes held.
    fn carry(&mut self, lead: &Lead, (base, before): &(u32, Vec<u8>)) -> Result<usize> {
        let plane = (self.video.grid[1] * self.video.grid[2]) as usize * TOKEN;
        let (from, held) = ((lead.from - base) as usize * plane, lead.cells as usize * plane);
        let kept = before.get(from..from + held - plane).context("what the part before made, up to the cut")?;
        let latent = [&self.latent[..plane], kept].concat();
        self.video.replace(0, &latent, 1.0)?;
        Ok(held)
    }

    fn done(mut self, sound: Tokens, tiles: Option<Grid>) -> Result<(Scene, Vec<u8>)> {
        self.latent.resize(self.video.len() * TOKEN, 0);
        let tiles = tiles.unwrap_or_else(|| Grid::whole(self.video.grid));
        Ok((Scene::new(self.video, sound, tiles)?, self.latent))
    }
}

/// What the stages made: the clip's latent, cut to the frames asked for, its keyframes (by the video's frame), and
/// the first stage's sound.
pub struct Rendered {
    pub video: Vec<u8>,
    pub planes: BTreeMap<u32, Vec<u8>>,
    pub sound: Vec<u8>,
}

/// The pictures' latents, by stage (`Dfr::cells`), then by picture.
type Pictures = [Vec<Vec<u8>>; 3];

/// The first stage's sound and the seconds it lasts: every part of a later pass hears its own of it, held.
struct Heard {
    sound: Vec<u8>,
    seconds: f64,
}

impl Heard {
    fn part(&self, start: u32, frames: u32, fps: f32) -> Result<Tokens> {
        let at = |frame: u32| frame as f64 / fps as f64 / self.seconds;
        let mut tokens = Tokens::sound(sound_frames(frames, told(fps)));
        let latent = heard(&self.sound, [at(start), at(start + frames)], tokens.own() as u32);
        tokens.freeze(&latent)?;
        Ok(tokens)
    }
}

/// The stages of a request without pictures, over any `models` (to check them).
pub fn walk(request: &Dfr, smaller: u32, models: &mut dyn Models) -> Result<Rendered> {
    ensure!(request.images.is_empty(), "the pictures' latents are not given here");
    Walk { request, pictures: &Default::default(), smaller, models }.run()
}

/// A walk over a request's stages.
struct Walk<'a> {
    request: &'a Dfr,
    pictures: &'a Pictures,
    /// How many times smaller than the clip the detailing LoRA's guide is.
    smaller: u32,
    models: &'a mut dyn Models,
}

impl Walk<'_> {
    /// The pictures for a clip that is `scale` times denser in time than the request's, those at its frames from
    /// `span`'s first to its last (all of them without one), counted from `start`.
    fn put(&self, stage: usize, scenery: &mut Scenery, scale: u32, start: u32, span: Option<[u32; 2]>) -> Result<()> {
        for (image, latent) in self.request.images.iter().zip(&self.pictures[stage]) {
            let at = image.frame * scale as i32;
            if span.is_none_or(|[first, last]| (first as i32..=last as i32).contains(&at)) {
                image.put(&mut scenery.video, latent, at - start as i32, scenery.fps)?;
            }
        }
        Ok(())
    }

    /// The stages, in order (`DFRPipeline.__call__`).
    fn run(mut self) -> Result<Rendered> {
        let (frames, positions) = canvas(self.request.frames);
        let fps = self.request.fps;
        let sound_tokens = sound_frames(frames, fps);

        // The first stage: the clip and its keyframes, from noise.
        let [r0, c0] = self.request.cells(0);
        let grid = [latent_frames(frames), r0, c0];
        let mut scenery = Scenery::new(grid, told(fps), None);
        self.put(0, &mut scenery, 1, 0, None)?;
        let slots = scenery.slots(&positions, None)?;
        let own = scenery.video.own() * TOKEN;
        let (scene, video) = scenery.done(Tokens::sound(sound_tokens), None)?;
        let what = format!("the clip and {} keyframes at half the size", positions.len());
        let (made, sound) = self.models.sample(Pass { scene, video, sound: None, sigmas: &STAGE1, eta: 1.0, detail: false, what })?;
        let small = &made[..own];

        // The second: both at twice the size, the first's clip as the guide.
        let [rows, cols] = self.request.cells(1);
        let upscaled = self.models.upscale(small, grid, false)?;
        let mut scenery = Scenery::new([grid[0], rows, cols], told(fps), Some(upscaled));
        self.put(1, &mut scenery, 1, 0, None)?;
        let larger = self.models.upscale(&made[slots], [positions.len() as u32, r0, c0], false)?;
        let slots = scenery.slots(&positions, Some(larger))?;
        scenery.video.reference(small, grid, 1.0, (self.smaller, 1), told(fps))?;
        let own = scenery.video.own() * TOKEN;
        let (scene, video) = scenery.done(Tokens::sound(sound_tokens), None)?;
        let what = "both at the size".to_string();
        // (Its sound goes with the detailing LoRA, and is not kept.)
        let (made, _) = self.models.sample(Pass { scene, video, sound: Some(sound.clone()), sigmas: &STAGE2, eta: 1.0, detail: true, what })?;
        let planes: Planes = positions.iter().copied().zip(made[slots].chunks((rows * cols) as usize * TOKEN).map(<[u8]>::to_vec)).collect();

        let heard = Heard { sound, seconds: frames as f64 / fps as f64 };
        let mut state = State { video: made[..own].to_vec(), planes, frames, fps, seams: Vec::new() };
        for round in 1..=self.request.rounds {
            state = self.round(round, state, &heard)?;
        }
        if self.request.larger {
            state = self.last(state, &heard)?;
        }

        // (The frames that made up whole segments are dropped.)
        let State { mut video, mut planes, frames, .. } = state;
        let (wanted, _) = self.request.result();
        video.truncate(video.len() / latent_frames(frames) as usize * latent_frames(wanted) as usize);
        planes.retain(|at, _| *at < wanted);
        Ok(Rendered { video, planes, sound: heard.sound })
    }

    /// A round of twice the frames a second (`run_one_temporal_round`).
    fn round(&mut self, round: u32, state: State, heard: &Heard) -> Result<State> {
        let [rows, cols] = self.request.cells(1);
        let plane = (rows * cols) as usize * TOKEN;
        let upscaled = self.models.upscale(&state.video, [latent_frames(state.frames), rows, cols], true)?;
        let (frames, fps) = (2 * (state.frames - 1) + 1, 2.0 * state.fps);
        let given: Planes = state.planes.into_iter().map(|(at, latent)| (2 * at, latent)).collect();
        let seams: Vec<u32> = given.keys().copied().collect();
        let mut planes = given.clone();
        let cut = parts(&seams, frames, 1 << round);
        let mut video: Vec<u8> = Vec::with_capacity(upscaled.len());
        let mut before: Option<(u32, Vec<u8>)> = None;
        for (i, part) in cut.iter().enumerate() {
            let begins = if i == 0 { None } else { Some(lead(part, planes.keys())?) };
            let latent = begun(&begins, part, &planes, &upscaled, plane);
            let (start, resumes) = begins.map_or((0, 0), |l| (l.plane, l.resumes));
            let cells = (latent.len() / plane) as u32;
            let count = 8 * (cells - 1) + 1;
            let mut scenery = Scenery::new([cells, rows, cols], told(fps), Some(latent));
            self.put(1, &mut scenery, 1 << round, start, Some([start, start + count - 1]))?;
            for at in part.anchors.iter().filter(|&&at| at >= resumes) {
                scenery.video.guide(&given[at], (at - start) as i32, ANCHOR, told(fps))?;
            }
            // (Each new keyframe from the latent frame nearest it.)
            let local: Vec<u32> = part.slots.iter().map(|at| at - start).collect();
            let nearest = |at: &u32| ((*at as f64 / 8.0).round_ties_even() as u32).min(cells - 1) as usize * plane;
            let from: Vec<u8> = local.iter().flat_map(|at| scenery.latent[nearest(at)..][..plane].to_vec()).collect();
            let slots = if local.is_empty() { 0..0 } else { scenery.slots(&local, Some(from))? };
            let held = match (&begins, &before) {
                (Some(lead), Some(before)) => scenery.carry(lead, before)?,
                _ => 0,
            };
            let own = scenery.video.own() * TOKEN;
            let (scene, latent) = scenery.done(heard.part(start, count, fps)?, None)?;
            let what = format!("{fps} frames a second, part {} of {}", i + 1, cut.len());
            let pass = Pass { scene, video: latent, sound: None, sigmas: &STAGE1[4..], eta: ROUND_ETA, detail: false, what };
            let (made, _) = self.models.sample(pass)?;
            for (at, latent) in part.slots.iter().zip(made[slots].chunks(plane)) {
                planes.entry(*at).or_insert_with(|| latent.to_vec());
            }
            video.extend_from_slice(&made[held..own]);
            before = Some((begins.map_or(0, |l| l.from - 1), made[..own].to_vec()));
        }
        ensure!(video.len() == upscaled.len(), "a round's parts make the clip");
        Ok(State { video, planes, frames, fps, seams })
    }

    /// The last pass (`run_spatial_epilogue`), at twice the size: the clip through the upscaler, its keyframes drawn
    /// again larger and held, the smaller clip as the guide, in windows of the picture that blend at every step.
    fn last(&mut self, state: State, heard: &Heard) -> Result<State> {
        let State { video: small, planes, frames, fps, seams } = state;
        let ([r1, c1], [rows, cols]) = (self.request.cells(1), self.request.cells(2));
        let (small_plane, plane) = ((r1 * c1) as usize * TOKEN, (rows * cols) as usize * TOKEN);
        // The clip's first frame is drawn again too, unless a picture is there.
        let opens = !self.request.images.iter().any(|image| image.frame == 0);
        let mut drawn: Vec<&[u8]> = planes.values().map(Vec::as_slice).collect();
        if opens {
            drawn.push(&small[..small_plane]);
        }
        let mut drawn = self.models.redraw(&drawn, [r1, c1])?;
        let opening = if opens { drawn.pop() } else { None };
        let planes: Planes = planes.keys().copied().zip(drawn).collect();
        let upscaled = self.models.upscale(&small, [latent_frames(frames), r1, c1], false)?;

        let side = |cells: u32| {
            let count = (cells - SHARED).div_ceil(WINDOW - SHARED).max(1);
            (cells + SHARED * (count - 1)).div_ceil(count)
        };
        let cut = parts(&seams, frames, 1 << self.request.rounds);
        let mut video = Vec::with_capacity(upscaled.len());
        let mut before: Option<(u32, Vec<u8>)> = None;
        for (i, part) in cut.iter().enumerate() {
            let begins = if i == 0 { None } else { Some(lead(part, planes.keys())?) };
            let latent = begun(&begins, part, &planes, &upscaled, plane);
            let (start, resumes, first) = begins.map_or((0, 0, 0), |l| (l.plane, l.resumes, l.from - 1));
            let cells = (latent.len() / plane) as u32;
            let ends = (part.end - 1) * 8;
            let mut scenery = Scenery::new([cells, rows, cols], told(fps), Some(latent));
            self.put(2, &mut scenery, 1 << self.request.rounds, start, Some([start.max(resumes), ends]))?;
            for (at, latent) in planes.range(start.max(resumes)..=ends) {
                scenery.video.guide(latent, (at - start) as i32, 1.0, told(fps))?;
            }
            if let Some(opening) = opening.as_ref().filter(|_| i == 0) {
                scenery.video.guide(opening, 0, 1.0, told(fps))?;
            }
            let guide = &small[first as usize * small_plane..part.end as usize * small_plane];
            scenery.video.reference(guide, [cells, r1, c1], 1.0, (self.smaller, 1), told(fps))?;
            let held = match (&begins, &before) {
                (Some(lead), Some(before)) => scenery.carry(lead, before)?,
                _ => 0,
            };
            let own = scenery.video.own() * TOKEN;
            let tiles = Grid::new([cells, rows, cols], [cells, side(rows), side(cols)], [0, SHARED, SHARED])?;
            let what = format!("twice the size, part {} of {}: {} windows", i + 1, cut.len(), tiles.tiles().len());
            let (scene, latent) = scenery.done(heard.part(start, 8 * (cells - 1) + 1, fps)?, Some(tiles))?;
            let (made, _) = self.models.sample(Pass { scene, video: latent, sound: None, sigmas: &STAGE2, eta: 1.0, detail: true, what })?;
            video.extend_from_slice(&made[held..own]);
            before = Some((first, made[..own].to_vec()));
        }
        ensure!(video.len() == upscaled.len(), "the last pass's parts make the clip");
        Ok(State { video, planes, frames, fps, seams })
    }
}

/// The clip between two stages: its latent, its keyframes, its frames and frames a second, and the keyframes the last
/// round was cut at.
struct State {
    video: Vec<u8>,
    planes: Planes,
    frames: u32,
    fps: f32,
    seams: Vec<u32>,
}

/// What a part starts from: its latent frames, after the keyframe it begins on and those up to the cut.
fn begun(begins: &Option<Lead>, part: &Part, planes: &Planes, whole: &[u8], plane: usize) -> Vec<u8> {
    let end = part.end as usize * plane;
    match begins {
        Some(lead) => [&planes[&lead.plane], &whole[lead.from as usize * plane..end]].concat(),
        None => whole[..end].to_vec(),
    }
}

/// The sizes alone: every layout the transformer will have, in order.
struct Sizes<'a> {
    layout: &'a dyn Fn(&Pass) -> Layout,
    seen: Vec<Layout>,
    steps: usize,
}

impl Models for Sizes<'_> {
    fn sample(&mut self, pass: Pass) -> Result<(Vec<u8>, Vec<u8>)> {
        let layout = pass.scene.layout((self.layout)(&pass));
        self.steps += pass.sigmas.len() - 1;
        if !self.seen.contains(&layout) {
            self.seen.push(layout);
        }
        Ok((pass.video, vec![0; pass.scene.sound.len() * TOKEN]))
    }

    fn upscale(&mut self, latent: &[u8], [frames, ..]: [u32; 3], time: bool) -> Result<Vec<u8>> {
        Ok(vec![0; if time { latent.len() / frames as usize * (2 * frames as usize - 1) } else { 4 * latent.len() }])
    }

    fn redraw(&mut self, planes: &[&[u8]], _: [u32; 2]) -> Result<Vec<Vec<u8>>> {
        Ok(planes.iter().map(|p| vec![0; 4 * p.len()]).collect())
    }
}

/// The models on the card.
struct Card<'a, 'g, 'w> {
    gpu: &'g Gpu,
    files: &'a [WeightFile; 5],
    temporal: Option<&'a WeightFile>,
    detail: &'a LoraWeights,
    context: Context,
    layout: &'a dyn Fn(&Pass) -> Layout,
    later: Vec<Layout>,
    threads: usize,
    seed: u64,
    passes: u64,
    transformer: Option<Transformer<'g>>,
    start: Instant,
    watch: &'a mut Watch<'w>,
    /// The steps of all the passes.
    steps: usize,
}

impl Models for Card<'_, '_, '_> {
    fn sample(&mut self, pass: Pass) -> Result<(Vec<u8>, Vec<u8>)> {
        let like = (self.layout)(&pass);
        self.passes += 1;
        let mut noise = Gaussian::new(self.seed.wrapping_add(10_000 * self.passes));
        match &mut self.transformer {
            Some(transformer) => transformer.restage(pass.scene, like)?,
            None => {
                self.transformer = Some(self.watch.loading(|watch| {
                    let loaded = Transformer::load_staged(self.gpu, &self.files[1], pass.scene, like, &self.later, &self.context, self.threads)?;
                    loaded.told(self.start.elapsed(), watch);
                    Ok(loaded)
                })?);
                self.watch.begin(progress::Stage::Sample, self.steps)?;
            }
        }
        let transformer = self.transformer.as_ref().context("the transformer")?;
        if pass.detail {
            transformer.lora(self.detail)?;
        }
        self.watch.say(pass.what);
        let (video, audio) = noised(&transformer.scene, [Some(&pass.video), pass.sound.as_deref()], pass.sigmas[0], &mut noise);
        let how = Sampling { way: Way::Ancestral(pass.eta), guidance: None, cache: None };
        sampled(transformer, &how, pass.sigmas, video, audio, &mut noise, self.watch)
    }

    fn upscale(&mut self, latent: &[u8], [frames, rows, cols]: [u32; 3], time: bool) -> Result<Vec<u8>> {
        let file = if time { self.temporal.context("the temporal upscaler's file")? } else { &self.files[2] };
        Ok(Upsampler::load(self.gpu, file, &self.files[3], UpsamplerPlan { frames, rows, cols, time })?.upsample(latent)?.0)
    }

    fn redraw(&mut self, planes: &[&[u8]], [rows, cols]: [u32; 2]) -> Result<Vec<Vec<u8>>> {
        let tiles = Grid::new([1, rows, cols], DECODE_TILE, DECODE_OVERLAP)?;
        let [frames, r, c] = tiles.tile();
        let decoder = Decoder::load(self.gpu, &self.files[3], VideoDecoder { frames, rows: r, cols: c })?;
        let pictures = planes.iter().map(|latent| Ok(decoder.decode_tiled(latent, &tiles)?.0)).collect::<Result<Vec<_>>>()?;
        drop(decoder);
        let (encoder, tiles) = encoder_for(self.gpu, &self.files[3], [1, 2 * rows, 2 * cols])?;
        let (h, w) = (32 * rows, 32 * cols);
        let again = |picture: &Vec<u8>| Ok(encoder.encode_tiled(&twice(picture, h, w), &tiles)?.0);
        pictures.iter().map(again).collect()
    }
}

/// A clip made by DFR. `files` are as for `ltx_pipeline::make`, `temporal` the temporal upscaler's (needed for the
/// rounds), `detail` the Pixel-Spatial-Upscaler's LoRA opened at `DETAILING`. Decoded by the convolutional
/// autoencoder, which does not look at the keyframes, unless the request holds the diffusion decoder's file.
pub fn make(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    temporal: Option<&WeightFile>,
    detail: &LoraWeights,
    request: &Dfr,
    threads: usize,
    watch: &mut Watch,
) -> Result<Clip> {
    let rendered = render(gpu, files, temporal, detail, request, threads, watch)?;
    let start = Instant::now();
    let ((frames, fps), [rows, cols]) = (request.result(), request.cells(1 + u32::from(request.larger)));
    let shape = [latent_frames(frames), rows, cols];
    let (pictures, count) = match &request.diffusion {
        Some(file) => {
            watch.begin(progress::Stage::Decode, 2)?;
            let places: Vec<u32> = rendered.planes.keys().copied().collect();
            let planes: Vec<u8> = rendered.planes.values().flatten().copied().collect();
            let decoder = crate::ltx_diffusion_vae::Decoder::load(gpu, file, shape, &places)?;
            let (pictures, took) = decoder.decode(&rendered.video, &planes, request.seed)?;
            watch.done(took)?;
            (pictures, decoder.tiles().0)
        }
        None => {
            let tiles = Grid::new(shape, DECODE_TILE, DECODE_OVERLAP)?;
            let [f, r, c] = tiles.tile();
            let count = tiles.tiles().len();
            watch.begin(progress::Stage::Decode, count + 1)?;
            let decoder = Decoder::load(gpu, &files[3], VideoDecoder { frames: f, rows: r, cols: c })?;
            (decoder.decode_tiled_watched(&rendered.video, &tiles, watch)?.0, count)
        }
    };
    let sounding = Instant::now();
    let tokens = (rendered.sound.len() / TOKEN) as u32;
    let sound = SoundDecoder::load(gpu, &files[4], crate::ltx_audio::AudioDecoder::new(tokens), threads)?.decode(&rendered.sound)?.samples;
    watch.done(sounding.elapsed())?;
    watch.say(format!("decoded in {:.1} s{}", start.elapsed().as_secs_f64(), if count > 1 { format!(" ({count} tiles)") } else { String::new() }));
    Ok(Clip { frames: pictures, width: request.width, height: request.height, count: frames, fps, sound: lasting(sound, frames, fps) })
}

/// The clip's latents, before the decoders.
pub fn render(
    gpu: &Gpu,
    files: &[WeightFile; 5],
    temporal: Option<&WeightFile>,
    detail: &LoraWeights,
    request: &Dfr,
    threads: usize,
    watch: &mut Watch,
) -> Result<Rendered> {
    request.check()?;
    ensure!(request.rounds == 0 || temporal.is_some(), "more frames a second need the temporal upscaler's file");
    ensure!(detail.smaller == 2 && detail.slower == 1, "the detailing LoRA reads a guide of half the size (the Pixel-Spatial-Upscaler)");
    let context = read_prompt(gpu, &files[..2], &request.prompt, threads, watch)?;
    let start = Instant::now();
    let mut pictures: Pictures = Default::default();
    if !request.images.is_empty() {
        watch.begin(progress::Stage::EncodeGuide, request.images.len() * (2 + usize::from(request.larger)))?;
        for (stage, latents) in pictures.iter_mut().enumerate().take(2 + usize::from(request.larger)) {
            let [rows, cols] = request.cells(stage as u32);
            let (encoder, tiles) = encoder_for(gpu, &files[3], [1, rows, cols])?;
            for image in &request.images {
                let (latent, took) = encoder.encode_tiled_values(&image.fitted(32 * cols, 32 * rows), &tiles)?;
                latents.push(latent);
                watch.done(took)?;
            }
        }
        watch.say(format!("the pictures encoded in {:.1} s", start.elapsed().as_secs_f64()));
    }
    let layout = |pass: &Pass| {
        let lora = if pass.detail { detail.lora } else { Default::default() };
        let steps = pass.sigmas.len() as u32 - 1;
        // (The first stage, at half the size, whole.)
        let tokens = pass.scene.layout(Layout::of(steps, 0)).sequence();
        let sparse = Sparse::of(request.sparse.filter(|_| pass.sigmas[0] != 1.0), tokens, steps, false);
        Layout { lora, sparse, ..Layout::of(steps, request.group) }
    };
    let mut sizes = Sizes { layout: &layout, seen: Vec::new(), steps: 0 };
    Walk { request, pictures: &pictures, smaller: detail.smaller, models: &mut sizes }.run()?;
    sizes.seen.remove(0);
    let start = Instant::now();
    let mut card = Card {
        gpu,
        files,
        temporal,
        detail,
        context,
        layout: &layout,
        later: sizes.seen,
        threads,
        seed: request.seed,
        passes: 0,
        transformer: None,
        start,
        watch: &mut *watch,
        steps: sizes.steps,
    };
    let rendered = Walk { request, pictures: &pictures, smaller: detail.smaller, models: &mut card }.run()?;
    drop(card);
    watch.say(format!("sampled in {:.1} s", start.elapsed().as_secs_f64()));
    Ok(rendered)
}

/// A picture at twice its size (Lanczos, as Pillow's).
fn twice(rgb: &[u8], height: u32, width: u32) -> Vec<u8> {
    use crate::resample::{Filter, resize};
    resize(rgb, height, width, 3, 2 * height, 2 * width, Filter::Lanczos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_canvas_is_whole_segments_and_the_keyframes_end_them() {
        assert_eq!(canvas(49), (49, vec![24, 48]));
        // 24 and 32 both end at 96: the longer.
        assert_eq!(canvas(97), (97, vec![32, 64, 96]));
        assert_eq!(canvas(121), (121, vec![24, 48, 72, 96, 120]));
        assert_eq!(canvas(89), (97, vec![32, 64, 96]));
        assert_eq!(canvas(9), (25, vec![24]));
    }

    #[test]
    fn a_round_is_cut_at_keyframes_and_makes_one_halfway_along_each_segment() {
        // 49 frames, doubled: keyframes at 48 and 96 of 97, two parts.
        let cut = parts(&[48, 96], 97, 2);
        assert_eq!(cut[0], Part { start: 0, end: 7, anchors: vec![48], slots: vec![24] });
        assert_eq!(cut[1], Part { start: 7, end: 13, anchors: vec![96], slots: vec![72] });
        // The second part starts on the keyframe just made at 24, with the frames up to 48 held.
        assert_eq!(lead(&cut[1], [24, 48, 96].iter()).unwrap(), Lead { plane: 24, from: 4, cells: 4, resumes: 49 });
        // Five segments in two parts: three, then two; and no more parts than segments.
        let edges = |count| parts(&[48, 96, 144, 192, 240], 241, count).iter().map(|p| (p.start, p.end)).collect::<Vec<_>>();
        assert_eq!(edges(2), [(0, 19), (19, 31)]);
        assert_eq!(edges(8).len(), 5);
        assert_eq!(parts(&[], 49, 1), [Part { start: 0, end: 7, anchors: vec![], slots: vec![] }]);
    }

    #[test]
    fn a_part_hears_its_own_seconds_of_the_sound() {
        let sound: Vec<u8> = (0..8).flat_map(|t| std::iter::repeat_n(to_bf16(t as f32).to_le_bytes(), 128).flatten()).collect();
        let read = |span, tokens| heard(&sound, span, tokens).chunks(TOKEN).map(|t| from_bf16(u16::from_le_bytes([t[0], t[1]]))).collect::<Vec<_>>();
        assert_eq!(read([0.0, 1.0], 8), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(read([0.5, 1.0], 8), [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.0]);
    }

    fn request(rounds: u32, larger: bool) -> Dfr {
        Dfr {
            prompt: String::new(),
            width: 768,
            height: 512,
            frames: 49,
            fps: 24.0,
            seed: 1,
            group: 128,
            images: Vec::new(),
            rounds,
            larger,
            diffusion: None,
            sparse: None,
        }
    }

    fn sizes(request: &Dfr) -> (Vec<Layout>, Rendered) {
        let layout = |pass: &Pass| Layout::of(pass.sigmas.len() as u32 - 1, 128);
        let mut sizes = Sizes { layout: &layout, seen: Vec::new(), steps: 0 };
        let made = Walk { request, pictures: &Default::default(), smaller: 2, models: &mut sizes }.run().unwrap();
        (sizes.seen, made)
    }

    #[test]
    fn the_stages_are_of_the_makers_sizes() {
        let (seen, made) = sizes(&request(1, false));
        let of = |l: &Layout| (l.frames, l.rows, l.cols, l.extra, l.audio);
        // 7 latent frames and 2 keyframes at half the size; then at the size, with the smaller clip.
        assert_eq!(of(&seen[0]), (7, 8, 12, 2 * 96, 51));
        assert_eq!(of(&seen[1]), (7, 16, 24, 2 * 384 + 7 * 96, 51));
        // The first part: a keyframe held and one made. The second: 4 latent frames held, 6 made. At 60 a second.
        assert_eq!(of(&seen[2]), (7, 16, 24, 2 * 384, 20));
        assert_eq!(of(&seen[3]), (10, 16, 24, 2 * 384, 30));
        assert_eq!(seen.len(), 4);
        assert_eq!((made.video.len(), made.planes.keys().copied().collect::<Vec<_>>()), (13 * 384 * TOKEN, vec![24, 48, 72, 96]));
        assert_eq!(request(1, false).result(), (97, 48.0));
    }

    #[test]
    fn the_last_pass_is_at_twice_the_size_in_windows() {
        let big = |rounds| Dfr { width: 2048, height: 1152, ..request(rounds, true) };
        let (seen, made) = sizes(&big(1));
        assert_eq!(made.video.len(), 13 * 36 * 64 * TOKEN);
        // 36 rows in two windows of 19, 64 columns in three of 23.
        let last = &seen[seen.len() - 2];
        assert_eq!((last.frames, last.rows, last.cols), (7, 19, 23));
        let (_, alone) = sizes(&big(0));
        assert_eq!((alone.video.len(), alone.planes.len()), (7 * 36 * 64 * TOKEN, 2));
        // A clip that is not whole segments is cut back to what was asked for.
        let (_, short) = sizes(&Dfr { frames: 41, ..request(1, false) });
        assert_eq!((short.video.len(), short.planes.keys().max()), (11 * 384 * TOKEN, Some(&72)));
    }
}
