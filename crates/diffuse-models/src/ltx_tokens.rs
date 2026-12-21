//! What LTX-2.5's transformer is given a stage: the clip's own tokens, and those that condition it, each with its
//! place in time and space, how much of it is denoised, and its clean latent if it has one (`ltx-core`'s
//! `LatentState` and `conditioning/types`).
//!
//! A picture conditions a clip in one of two ways. Put in place of a latent frame, the clip passes through it
//! (`VideoConditionByLatentIndex`: the first frame of an image-to-video). Appended as a guide, it is one more frame
//! of clean tokens at any time (`VideoConditionByKeyframeIndex`): inside the clip, the clip is drawn to it there;
//! before its start (a negative frame) or after its end, it is seen without being shown. An IC-LoRA's video is
//! appended the same way, over the clip's own times (`VideoConditionByReferenceLatent`).
//!
//! A token's strength `s` sets its mask, `1 - s`: its noise level is the step's times its mask, and what the model
//! makes of it is mixed with its clean latent by the same share.

use anyhow::{Result, ensure};

use crate::flux2::{from_bf16, to_bf16};
use crate::ltx_transformer::Transformer;
use crate::tiles::Grid;

/// Numbers of a token's latent.
const CHANNELS: usize = 128;
/// Bytes of a token's latent.
pub const TOKEN: usize = CHANNELS * 2;
/// What a place is a share of on each axis: seconds, pixels down, pixels across.
const LARGEST: [f32; 3] = [20.0, 2048.0, 2048.0];

/// A token's span on each axis: seconds, pixels down, pixels across.
pub type Place = [[f32; 2]; 3];

/// One modality's tokens (the video's, or the sound's): the clip's, then the ones appended.
#[derive(Clone, Debug)]
pub struct Tokens {
    /// The clip's latent frames, rows and columns (a sound: its frames, 1 and 1).
    pub grid: [u32; 3],
    places: Vec<Place>,
    /// The tokens that stand for one frame of the video, not 8: they get the model's learnt vector for it.
    marked: Vec<bool>,
    /// How much of each token is denoised: 1 made from noise, 0 kept as it is.
    pub mask: Vec<f32>,
    /// Each token's clean latent (bf16; zeros where there is none).
    pub clean: Vec<u8>,
    /// The whole modality is given, not made: the model is told so by a noise level of 0 throughout.
    pub frozen: bool,
}

/// The tokens one pass sees: a tile of the clip's, then the appended ones that belong with it.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    /// The appended tokens it keeps, counted from the first appended.
    pub extra: Vec<u32>,
    /// Each token's place, the middle of its span as a share of the largest, from the tile's own start.
    pub places: Vec<[f32; 3]>,
    pub marked: Vec<bool>,
    /// Which of `Tokens::levels` each token is at.
    pub level: Vec<u32>,
}

impl Tokens {
    /// A video's, all to be made: `grid` latent frames, rows and columns at `fps` frames a second. The first
    /// latent frame spans one frame of the video, each after it 8 (`get_pixel_coords` with the causal fix).
    pub fn video(grid: [u32; 3], fps: f32) -> Tokens {
        let time = |f: u32| [((8 * f + 1) as i64 - 8).max(0) as f32 / fps, (8 * f + 1) as f32 / fps];
        let places = cells(grid).map(|[f, r, c]| [time(f), pixels(r, 1), pixels(c, 1)]).collect::<Vec<_>>();
        let marked = cells(grid).map(|[f, ..]| f == 0).collect();
        Tokens { grid, mask: vec![1.0; places.len()], clean: vec![0; places.len() * TOKEN], marked, places, frozen: false }
    }

    /// A sound's, of `tokens` latent frames (`AudioPatchifier`, causal).
    pub fn sound(tokens: u32) -> Tokens {
        let seconds = |n: u32| ((n * 4) as i64 + 1 - 4).max(0) as f32 * 160.0 / 16000.0;
        let places: Vec<Place> = (0..tokens).map(|n| [[seconds(n), seconds(n + 1)], [0.0; 2], [0.0; 2]]).collect();
        let n = places.len();
        Tokens { grid: [tokens, 1, 1], places, marked: vec![false; n], mask: vec![1.0; n], clean: vec![0; n * TOKEN], frozen: false }
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    pub fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    /// The clip's own tokens.
    pub fn own(&self) -> usize {
        self.grid.iter().product::<u32>() as usize
    }

    /// Puts `latent` (whole latent frames) in place of the clip's from latent frame `at` on, held at `strength`.
    pub fn replace(&mut self, at: u32, latent: &[u8], strength: f32) -> Result<()> {
        let frame = (self.grid[1] * self.grid[2]) as usize;
        let (first, n) = (at as usize * frame, latent.len() / TOKEN);
        ensure!(
            n > 0 && latent.len().is_multiple_of(frame * TOKEN) && first + n <= self.own(),
            "the latent put in place is of the clip's size and in it"
        );
        self.clean[first * TOKEN..][..latent.len()].copy_from_slice(latent);
        self.mask[first..first + n].fill(1.0 - strength);
        Ok(())
    }

    /// Gives the clip's own latent, to be kept but where a token's time meets `span` (seconds): made again there
    /// (`TemporalRegionMask`).
    pub fn retake(&mut self, latent: &[u8], span: [f32; 2]) -> Result<()> {
        let own = self.own();
        ensure!(latent.len() == own * TOKEN, "a latent of {} bytes for the clip's {own} tokens", latent.len());
        self.clean[..latent.len()].copy_from_slice(latent);
        for (mask, place) in self.mask.iter_mut().zip(&self.places).take(own) {
            *mask = if place[0][1] > span[0] && place[0][0] < span[1] { 1.0 } else { 0.0 };
        }
        Ok(())
    }

    /// Gives the clip's own latent, all of it kept: the other modality is made to go with it.
    pub fn freeze(&mut self, latent: &[u8]) -> Result<()> {
        self.retake(latent, [f32::INFINITY, f32::NEG_INFINITY])?;
        self.frozen = true;
        Ok(())
    }

    fn append(&mut self, latent: &[u8], places: Vec<Place>, strength: f32) -> Result<()> {
        ensure!(latent.len() == places.len() * TOKEN, "a latent of {} bytes for {} tokens", latent.len(), places.len());
        // (The makers hold an appended latent's mask in the latent's own type.)
        let mask = from_bf16(to_bf16(1.0 - strength));
        self.mask.extend(std::iter::repeat_n(mask, places.len()));
        self.marked.extend(std::iter::repeat_n(false, places.len()));
        self.clean.extend_from_slice(latent);
        self.places.extend(places);
        Ok(())
    }

    /// Appends a picture's latent (one frame, of the clip's size) as a guide at the video's frame `frame`, which may
    /// be before the clip or after it.
    pub fn guide(&mut self, latent: &[u8], frame: i32, strength: f32, fps: f32) -> Result<()> {
        let time = [frame as f32 / fps, (frame + 1) as f32 / fps];
        let places = cells([1, self.grid[1], self.grid[2]]).map(|[_, r, c]| [time, pixels(r, 1), pixels(c, 1)]).collect();
        self.append(latent, places, strength)
    }

    /// Appends keyframes to be made beside the clip, each one frame of the video, at `frames`
    /// (`VideoGeneratedKeyframeSlots`): marked, as the clip's first latent frame is.
    pub fn slots(&mut self, frames: &[u32], fps: f32) -> Result<()> {
        ensure!(!frames.is_empty() && frames.is_sorted_by(|a, b| a < b), "keyframes in order, one at least");
        ensure!(frames[frames.len() - 1] <= 8 * (self.grid[0] - 1), "a keyframe past the clip's end");
        let nothing = vec![0; (self.grid[1] * self.grid[2]) as usize * TOKEN];
        for &frame in frames {
            let first = self.len();
            self.guide(&nothing, frame as i32, 0.0, fps)?;
            self.marked[first..].fill(true);
        }
        Ok(())
    }

    /// Appends an IC-LoRA's reference video, a latent of `grid` frames, rows and columns: `smaller` times smaller
    /// than the clip on each side, `slower` times fewer frames a second, as its LoRA was trained.
    pub fn reference(&mut self, latent: &[u8], grid: [u32; 3], strength: f32, scale: (u32, u32), fps: f32) -> Result<()> {
        self.reference_after(0, latent, grid, strength, scale, fps)
    }

    /// The same without its first `skipped` frames, each where it would be with them: a chunk's, whose start is
    /// given.
    pub fn reference_after(
        &mut self,
        skipped: u32,
        latent: &[u8],
        grid: [u32; 3],
        strength: f32,
        (smaller, slower): (u32, u32),
        fps: f32,
    ) -> Result<()> {
        let rate = fps / slower as f32;
        // (A slower reference's last frame ends with the clip's: moved back by its first frame's excess.)
        let time = |v: i64| {
            let t = v.max(0) as f32 / rate;
            if slower == 1 { t } else { (t - (slower - 1) as f32 * (1.0 / fps)).max(0.0) }
        };
        ensure!(skipped < grid[0], "a guide longer than the chunk's given start");
        let places = cells(grid)
            .filter(|[f, ..]| *f >= skipped)
            .map(|[f, r, c]| {
                let first = 8 * f as i64;
                [[time(first + 1 - 8), time(first + 1)], pixels(r, smaller), pixels(c, smaller)]
            })
            .collect();
        self.append(&latent[(skipped * grid[1] * grid[2]) as usize * TOKEN..], places, strength)
    }

    /// The masks the tokens have, the stream's own first (1, or 0 for one that is given): a stage's timesteps are
    /// its levels times each.
    pub fn levels(&self) -> Vec<f32> {
        let mut levels = vec![if self.frozen { 0.0 } else { 1.0f32 }];
        for &m in &self.mask {
            if !levels.contains(&m) {
                levels.push(m);
            }
        }
        levels
    }

    /// What each tile of the clip's grid sees, as the makers cut it (`VideoModalityTilingHelper`): its own tokens,
    /// and the appended ones whose span meets the tile's on every axis or that are before the clip; every place
    /// counted from the tile's start.
    pub fn windows(&self, tiles: &Grid) -> Vec<Window> {
        let levels = self.levels();
        let own = self.own();
        let [_, rows, cols] = self.grid.map(|v| v as usize);
        let whole = tiles.tiles().len() == 1;
        tiles
            .tiles()
            .into_iter()
            .map(|tile| {
                let ([f0, r0, c0], [tf, tr, tc]) = (tiles.start(tile).map(|v| v as usize), tiles.tile());
                let mut kept: Vec<usize> =
                    cells([tf, tr, tc]).map(|[f, r, c]| ((f0 + f as usize) * rows + r0 + r as usize) * cols + c0 + c as usize).collect();
                let bounds: [[f32; 2]; 3] = [0, 1, 2].map(|a| {
                    let spans = kept.iter().map(|&t| self.places[t][a]);
                    spans.fold([f32::INFINITY, f32::NEG_INFINITY], |[lo, hi], [s, e]| [lo.min(s), hi.max(e)])
                });
                let meets = |p: &Place| p[0][0] < 0.0 || (0..3).all(|a| p[a][0] < bounds[a][1] && p[a][1] > bounds[a][0]);
                let extra: Vec<u32> = (own..self.len()).filter(|&t| whole || meets(&self.places[t])).map(|t| (t - own) as u32).collect();
                kept.extend(extra.iter().map(|&t| own + t as usize));
                let middle = |t: usize, a: usize| {
                    let ([start, end], origin) = (self.places[t][a], bounds[a][0]);
                    ((start - origin) + (end - origin)) / 2.0 / LARGEST[a]
                };
                Window {
                    places: kept.iter().map(|&t| [0, 1, 2].map(|a| middle(t, a))).collect(),
                    marked: kept.iter().map(|&t| self.marked[t]).collect(),
                    level: kept.iter().map(|&t| levels.iter().position(|&m| m == self.mask[t]).unwrap_or(0) as u32).collect(),
                    extra,
                }
            })
            .collect()
    }

    /// The tokens noised to `level`, by `noise` (a number for each of theirs): from `latent` (the clip's own, and the
    /// appended ones' as far as it goes; from nothing after it), then each token back to its clean latent by what is kept of it (`GaussianNoiser`).
    pub fn noised(&self, latent: Option<&[u8]>, noise: &[u8], level: f32) -> Vec<u8> {
        let zero = [0u8; 2];
        let mut out = Vec::with_capacity(noise.len());
        for (i, n) in noise.as_chunks::<2>().0.iter().enumerate() {
            let at = |bytes: &[u8]| bytes.get(i * 2..i * 2 + 2).map_or(zero, |b| [b[0], b[1]]);
            let x = lerp(number(latent.map_or(zero, at)), number(*n), level);
            let mask = self.mask[i / CHANNELS];
            let x = if mask == 1.0 { x } else { lerp(number(at(&self.clean)), x, mask) };
            out.extend(to_bf16(x).to_le_bytes());
        }
        out
    }

    /// Values mixed with the clean latent by what is kept of each token (`post_process_latent`).
    pub fn held(&self, values: &mut [f32]) {
        self.mixed(values, |v, clean, mask| v * mask + clean * (1.0 - mask))
    }

    /// The same in doubles.
    pub fn held_fine(&self, values: &mut [f64]) {
        self.mixed(values, |v, clean, mask| v * mask as f64 + clean as f64 * (1.0 - mask as f64))
    }

    fn mixed<T: Copy>(&self, values: &mut [T], by: impl Fn(T, f32, f32) -> T) {
        for (t, row) in values.chunks_mut(CHANNELS).enumerate() {
            let mask = self.mask[t];
            if mask == 1.0 {
                continue;
            }
            for (v, clean) in row.iter_mut().zip(self.clean[t * TOKEN..].as_chunks::<2>().0) {
                *v = by(*v, number(*clean), mask);
            }
        }
    }
}

/// What a stage's passes see: the video's tokens and the sound's, and the tiles the video is cut in.
pub struct Scene {
    pub video: Tokens,
    pub sound: Tokens,
    pub tiles: Grid,
    /// What each tile sees, and the first tile that sees the same (a tile further down or across, with nothing
    /// appended: what the card has for one serves the other).
    pub windows: Vec<Window>,
    pub same: Vec<usize>,
}

impl Scene {
    pub fn new(video: Tokens, sound: Tokens, tiles: Grid) -> Result<Scene> {
        ensure!(tiles.shape == video.grid, "the tiles are of a video of {:?}, not {:?}", tiles.shape, video.grid);
        let windows = video.windows(&tiles);
        let same = windows.iter().map(|w| windows.iter().position(|x| x == w).unwrap_or(0)).collect();
        Ok(Scene { video, sound, tiles, windows, same })
    }

    /// A video of `grid` latent frames, rows and columns at `fps` frames a second and a sound of `sound` latent
    /// frames, all to be made, in one tile.
    pub fn whole(grid: [u32; 3], sound: u32, fps: f32) -> Scene {
        Scene::new(Tokens::video(grid, fps), Tokens::sound(sound), Grid::whole(grid)).expect("one tile of the video")
    }

    /// A sound alone.
    pub fn sound(sound: Tokens) -> Scene {
        let nothing = Window { extra: Vec::new(), places: Vec::new(), marked: Vec::new(), level: Vec::new() };
        Scene { video: Tokens::video([0, 1, 1], 1.0), sound, tiles: Grid::whole([1; 3]), windows: vec![nothing], same: vec![0] }
    }

    /// `like` laid out for this scene's sizes and masks.
    pub fn layout(&self, like: Transformer) -> Transformer {
        let [frames, rows, cols] = if self.video.is_empty() { [0; 3] } else { self.tiles.tile() };
        let extra = self.windows.iter().map(|w| w.extra.len()).max().unwrap_or(0) as u32;
        let masks = [&self.video, &self.sound].map(|t| t.levels().len() as u32);
        Transformer { frames, rows, cols, extra, masks, audio: self.sound.grid[0], ..like }
    }
}

/// The cells of a grid, row-major.
fn cells([frames, rows, cols]: [u32; 3]) -> impl Iterator<Item = [u32; 3]> {
    (0..frames).flat_map(move |f| (0..rows).flat_map(move |r| (0..cols).map(move |c| [f, r, c])))
}

/// A latent row's or column's pixels, of a latent `smaller` times smaller than the clip.
fn pixels(i: u32, smaller: u32) -> [f32; 2] {
    [(32 * i * smaller) as f32, (32 * (i + 1) * smaller) as f32]
}

fn number(b: [u8; 2]) -> f32 {
    from_bf16(u16::from_le_bytes(b))
}

/// `torch.lerp` in floats, as it computes it on either side of a half.
fn lerp(from: f32, to: f32, by: f32) -> f32 {
    if by >= 0.5 { to - (to - from) * (1.0 - by) } else { from + by * (to - from) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn latent(tokens: usize, value: f32) -> Vec<u8> {
        std::iter::repeat_n(to_bf16(value).to_le_bytes(), tokens * CHANNELS).flatten().collect()
    }

    #[test]
    fn places_follow_the_causal_fix_and_the_middles_of_spans() {
        let video = &Tokens::video([3, 2, 2], 24.0).windows(&Grid::whole([3, 2, 2]))[0];
        // Frame 0 spans [0, 1/24), frame 1 [1/24, 9/24).
        assert_eq!(video.places[0], [1.0 / 24.0 / 2.0 / 20.0, 16.0 / 2048.0, 16.0 / 2048.0]);
        assert_eq!(video.places[4][0], (1.0 / 24.0 + 9.0 / 24.0) / 2.0 / 20.0);
        assert_eq!(video.places[3][1..], [48.0 / 2048.0, 48.0 / 2048.0]);
        assert_eq!(video.marked.iter().filter(|m| **m).count(), 4);
        // A sound's frame 0 spans [0, 0.01), frame 1 [0.01, 0.05).
        let sound = &Tokens::sound(3).windows(&Grid::whole([3, 1, 1]))[0];
        assert_eq!((sound.places[0][0], sound.places[1][0]), (0.005 / 20.0, 0.03 / 20.0));
    }

    #[test]
    fn a_tile_starts_at_zero_and_only_the_first_frame_is_marked() {
        let tiles = Grid::new([6, 1, 2], [2, 1, 2], [0; 3]).unwrap();
        let windows = Tokens::video([6, 1, 2], 24.0).windows(&tiles);
        assert_eq!(windows.len(), 3);
        // Frames 2 and 3 of the video's latent span 0 to 8 and 8 to 16 of its frames from the tile's start.
        let w = &windows[1];
        assert!((w.places[0][0] - 4.0 / 24.0 / 20.0).abs() < 1e-7 && (w.places[2][0] - 12.0 / 24.0 / 20.0).abs() < 1e-7, "{w:?}");
        assert!(windows[0].marked[..2].iter().all(|m| *m) && !windows[0].marked[2] && w.marked.iter().all(|m| !m));
    }

    #[test]
    fn a_guide_may_be_before_the_clip_and_a_picture_in_place_is_held() {
        let mut t = Tokens::video([2, 1, 2], 24.0);
        t.replace(0, &latent(2, 3.0), 1.0).unwrap();
        t.guide(&latent(2, 5.0), -24, 0.75, 24.0).unwrap();
        assert_eq!((t.len(), t.own(), t.levels()), (6, 4, vec![1.0, 0.0, 0.25]));
        let w = &t.windows(&Grid::whole([2, 1, 2]))[0];
        // A second before the clip's start: the middle of [-24/24, -23/24).
        assert!((w.places[4][0] - (-23.5 / 24.0 / 20.0)).abs() < 1e-7);
        assert_eq!((w.level.clone(), w.extra.clone()), (vec![1, 1, 0, 0, 2, 2], vec![0, 1]));
        // A guide is not the clip's first frame: it is not marked.
        assert_eq!(w.marked, [true, true, false, false, false, false]);
        // Noised whole: the held tokens stay clean, the guide a quarter of the way to the noise, the rest the noise.
        let x = t.noised(None, &latent(6, 1.0), 1.0);
        let at = |token: usize| number([x[token * TOKEN], x[token * TOKEN + 1]]);
        assert_eq!((at(0), at(2), at(4)), (3.0, 1.0, 4.0));
        let mut values = vec![9.0f32; 6 * CHANNELS];
        t.held(&mut values);
        assert_eq!((values[0], values[2 * CHANNELS], values[4 * CHANNELS]), (3.0, 9.0, 6.0));
        assert!(t.replace(1, &latent(4, 0.0), 1.0).is_err());
    }

    #[test]
    fn a_keyframe_to_make_is_one_frame_marked_and_denoised_from_what_it_is_given() {
        let mut t = Tokens::video([3, 1, 1], 24.0);
        t.slots(&[8, 16], 24.0).unwrap();
        let w = &t.windows(&Grid::whole([3, 1, 1]))[0];
        assert_eq!((w.marked.clone(), t.levels()), (vec![true, false, false, true, true], vec![1.0]));
        assert!((w.places[4][0] - 16.5 / 24.0 / 20.0).abs() < 1e-7);
        let x = t.noised(Some(&[latent(3, 0.0), latent(2, 8.0)].concat()), &latent(5, 0.0), 0.25);
        assert_eq!(number([x[4 * TOKEN], x[4 * TOKEN + 1]]), 6.0);
        assert!(t.slots(&[24], 24.0).is_err() && t.slots(&[16, 8], 24.0).is_err());
    }

    #[test]
    fn tiles_keep_the_guides_they_meet_and_those_before_the_clip() {
        let mut t = Tokens::video([4, 1, 1], 24.0);
        t.guide(&latent(1, 0.0), -1, 1.0, 24.0).unwrap();
        t.guide(&latent(1, 0.0), 20, 1.0, 24.0).unwrap();
        // Frames 0 and 1 (0 to 9 of the video's), then 2 and 3 (9 to 25).
        let windows = t.windows(&Grid::new([4, 1, 1], [2, 1, 1], [0; 3]).unwrap());
        assert_eq!(windows.iter().map(|w| w.extra.clone()).collect::<Vec<_>>(), [vec![0], vec![0, 1]]);
    }

    #[test]
    fn a_scene_is_laid_out_for_its_fullest_tile_and_its_masks() {
        let mut video = Tokens::video([4, 2, 2], 24.0);
        video.guide(&latent(4, 0.0), 20, 1.0, 24.0).unwrap();
        let mut sound = Tokens::sound(9);
        (sound.frozen, sound.mask) = (true, vec![0.0; 9]);
        let scene = Scene::new(video, sound, Grid::new([4, 2, 2], [2, 2, 2], [0; 3]).unwrap()).unwrap();
        let laid = scene.layout(Transformer::of(8, 128));
        assert_eq!((laid.frames, laid.extra, laid.masks, laid.audio), (2, 4, [2, 1], 9));
        assert_eq!(scene.sound.levels(), [0.0]);
        // With nothing appended, a tile across sees what the first does; one later in time does not.
        let scene = Scene::new(Tokens::video([4, 1, 4], 24.0), Tokens::sound(1), Grid::new([4, 1, 4], [2, 1, 2], [0; 3]).unwrap()).unwrap();
        assert_eq!(scene.same, [0, 0, 2, 2]);
    }

    #[test]
    fn a_retake_makes_again_the_tokens_whose_time_meets_the_span() {
        // At 24 frames a second, latent frames 0 to 3 span frames 0, 1 to 8, 9 to 16 and 17 to 24.
        let mut t = Tokens::video([4, 1, 1], 24.0);
        t.retake(&latent(4, 2.0), [0.5, 0.7]).unwrap();
        assert_eq!((t.mask.clone(), t.levels()), (vec![0.0, 0.0, 1.0, 0.0], vec![1.0, 0.0]));
        assert_eq!(number([t.clean[0], t.clean[1]]), 2.0);
        t.freeze(&latent(4, 2.0)).unwrap();
        assert_eq!((t.mask.clone(), t.levels()), (vec![0.0; 4], vec![0.0]));
        assert!(t.retake(&latent(3, 2.0), [0.0, 1.0]).is_err());
    }

    #[test]
    fn a_chunk_s_guide_starts_after_what_the_chunk_is_given() {
        let mut whole = Tokens::video([3, 1, 1], 24.0);
        whole.reference(&latent(3, 0.0), [3, 1, 1], 1.0, (1, 1), 24.0).unwrap();
        let mut late = Tokens::video([3, 1, 1], 24.0);
        late.reference_after(2, &latent(3, 0.0), [3, 1, 1], 1.0, (1, 1), 24.0).unwrap();
        assert_eq!((late.len(), late.places[3], late.clean.len()), (4, whole.places[5], 4 * TOKEN));
    }

    #[test]
    fn a_reference_is_at_the_clip_s_places_and_a_smaller_one_spread_over_them() {
        let mut t = Tokens::video([2, 2, 2], 24.0);
        t.reference(&latent(8, 0.0), [2, 2, 2], 1.0, (1, 1), 24.0).unwrap();
        let w = &t.windows(&Grid::whole([2, 2, 2]))[0];
        assert_eq!(w.places[..8], w.places[8..]);
        let mut t = Tokens::video([2, 2, 2], 24.0);
        t.reference(&latent(2, 0.0), [2, 1, 1], 1.0, (2, 1), 24.0).unwrap();
        let w = &t.windows(&Grid::whole([2, 2, 2]))[0];
        assert_eq!(w.places[8][1..], [32.0 / 2048.0, 32.0 / 2048.0]);
    }
}
