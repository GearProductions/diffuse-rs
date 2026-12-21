//! A long clip made in chunks: how its frames are cut, and how the decoded chunks are joined (`ltx-pipelines`'
//! `chunks/layout.py` and `chunks/operators.py`).
//!
//! Each chunk after the first starts inside the one before it: what that one ended with, `carry` frames of video and
//! their sound, is held at the start of its latent, so motion and sound go on from there. Decoded, both chunks have
//! those frames, and one fades into the other over them. A clip that goes on from an existing one is the same with
//! the existing clip's end in the place of a first chunk.

use anyhow::{Result, ensure};

use crate::ltx_pipeline::Stereo;

/// The sound's rate, a second.
const RATE: f64 = 48_000.0;
/// Samples over which one chunk's sound fades into the next (40 ms: longer than what the vocoder makes of an edge).
const SEAM: usize = 1920;

/// One chunk of a clip, in frames of the video.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// The clip's frame its first one is, and how many it has (one more than a multiple of 8).
    pub start: u32,
    pub frames: u32,
    /// Its first frames that are given: the end of what is before it.
    pub before: u32,
    /// Its last frames that the next one starts with.
    pub after: u32,
}

impl Chunk {
    /// The chunk's own frame that the clip's `frame` is, if the chunk is the one that makes it. One outside the clip
    /// of `total` frames goes to the chunk nearest it.
    pub fn local(&self, frame: i32, total: u32) -> Option<i32> {
        let owner = frame.clamp(0, total as i32 - 1) as u32;
        let first = if self.start == 0 { 0 } else { self.start + self.before };
        (first..self.start + self.frames).contains(&owner).then(|| frame - self.start as i32)
    }
}

/// Latent frames that hold `frames` of the video.
pub fn latent_frames(frames: u32) -> u32 {
    if frames == 0 { 0 } else { (frames - 1) / 8 + 1 }
}

/// Latent frames of the sound (25 a second) that go with `frames` of the video, rounded as Python rounds
/// (`AudioLatentShape.from_duration`).
pub fn sound_frames(frames: u32, fps: f32) -> u32 {
    (frames as f64 / fps as f64 * 25.0).round_ties_even() as u32
}

/// A clip of `total` frames cut in chunks of at most `size` (0: whole) that share `carry`; the first starts with
/// `before` frames that are given (0: none).
pub fn chunks(total: u32, size: u32, carry: u32, before: u32) -> Result<Vec<Chunk>> {
    if size == 0 || total <= size {
        return Ok(vec![Chunk { start: 0, frames: total, before, after: 0 }]);
    }
    ensure!(size % 8 == 1, "a chunk's frames are one more than a multiple of 8 (97, 121...): {size} is not");
    ensure!(carry % 8 == 1 && carry >= 17, "the chunks share 17 frames or more, one more than a multiple of 8 (17, 25...): {carry} is not");
    // (One frame at least that no neighbour shares, for the fades not to meet.)
    ensure!(size > 2 * carry && size > before + carry, "a chunk of {size} frames has too few of its own beside the {carry} it shares");
    let (each, shared) = (latent_frames(size), latent_frames(carry));
    let (full, rest) = ((latent_frames(total) - each) / (each - shared), (latent_frames(total) - each) % (each - shared));
    let mut sizes = vec![size; 1 + full as usize];
    if rest > 0 {
        sizes.push((shared + rest - 1) * 8 + 1);
    }
    let last = sizes.len() - 1;
    let mut end = 0;
    Ok(sizes
        .into_iter()
        .enumerate()
        .map(|(i, frames)| {
            let start = if i == 0 { 0 } else { end - carry };
            end = start + frames;
            Chunk { start, frames, before: if i == 0 { before } else { carry }, after: if i == last { 0 } else { carry } }
        })
        .collect())
}

/// The clip as its chunks are decoded, each faded into from the one before.
#[derive(Default)]
pub struct Joined {
    pub frames: Vec<u8>,
    pub sound: Stereo,
}

impl Joined {
    /// Adds a chunk's frames (`frame` bytes each) and its sound at `fps`, the first `before` frames the same as the
    /// clip's last ones: the pictures cross over all of them, the sound over the seam after them, with equal power.
    /// The sound's end is what is lined up with the video's, as a causal decoder's start is not exact.
    pub fn add(&mut self, frames: &[u8], frame: usize, sound: &Stereo, before: usize, fps: f32) -> Result<()> {
        let shared = before * frame;
        ensure!(frames.len().is_multiple_of(frame) && shared < frames.len() && shared <= self.frames.len(), "a chunk longer than what it shares");
        let from = self.frames.len() - shared;
        for (t, (was, new)) in self.frames[from..].chunks_mut(frame).zip(frames.chunks(frame)).enumerate() {
            let share = (t + 1) as f32 / (before + 1) as f32;
            for (a, b) in was.iter_mut().zip(new) {
                *a = (*a as f32 + (*b as f32 - *a as f32) * share).round() as u8;
            }
        }
        self.frames.extend_from_slice(&frames[shared..]);
        let own = (frames.len() - shared) / frame;
        let wanted = (own as f64 / fps as f64 * RATE).round_ties_even() as usize;
        for (all, new) in self.sound.iter_mut().zip(sound) {
            let kept = new.len().min(wanted + SEAM.min(all.len()));
            let seam = kept.saturating_sub(wanted);
            let new = &new[new.len() - kept..];
            let from = all.len() - seam;
            for (i, (a, b)) in all[from..].iter_mut().zip(new).enumerate() {
                let turn = if seam > 1 { i as f32 / (seam - 1) as f32 } else { 0.0 } * std::f32::consts::FRAC_PI_2;
                *a = *a * turn.cos() + b * turn.sin();
            }
            all.extend_from_slice(&new[seam..]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_is_cut_as_the_makers_cut_it() {
        // 97 frames sharing 25: 13 latent frames sharing 4, 9 new ones a chunk.
        assert_eq!(chunks(97, 97, 25, 0).unwrap(), [Chunk { start: 0, frames: 97, before: 0, after: 0 }]);
        let cut = chunks(241, 97, 25, 0).unwrap();
        assert_eq!(
            cut.iter().map(|c| (c.start, c.frames, c.before, c.after)).collect::<Vec<_>>(),
            [(0, 97, 0, 25), (72, 97, 25, 25), (144, 97, 25, 0)]
        );
        let cut = chunks(121, 97, 25, 9).unwrap();
        assert_eq!(cut.iter().map(|c| (c.start, c.frames, c.before, c.after)).collect::<Vec<_>>(), [(0, 97, 9, 25), (72, 49, 25, 0)]);
        assert_eq!(chunks(481, 0, 25, 0).unwrap().len(), 1);
        assert!(chunks(241, 97, 9, 0).is_err() && chunks(241, 97, 49, 0).is_err() && chunks(241, 96, 25, 0).is_err());
    }

    #[test]
    fn a_picture_belongs_to_the_chunk_that_makes_its_frame() {
        let cut = chunks(241, 97, 25, 0).unwrap();
        let of = |frame: i32| cut.iter().map(|c| c.local(frame, 241)).collect::<Vec<_>>();
        assert_eq!(of(0), [Some(0), None, None]);
        assert_eq!(of(96), [Some(96), None, None]);
        assert_eq!(of(97), [None, Some(25), None]);
        assert_eq!(of(-24), [Some(-24), None, None]);
        assert_eq!(of(300), [None, None, Some(156)]);
    }

    #[test]
    fn chunks_fade_into_one_another_and_keep_the_time() {
        let mut clip = Joined::default();
        let tone = |v: f32, n: usize| [vec![v; n], vec![v; n]];
        // 24 frames a second: 2000 samples a frame.
        clip.add(&[100; 17], 1, &tone(0.5, 34_000), 0, 24.0).unwrap();
        clip.add(&[200; 17], 1, &tone(0.5, 34_000), 9, 24.0).unwrap();
        assert_eq!((clip.frames.len(), clip.sound[0].len()), (25, 50_000));
        assert_eq!((clip.frames[7], clip.frames[8], clip.frames[12], clip.frames[17]), (100, 110, 150, 200));
        // (Half and half in the seam's middle, of equal power: 0.5 x the root of 2.)
        assert_eq!((clip.sound[0][32_000], clip.sound[0][40_000]), (0.5, 0.5));
        assert!((clip.sound[1][34_000 - 960] - 0.707).abs() < 0.01);
    }
}
