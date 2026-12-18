//! Tiles of a latent, for sampling and decoding a video (or a picture) larger or longer than one pass of a model
//! holds: the makers' layout and blend (`ltx-core`'s `tiling.py`, `modality_tiling.py`).
//!
//! A tiled sampler keeps one latent and one noise for the whole video and advances it once a step, as untiled; only
//! the model's prediction is made tile by tile, each tile's denoised latent weighted by its blend masks and added up
//! (MultiDiffusion; `ltx-pipelines`' `TiledDiffusionModel`). Neighbouring tiles agree at every step, so no seam forms.
//!
//! The tiles of an axis are all of one size, the first at its start and the last at its end, the ones between spread
//! so that neighbours share at least the overlap asked for (`split_by_size_pinned`): the model sees one size of
//! window, and one plan of it serves every tile. Each tile fades in over what it shares with the one before and out
//! over what it shares with the one after, linearly (`compute_trapezoidal_mask_1d`); in a shared span the two fades
//! add to 1.

use anyhow::{Result, ensure};

/// One tile along one axis: where it starts, its length, and how many of its cells it shares with the tile before it
/// (`left`) and the tile after it (`right`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub len: u32,
    pub left: u32,
    pub right: u32,
}

/// The spans of an axis of `length` cells cut into tiles of `size` sharing at least `overlap` cells
/// (`split_by_size_pinned`): one span of the whole axis when it is no longer than a tile. The tile count grows until
/// neighbours share `overlap`, but never so far that a cell is in three tiles; the overlap is then what the length
/// leaves (more than asked when two tiles cover a length just over one).
pub fn pinned(length: u32, size: u32, overlap: u32) -> Result<Vec<Span>> {
    ensure!(length > 0 && size > 0, "an axis and a tile of at least one cell");
    ensure!(2 * overlap <= size, "an overlap of at most half the tile: {overlap} of {size}");
    if length <= size {
        return Ok(vec![Span { start: 0, len: length, left: 0, right: 0 }]);
    }
    // A tile and the one two after it must not meet.
    let limit = 2.max(1 + (length - size) / size.div_ceil(2));
    let mut count = 2;
    while count < limit && ((count as i64 * size as i64 - length as i64) as f64 / (count - 1) as f64) < overlap as f64 {
        count += 1;
    }
    let (base, rest) = ((length - size) / (count - 1), (length - size) % (count - 1));
    let mut starts = vec![0u32];
    for i in 0..count - 1 {
        starts.push(starts[i as usize] + base + u32::from(i < rest));
    }
    Ok((0..starts.len())
        .map(|i| Span {
            start: starts[i],
            len: size,
            left: if i == 0 { 0 } else { starts[i - 1] + size - starts[i] },
            right: if i + 1 == starts.len() { 0 } else { starts[i] + size - starts[i + 1] },
        })
        .collect())
}

/// A tile's weights along an axis (`compute_trapezoidal_mask_1d`): 1, faded in over its first `left` cells and out
/// over its last `right`, each fade the inner points of a line from 0 to 1 (`left` of `left + 2`). With `from_zero`
/// the fade in starts at 0 itself (`left` points of `left + 1`), for a video's frames, whose first frame of a tile
/// after the first is made from one latent frame alone and must not count.
pub fn trapezoid(len: u32, left: u32, right: u32, from_zero: bool) -> Vec<f32> {
    let (len, left, right) = (len as usize, left.min(len) as usize, right.min(len) as usize);
    let mut mask = vec![1f32; len];
    for (k, m) in mask[..left].iter_mut().enumerate() {
        *m *= if from_zero { k as f32 / left as f32 } else { (k + 1) as f32 / (left + 1) as f32 };
    }
    for (k, m) in mask[len - right..].iter_mut().enumerate() {
        *m *= 1.0 - (k + 1) as f32 / (right + 1) as f32;
    }
    mask
}

/// Tiles over a latent of frames, rows and columns (in that order, row-major, `width` numbers a cell): the spans of
/// each axis, every combination of them a tile.
#[derive(Clone, Debug)]
pub struct Grid {
    pub shape: [u32; 3],
    pub spans: [Vec<Span>; 3],
    /// Each span's weights.
    weights: [Vec<Vec<f32>>; 3],
}

impl Grid {
    /// Tiles of `size` (each axis at most its length) sharing at least `overlap` cells.
    pub fn new(shape: [u32; 3], size: [u32; 3], overlap: [u32; 3]) -> Result<Grid> {
        let spans = [0, 1, 2].map(|a| pinned(shape[a], size[a].min(shape[a]), overlap[a].min(size[a].min(shape[a]) / 2)));
        let [f, r, c] = spans;
        let spans = [f?, r?, c?];
        let weights = [0, 1, 2].map(|a| spans[a].iter().map(|s| trapezoid(s.len, s.left, s.right, false)).collect());
        Ok(Grid { shape, spans, weights })
    }

    /// One tile of the whole latent.
    pub fn whole(shape: [u32; 3]) -> Grid {
        Grid::new(shape, shape, [0; 3]).expect("one tile")
    }

    /// The tiles' size (all are of one).
    pub fn tile(&self) -> [u32; 3] {
        [0, 1, 2].map(|a| self.spans[a][0].len)
    }

    /// Each tile, by its span on each axis: time slowest, as the makers walk them.
    pub fn tiles(&self) -> Vec<[usize; 3]> {
        let mut out = Vec::new();
        for f in 0..self.spans[0].len() {
            for r in 0..self.spans[1].len() {
                for c in 0..self.spans[2].len() {
                    out.push([f, r, c]);
                }
            }
        }
        out
    }

    /// Where a tile starts on each axis.
    pub fn start(&self, tile: [usize; 3]) -> [u32; 3] {
        [0, 1, 2].map(|a| self.spans[a][tile[a]].start)
    }

    /// The cells of a tile out of a latent of `width` bytes a cell, in its own row-major order.
    pub fn gather(&self, latent: &[u8], width: usize, tile: [usize; 3]) -> Vec<u8> {
        let ([f0, r0, c0], [tf, tr, tc]) = (self.start(tile).map(|v| v as usize), self.tile().map(|v| v as usize));
        let (rows, cols) = (self.shape[1] as usize, self.shape[2] as usize);
        let mut out = Vec::with_capacity(tf * tr * tc * width);
        for f in f0..f0 + tf {
            for r in r0..r0 + tr {
                let at = ((f * rows + r) * cols + c0) * width;
                out.extend_from_slice(&latent[at..at + tc * width]);
            }
        }
        out
    }

    /// Adds a tile's values (`width` numbers a cell, in its own order), weighted by its blend masks, to `sum`, the
    /// whole latent's.
    pub fn add(&self, sum: &mut [f32], width: usize, tile: [usize; 3], values: &[f32]) {
        let ([f0, r0, c0], [tf, tr, tc]) = (self.start(tile).map(|v| v as usize), self.tile().map(|v| v as usize));
        let (rows, cols) = (self.shape[1] as usize, self.shape[2] as usize);
        let [wf, wr, wc] = [0, 1, 2].map(|a| &self.weights[a][tile[a]]);
        for f in 0..tf {
            for r in 0..tr {
                let w = wf[f] * wr[r];
                for c in 0..tc {
                    let (weight, at, from) = (w * wc[c], (((f0 + f) * rows + r0 + r) * cols + c0 + c) * width, ((f * tr + r) * tc + c) * width);
                    for (s, v) in sum[at..at + width].iter_mut().zip(&values[from..from + width]) {
                        *s += weight * v;
                    }
                }
            }
        }
    }

    /// The tiles' weights added up at each cell of each axis: 1 everywhere, as the makers' masks are made to be.
    pub fn sums(&self) -> [Vec<f32>; 3] {
        [0, 1, 2].map(|a| {
            let mut s = vec![0f32; self.shape[a] as usize];
            for (span, w) in self.spans[a].iter().zip(&self.weights[a]) {
                for (k, v) in w.iter().enumerate() {
                    s[span.start as usize + k] += v;
                }
            }
            s
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_tiles_are_the_makers() {
        // `split_by_size_pinned`'s own example: 33 cells in tiles of 32, two tiles sharing 31.
        let s = pinned(33, 32, 4).unwrap();
        assert_eq!(s, vec![Span { start: 0, len: 32, left: 0, right: 31 }, Span { start: 1, len: 32, left: 31, right: 0 }]);
        // 48 in 24 sharing 12: three tiles, 12 apart.
        let s = pinned(48, 24, 12).unwrap();
        assert_eq!(s.iter().map(|s| s.start).collect::<Vec<_>>(), vec![0, 12, 24]);
        assert!(s.iter().skip(1).all(|s| s.left == 12));
        // An axis no longer than a tile is one tile of its length.
        assert_eq!(pinned(7, 9, 2).unwrap(), vec![Span { start: 0, len: 7, left: 0, right: 0 }]);
        // The remainder goes to the leading gaps: 50 in 16 sharing 4 (limit 5 tiles): 4 tiles, gaps 12, 11, 11.
        let s = pinned(50, 16, 4).unwrap();
        assert_eq!(s.iter().map(|s| s.start).collect::<Vec<_>>(), vec![0, 12, 23, 34]);
        assert_eq!(s.last().unwrap().start + 16, 50);
        assert!(pinned(50, 16, 9).is_err());
    }

    #[test]
    fn masks_add_to_one_and_ramp_as_the_makers() {
        // `compute_trapezoidal_mask_1d(6, 2, 3)`: 1/3, 2/3, then 1, then 3/4, 1/2, 1/4.
        let m = trapezoid(6, 2, 3, false);
        let want = [1.0 / 3.0, 2.0 / 3.0, 1.0, 0.75, 0.5, 0.25];
        assert!(m.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-6), "{m:?}");
        // From zero: `left` points of a line of `left + 1`.
        let m = trapezoid(5, 4, 0, true);
        assert!(m.iter().zip([0.0, 0.25, 0.5, 0.75, 1.0]).all(|(a, b)| (a - b).abs() < 1e-6), "{m:?}");
        let g = Grid::new([7, 16, 50], [5, 12, 16], [2, 4, 4]).unwrap();
        for s in g.sums() {
            assert!(s.iter().all(|v| (v - 1.0).abs() < 1e-6), "{s:?}");
        }
    }

    #[test]
    fn one_tile_gathers_and_adds_back_the_latent() {
        let g = Grid::whole([2, 3, 4]);
        let latent: Vec<u8> = (0..2 * 3 * 4 * 2).map(|v| v as u8).collect();
        assert_eq!(g.tiles(), vec![[0, 0, 0]]);
        assert_eq!(g.gather(&latent, 2, [0, 0, 0]), latent);
        let tiled = Grid::new([2, 4, 6], [2, 2, 4], [0, 0, 2]).unwrap();
        let latent: Vec<u8> = (0..2 * 4 * 6).map(|v| v as u8).collect();
        let mut sum = vec![0f32; latent.len()];
        for t in tiled.tiles() {
            let values: Vec<f32> = tiled.gather(&latent, 1, t).iter().map(|&v| v as f32).collect();
            tiled.add(&mut sum, 1, t, &values);
        }
        assert!(sum.iter().zip(&latent).all(|(s, &v)| (s - v as f32).abs() < 1e-4), "{sum:?}");
    }
}
