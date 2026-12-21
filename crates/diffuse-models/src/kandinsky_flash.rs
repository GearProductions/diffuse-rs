//! Kandinsky ImageSR 2.0 Flash (kandinskylab/Kandinsky-ImageSR-2.0-Flash, `kandinsky_image_sr` 1.2.0's `fast.py`): the
//! 4B upscaler (`kandinsky_sr`) made smaller, from a picture to a larger or a corrected one.
//!
//! The same step at the same baked timesteps, by 47 blocks whose attentions have 2 to 20 heads and whose MLPs are 1280
//! to 8960 wide, with one layer more (`bridge`) before the 36th. A token sees the 31 x 31 tokens about it and no
//! others, so the transformer runs once over the whole picture instead of over tiles that overlap; only the autoencoder
//! still goes by tiles of up to 1024 x 1024 pixels. The result's low frequencies are then put back to those of the
//! picture enlarged by bicubic interpolation. The stream of tokens is kept in floats, as the reference keeps it.

use crate::flux2::{self, SingleBlock, from_bf16, to_bf16};
use crate::flux2_vae::{self, Decoder, Encoder};
use crate::kandinsky_sr::{KandinskySr, OutModulation, bicubic, window};
use crate::kandinsky_sr_pipeline::{Parts, Upscaled, planar};
use crate::klein::{Held, Loading};
use crate::load;
use crate::zimage::ZImage;
use anyhow::{Context, Result, bail, ensure};
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::image::Packed;
use diffuse_spirv::nearby::Nearby;
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Copy, GateAdd, Norm, QkRope, Side};
use diffuse_vk::Gpu;
use diffuse_weights::WeightFile;
use std::time::{Duration, Instant};

const BF: Elem = Elem::Bf16;
const F32: Elem = Elem::F32;

/// The transformer over a picture of `down` x `across` tokens, at one of the baked timesteps.
#[derive(Clone, Copy, Debug)]
pub struct Flash {
    /// The timestep's place in `KandinskySr::TIMESTEPS`.
    pub step: usize,
    /// The softmax's shift (`SingleBlock::shift`): the scores are bounded by the learnt scales.
    pub shift: f32,
    /// Tokens of the picture: 16 x 16 pixels each.
    pub down: u32,
    pub across: u32,
}

impl Flash {
    /// Each block's heads and its MLP's width (`flash_layout`).
    #[rustfmt::skip]
    pub const LAYOUT: [(u32, u32); 47] = [
        (12, 1280), (12, 1280), (10, 1280), (12, 1280), (10, 2560), (16, 2560), (16, 3840), (20, 5120),
        (20, 5120), (18, 5120), (20, 5120), (20, 5120), (18, 6400), (20, 5120), (20, 6400), (20, 7680),
        (20, 8960), (20, 7680), (20, 7680), (20, 7680), (20, 7680), (20, 8960), (20, 8960), (20, 8960),
        (20, 8960), (18, 7680), (20, 7680), (20, 7680), (12, 8960), (18, 7680), (18, 7680), (20, 7680),
        (12, 6400), (10, 3840), (8, 2560), (4, 1280), (6, 1280), (4, 1280), (6, 1280), (8, 1280),
        (4, 1280), (2, 1280), (2, 1280), (4, 1280), (2, 1280), (4, 1280), (4, 1280),
    ];
    /// The block that `bridge` comes before.
    pub const BRIDGE: usize = 35;
    /// Tokens of a window's side.
    pub const WINDOW: u32 = 31;
    /// Tokens the MLPs take at a time: what they write in between is the largest thing on the card otherwise. And the
    /// sums, whose tokens are workgroups along y, of which a card takes 65 535.
    pub const ROWS: u32 = 32768;
    /// The least side of a picture, in pixels: a window of tokens.
    pub const LEAST: u32 = Self::WINDOW * 16;

    fn attention(&self, heads: u32) -> Nearby {
        let inner = heads * KandinskySr::DIM;
        Nearby {
            heads,
            dim: KandinskySr::DIM,
            down: self.down,
            across: self.across,
            window: Self::WINDOW,
            cells: 2,
            elem: BF,
            scale: 1.0 / (KandinskySr::DIM as f32).sqrt(),
            shift: self.shift,
            stride: 3 * inner,
            q_at: 0,
            k_at: inner,
            v_at: 2 * inner,
            out_stride: inner,
            threads: 256,
            narrow: 32,
        }
    }

    /// The rows of tokens held (`Nearby::tokens`), and the token of the picture each is.
    pub fn tokens(&self) -> u32 {
        self.attention(1).tokens()
    }
    pub fn order(&self) -> Vec<Option<(u32, u32)>> {
        self.attention(1).order()
    }

    /// The plan. Given before a run: `latents` (a row of 64 numbers a token, in `order`, as `ZImage::pack` makes a
    /// token's), `turns` (each token's 64 pairs of cos and sin, floats), `last` (`OutModulation::last`) and `nothing` (2560
    /// floats, zeros: what the second sum of a block adds). The result is `prediction`, rows in the same order, as `KandinskySr::plan`'s.
    pub fn plan(&self) -> Plan {
        let (w, dim, tokens) = (KandinskySr::WIDTH, KandinskySr::DIM, self.tokens());
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let narrow = Tiling::workgroup(128, 128, 64, 64);
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;
        assert!(self.step < KandinskySr::TIMESTEPS.len(), "a baked timestep");
        let (most_heads, most_hidden) = Self::LAYOUT.iter().fold((0, 0), |(h, m), (heads, hidden)| (h.max(*heads), m.max(*hidden)));

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(tokens, KandinskySr::LATENT), Kind::Input);
        let turns = p.buffer("turns", tokens as u64 * dim as u64 * 4, Kind::Input);
        let last = p.buffer("last", rows_of(1, 2 * w), Kind::Input);
        let nothing = p.buffer("nothing", w as u64 * 4, Kind::Input);
        let stream = ["stream.a", "stream.b"].map(|name| p.buffer(name, 2 * rows_of(tokens, w), Kind::Scratch));
        let qkv = p.buffer("qkv", rows_of(tokens, 3 * most_heads * dim), Kind::Scratch);
        let normed = p.buffer("normed", rows_of(tokens, w), Kind::Scratch);
        let attended = p.buffer("attended", rows_of(tokens, most_heads * dim), Kind::Scratch);
        let projected = p.buffer("projected", rows_of(tokens, w), Kind::Scratch);
        let hidden = p.buffer("hidden", rows_of(tokens.min(Self::ROWS), most_hidden), Kind::Scratch);
        let prediction = p.buffer("prediction", rows_of(tokens, KandinskySr::LATENT), Kind::Output);
        let (mut x, mut y) = (stream[0], stream[1]);

        // The patches into the stream's width (a layer's result: bf16, then floats).
        let g = Gemm { bias: true, ..Gemm::new(tokens, w, KandinskySr::LATENT, BF, tile) };
        let (weights, bias) = (
            p.buffer("visual_embeddings.in_layer.weight", rows_of(w, KandinskySr::LATENT), Kind::Weight),
            p.buffer("visual_embeddings.in_layer.bias", rows_of(1, w), Kind::Weight),
        );
        p.call("image in", g.kernel(), g.groups(), &[(latents, 0), (weights, 0), (normed, 0), (bias, 0)], flops(&g));
        // (The rows of a part: how many, and where they start in bf16.)
        let parts = || (0..tokens).step_by(Self::ROWS as usize).map(|first| ((tokens - first).min(Self::ROWS), rows_of(first, w)));
        for (rows, at) in parts() {
            let widened = Copy { tokens: rows, width: w, elem: F32 };
            p.call("image in, as floats", widened.kernel_of(BF), widened.groups(), &[(normed, at), (x, 2 * at)], 0.0);
        }

        let (mods_at, bias_at) = (self.step as u64 * KandinskySr::MODULATION_ROW, self.step as u64 * KandinskySr::BIAS_ROW);
        for (n, (heads, wide)) in Self::LAYOUT.into_iter().enumerate() {
            let name = format!("visual_transformer_blocks.{n}");
            let of = |part: &str| format!("{name}.{part}");
            if n == Self::BRIDGE {
                for (rows, at) in parts() {
                    let rounded = Copy { tokens: rows, width: w, elem: BF };
                    p.call("bridge: the stream, rounded", rounded.kernel_of(F32), rounded.groups(), &[(x, 2 * at), (normed, at)], 0.0);
                }
                let (weights, bias) =
                    (p.buffer("bridge.weight", rows_of(w, w), Kind::Weight), p.buffer("bridge_bias", 2 * rows_of(1, w), Kind::Weight));
                let g = Gemm { bias: true, plus: Some(Plus::Start), out: F32, ..Gemm::new(tokens, w, w, BF, tile) };
                p.call("bridge", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (y, 0), (x, 0), (bias, 0)], flops(&g));
                (x, y) = (y, x);
            }
            let times = KandinskySr::TIMESTEPS.len() as u64;
            let mods = p.buffer(&of("visual_modulation_table"), times * KandinskySr::MODULATION_ROW, Kind::Weight);
            let baked = p.buffer(&of("xattn_bias_table"), times * KandinskySr::BIAS_ROW, Kind::Weight);
            let inner = heads * dim;

            // Attention, as the 4B model's but to the tokens nearby.
            let norm = Norm { tokens, width: w, elem: BF, mods: BF, shift_at: 0, scale_at: w, eps: KandinskySr::EPS };
            p.call(format!("{name}: norm"), norm.kernel_of(F32), norm.groups(), &[(x, 0), (mods, mods_at), (normed, 0)], 0.0);
            let (weights, bias) = (
                p.buffer(&of("self_attention.qkv.weight"), rows_of(3 * inner, w), Kind::Weight),
                p.buffer(&of("self_attention.qkv.bias"), rows_of(1, 3 * inner), Kind::Weight),
            );
            let g = Gemm { bias: true, ..Gemm::new(tokens, 3 * inner, w, BF, tile) };
            p.call(format!("{name}: queries, keys, values"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv, 0), (bias, 0)], flops(&g));
            let qk = QkRope {
                tokens,
                heads,
                dim,
                stride: 3 * inner,
                q_at: 0,
                k_at: inner,
                elem: BF,
                scales: F32,
                eps: KandinskySr::QK_EPS,
                halves: false,
                side: Side::Both,
                turned: dim,
                norm: true,
                position: false,
                codes: false,
            };
            let scales = ["query", "key"].map(|side| p.buffer(&of(&format!("self_attention.{side}_norm.weight")), dim as u64 * 4, Kind::Weight));
            let binds = [(qkv, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
            p.call(format!("{name}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
            let nearby = self.attention(heads);
            let scores = 4.0 * tokens as f64 * (Self::WINDOW * Self::WINDOW) as f64 * inner as f64;
            p.call(format!("{name}: attention"), nearby.kernel(), nearby.groups(), &[(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)], scores);
            let (weights, bias) = (
                p.buffer(&of("self_attention.out_layer.weight"), rows_of(w, inner), Kind::Weight),
                p.buffer(&of("self_attention.out_layer.bias"), rows_of(1, w), Kind::Weight),
            );
            let g = Gemm { bias: true, ..Gemm::new(tokens, w, inner, BF, tile) };
            let binds = [(attended, 0), (weights, 0), (projected, 0), (bias, 0)];
            p.call(format!("{name}: attention's layer"), g.kernel(), g.groups(), &binds, flops(&g));
            for (rows, at) in parts() {
                let closing = GateAdd { tokens: rows, width: w, elem: F32, gates: BF, gate_at: 2 * w };
                let binds = [(x, 2 * at), (projected, at), (mods, mods_at), (baked, bias_at), (y, 2 * at)];
                p.call(format!("{name}: gate, sum and the prompt's vector"), closing.kernel_of(BF), closing.groups(), &binds, 0.0);
            }

            // The MLP, so many tokens at a time.
            let norm = Norm { shift_at: 3 * w, scale_at: 4 * w, ..norm };
            p.call(format!("{name}: second norm"), norm.kernel_of(F32), norm.groups(), &[(y, 0), (mods, mods_at), (normed, 0)], 0.0);
            let (up, down) = (
                p.buffer(&of("feed_forward.in_layer.weight"), rows_of(wide, w), Kind::Weight),
                p.buffer(&of("feed_forward.out_layer.weight"), rows_of(w, wide), Kind::Weight),
            );
            for (rows, at) in parts() {
                let g = Gemm { gelu: true, ..Gemm::new(rows, wide, w, BF, tile) };
                p.call(format!("{name}: the MLP"), g.kernel(), g.groups(), &[(normed, at), (up, 0), (hidden, 0)], flops(&g));
                let g = Gemm::new(rows, w, wide, BF, tile);
                p.call(format!("{name}: second layer"), g.kernel(), g.groups(), &[(hidden, 0), (down, 0), (projected, at)], flops(&g));
                let closing = GateAdd { tokens: rows, width: w, elem: F32, gates: BF, gate_at: 5 * w };
                let binds = [(y, 2 * at), (projected, at), (mods, mods_at), (nothing, 0), (x, 2 * at)];
                p.call(format!("{name}: gate and sum"), closing.kernel_of(BF), closing.groups(), &binds, 0.0);
            }
        }

        // The last layer: the norm with its own shift and scale, then to the patches.
        let norm = Norm { tokens, width: w, elem: BF, mods: BF, shift_at: 0, scale_at: w, eps: KandinskySr::EPS };
        p.call("last norm", norm.kernel_of(F32), norm.groups(), &[(x, 0), (last, 0), (normed, 0)], 0.0);
        let g = Gemm { bias: true, ..Gemm::new(tokens, KandinskySr::LATENT, w, BF, narrow) };
        let (weights, bias) = (
            p.buffer("out_layer.out_layer.weight", rows_of(KandinskySr::LATENT, w), Kind::Weight),
            p.buffer("out_layer.out_layer.bias", rows_of(1, KandinskySr::LATENT), Kind::Weight),
        );
        p.call("last layer", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (prediction, 0), (bias, 0)], flops(&g));
        p
    }

    /// The `turns` buffer.
    pub fn turns(&self) -> Vec<f32> {
        let places: Vec<[f32; 4]> =
            self.order().iter().map(|token| token.map_or([0.0; 4], |(row, column)| [0.0, row as f32, column as f32, 0.0])).collect();
        flux2::turns(&places, KandinskySr::AXES, KandinskySr::THETA)
    }

    /// Latents (16 channels of `2 down` x `2 across`, channel by channel) as the plan's `latents`; rows past the
    /// picture's edges are zeros.
    pub fn given(&self, latents: &[f32]) -> Vec<u8> {
        let rows = ZImage::pack(latents, 2 * self.down, 2 * self.across);
        let wide = KandinskySr::LATENT as usize;
        let mut bytes = Vec::with_capacity(self.tokens() as usize * wide * 2);
        for token in self.order() {
            match token {
                Some((y, x)) => {
                    let at = (y * self.across + x) as usize * wide;
                    bytes.extend(rows[at..at + wide].iter().flat_map(|v| to_bf16(*v).to_le_bytes()));
                }
                None => bytes.resize(bytes.len() + 2 * wide, 0),
            }
        }
        bytes
    }

    /// The plan's `prediction` as latents, channel by channel.
    pub fn read(&self, prediction: &[u8]) -> Vec<f32> {
        let (c, wide, across) = (KandinskySr::CHANNELS as usize, KandinskySr::LATENT as usize, 2 * self.across as usize);
        let plane = 4 * (self.down * self.across) as usize;
        let mut latents = vec![0f32; c * plane];
        for (token, row) in self.order().iter().zip(prediction.chunks_exact(2 * wide)) {
            let Some((y, x)) = token else { continue };
            for (i, v) in row.as_chunks::<2>().0.iter().enumerate() {
                let (y, x) = (2 * *y as usize + i % 4 / 2, 2 * *x as usize + i % 2);
                latents[i / 4 * plane + y * across + x] = from_bf16(u16::from_le_bytes(*v));
            }
        }
        latents
    }
}

/// How a side of `n` pixels (a multiple of 16) is cut for the autoencoder: where the tiles start, and their length, at
/// most `side` (`vae_grid`: tiles as small as cover the side with a quarter of the largest shared).
pub fn grid(n: u32, side: u32) -> (Vec<u32>, u32) {
    if n <= side {
        return (vec![0], n);
    }
    let (n, side) = (n as f64, side as f64);
    let count = 1.0 + ((n - side) / (side * (1.0 - KandinskySr::OVERLAP))).ceil();
    let length = side.min(((n + (count - 1.0) * side * KandinskySr::OVERLAP) / count / 16.0).ceil() * 16.0);
    let starts = (0..count as u32).map(|i| ((i as f64 * (n - length) / (count - 1.0) / 16.0).round_ties_even() * 16.0) as u32).collect();
    (starts, length as u32)
}

/// Runs `f(row, line)` for every `width` numbers of `all`, over the machine's cores.
fn by_rows<T: Send>(all: &mut [T], width: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = (all.len() / width).div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (chunk, part) in all.chunks_mut(per * width).enumerate() {
            let f = &f;
            s.spawn(move || part.chunks_mut(width).enumerate().for_each(|(r, line)| f(chunk * per + r, line)));
        }
    });
}

/// The tiles along one side of the result (where they start in it, and their length), their windows, and what the
/// windows add up to at each place.
struct Along {
    starts: Vec<u32>,
    length: u32,
    windows: Vec<Vec<f32>>,
    sums: Vec<f32>,
}

impl Along {
    fn new(starts: &[u32], length: u32, n: u32) -> Along {
        let windows: Vec<Vec<f32>> = (0..starts.len()).map(|i| window(length, i == 0, i + 1 == starts.len())).collect();
        let mut sums = vec![0f32; n as usize];
        for (start, window) in starts.iter().zip(&windows) {
            sums[*start as usize..].iter_mut().zip(window).for_each(|(s, w)| *s += w);
        }
        Along { starts: starts.to_vec(), length, windows, sums }
    }
}

/// Planes made of tiles, each added by its windows.
struct Blend<'s> {
    down: &'s Along,
    across: &'s Along,
    all: Vec<f32>,
}

impl<'s> Blend<'s> {
    fn new(planes: usize, down: &'s Along, across: &'s Along) -> Blend<'s> {
        Blend { down, across, all: vec![0f32; planes * down.sums.len() * across.sums.len()] }
    }

    /// Adds the tile of row `r` and column `c`: its planes one after the other.
    fn add(&mut self, (r, c): (usize, usize), part: &[f32]) {
        let (down, across) = (self.down, self.across);
        let (h, w, th, tw) = (down.sums.len(), across.sums.len(), down.length as usize, across.length as usize);
        let (top, left) = (down.starts[r] as usize, across.starts[c] as usize);
        by_rows(&mut self.all, w, |row, line| {
            let (plane, y) = (row / h, row % h);
            if (top..top + th).contains(&y) {
                let by = down.windows[r][y - top] / down.sums[y].max(1e-8);
                let from = &part[(plane * th + y - top) * tw..][..tw];
                for (((out, v), w), sum) in line[left..left + tw].iter_mut().zip(from).zip(&across.windows[c]).zip(&across.sums[left..]) {
                    *out += v * by * (w / sum.max(1e-8));
                }
            }
        });
    }
}

/// Tiles blended on a thread of their own while the card makes the next one: `work` hands over each tile's bytes with its
/// row and column, `planes_of` makes its planes of them.
fn blended<T>(
    mut into: Blend,
    planes_of: impl Fn(&[u8]) -> Vec<f32> + Send,
    work: impl FnOnce(&dyn Fn((usize, usize), Vec<u8>)) -> Result<T>,
) -> Result<(Vec<f32>, T)> {
    std::thread::scope(|scope| {
        let (hand, tiles) = std::sync::mpsc::sync_channel::<((usize, usize), Vec<u8>)>(1);
        let blending = scope.spawn(move || {
            tiles.iter().for_each(|(at, bytes)| into.add(at, &planes_of(&bytes)));
            into.all
        });
        // (A blender that is gone has panicked: joining it says so.)
        let done = work(&|at, bytes| drop(hand.send((at, bytes))));
        drop(hand);
        let all = blending.join().map_err(|_| anyhow::anyhow!("blending the tiles failed"))?;
        Ok((all, done?))
    })
}

/// `made` with `like`'s low frequencies in place of its own: their difference passed through five levels of the
/// undecimated binomial filter (1 2 1, taken 1, 2, 4, 8 and 16 pixels apart, the edges repeated) and added; cut to 0
/// to 1 (`wavelet`). Three planes each.
pub fn low_frequencies_of(made: &[f32], like: &[f32], height: usize, width: usize) -> Vec<f32> {
    let mut delta = vec![0f32; made.len()];
    by_rows(&mut delta, width, |r, line| {
        let at = r * width..(r + 1) * width;
        line.iter_mut().zip(&like[at.clone()]).zip(&made[at]).for_each(|((d, l), m)| *d = l - m);
    });
    let mut across = vec![0f32; made.len()];
    for apart in [1usize, 2, 4, 8, 16] {
        by_rows(&mut across, width, |r, line| {
            let from = &delta[r * width..(r + 1) * width];
            for (x, out) in line.iter_mut().enumerate() {
                *out = 0.5 * from[x] + 0.25 * (from[x.saturating_sub(apart)] + from[(x + apart).min(width - 1)]);
            }
        });
        by_rows(&mut delta, width, |r, line| {
            let (plane, y) = (r / height * height, r % height);
            let row = |y: usize| &across[(plane + y) * width..][..width];
            let (above, here, below) = (row(y.saturating_sub(apart)), row(y), row((y + apart).min(height - 1)));
            for (((out, a), h), b) in line.iter_mut().zip(above).zip(here).zip(below) {
                *out = 0.5 * h + 0.25 * (a + b);
            }
        });
    }
    by_rows(&mut delta, width, |r, line| {
        line.iter_mut().zip(&made[r * width..]).for_each(|(d, m)| *d = (*d + m).clamp(0.0, 1.0));
    });
    delta
}

/// The three models on the card, laid out for one timestep and one size of result.
pub struct Upscaler<'a> {
    encoder: Held<'a>,
    transformer: Held<'a>,
    decoder: Held<'a>,
    flash: Flash,
    /// The result's height and width, and those with its last row and column repeated: to multiples of 16, a window of
    /// tokens at least.
    size: [u32; 2],
    padded: [u32; 2],
    grids: [(Vec<u32>, u32); 2],
    t: f32,
    pub loading: Loading,
    /// Bytes on the card: the weights, and what a picture writes.
    pub weights: u64,
    pub written: u64,
    /// The operations of the transformer, for a rate.
    pub flops: f64,
    /// The bound the learnt scales put on the attentions' scores.
    pub bound: f32,
}

impl<'a> Upscaler<'a> {
    /// The most pixels of a result: a buffer of the transformer's is under 4 GB up to here.
    pub const MOST: u64 = 8192 * 8192;

    /// From the transformer's file and the autoencoder's, for the timestep `t` (`KandinskySr::creativity`) and a result
    /// of `width` x `height` pixels.
    pub fn load(gpu: &'a Gpu, file: &WeightFile, vae: &WeightFile, t: f32, (width, height): (u32, u32), threads: usize) -> Result<Self> {
        let start = Instant::now();
        let Some(step) = KandinskySr::step_of(t) else {
            bail!("the model is baked for the timesteps {:?}, not {t}", KandinskySr::TIMESTEPS);
        };
        ensure!(file.get("bridge.weight").is_some(), "{} is not Kandinsky ImageSR 2.0 Flash's transformer", file.path().display());
        ensure!(
            width > 0 && height > 0 && width as u64 * height as u64 <= Self::MOST,
            "Flash makes pictures of up to 8192 x 8192 pixels, not {width} x {height} (the 4B model has no such limit)"
        );
        let raw =
            |name: &str| -> Result<&[u8]> { file.get(name).map(|_| file.bytes(name)).with_context(|| format!("the transformer has no {name}"))? };
        let floats = |name: &str| -> Result<Vec<f32>> { Ok(raw(name)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()) };
        let mut bound = 0f32;
        for n in 0..Flash::LAYOUT.len() {
            let of = |part: &str| format!("visual_transformer_blocks.{n}.self_attention.{part}_norm.weight");
            bound = bound.max(SingleBlock::klein(128, false).score_bound(&floats(&of("query"))?, &floats(&of("key"))?));
        }
        let shift = SingleBlock::shift(bound).with_context(|| format!("the attentions' scores go to {bound}, past what this softmax takes"))?;
        let padded = [height, width].map(|n| n.next_multiple_of(16).max(Flash::LEAST));
        let flash = Flash { step, shift, down: padded[0] / 16, across: padded[1] / 16 };
        let grids = padded.map(|n| grid(n, KandinskySr::TILE));
        let (encoder, decoder) = (Encoder::flux1(grids[0].1, grids[1].1), Decoder::flux1(grids[0].1 / 16, grids[1].1 / 16));
        let mut plans = [encoder.plan(), flash.plan(), decoder.plan()];
        // (Of a decoded pixel's 16 numbers three count: they are packed on the card before they are read.)
        let packed = Packed { image: decoder.picture(), held: Decoder::HELD, kept: 3, elem: BF };
        let picture = plans[2].find("picture").context("the decoder makes a picture")?;
        let to = plans[2].buffer("packed", packed.bytes(), Kind::Output);
        plans[2].call("the picture, packed", packed.kernel(), packed.groups(), &[(picture, 0), (to, 0)], 0.0);
        let flops = plans[1].flops();
        let weights = plans.iter().map(|p| p.bytes(Kind::Weight)).sum();
        let written = plans.iter().map(|p| p.bytes(Kind::Scratch) + p.bytes(Kind::Output)).sum();
        let [e, m, d] = plans;
        let (encoder, transformer, decoder) = (Held::new(gpu, e)?, Held::new(gpu, m)?, Held::new(gpu, d)?);
        let mut took = load::weights(gpu, &transformer, file, threads)?.took;
        took += flux2_vae::weights(gpu, &encoder, vae)?;
        took += flux2_vae::weights(gpu, &decoder, vae)?;
        // The pipeline decodes `latents / scale`, without the shift FLUX.1's config also gives.
        let affine = &decoder.plan.buffers[decoder.plan.find(Decoder::FLUX1_LATENTS).context("FLUX.1's decoder scales its latents")?];
        let numbers = (affine.bytes / 8) as usize;
        let scales = std::iter::repeat_n(1.0f32, numbers).chain(std::iter::repeat_n(0.0, numbers));
        gpu.fill(&decoder, Decoder::FLUX1_LATENTS, &scales.flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let out =
            OutModulation::new(raw("out_layer.modulation.out_layer.weight")?, raw("out_layer.modulation.out_layer.bias")?, raw("time_embed_table")?);
        gpu.fill(&transformer, "last", &out.last(step))?;
        gpu.fill(&transformer, "nothing", &vec![0; 4 * KandinskySr::WIDTH as usize])?;
        gpu.fill(&transformer, "turns", &flash.turns().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let compiling = encoder.compiling + transformer.compiling + decoder.compiling;
        let loading = Loading { ready: start.elapsed(), compiling, weights: took };
        let size = [height, width];
        Ok(Upscaler { encoder, transformer, decoder, flash, size, padded, grids, t, loading, weights, written, flops, bound })
    }

    /// The height and width of what the models are given: the result's, its last row and column repeated.
    pub fn padded(&self) -> [u32; 2] {
        self.padded
    }

    /// The transformer's plan on the card: to time its runs.
    pub fn transformer(&self) -> &diffuse_vk::Loaded {
        &self.transformer
    }

    /// The latents of a picture of the padded size (three planes, 0 to 1), times the scale: 16 channels at an eighth of
    /// its sides.
    pub fn encode(&self, planes: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let [h, w] = self.padded;
        let [(tops, th), (lefts, tw)] = &self.grids;
        let (gpu, layout) = (self.encoder.gpu, Encoder::flux1(*th, *tw));
        let [down, across] = [(tops, th, h), (lefts, tw, w)].map(|(starts, length, n)| {
            let starts: Vec<u32> = starts.iter().map(|s| s / 8).collect();
            Along::new(&starts, length / 8, n / 8)
        });
        let tile = |i: usize| (i / lefts.len(), i % lefts.len());
        let latents = Blend::new(KandinskySr::CHANNELS as usize, &down, &across);
        let (mut latents, took) = blended(
            latents,
            |bytes| layout.mean(bytes),
            |hand| {
                let mut took = Duration::ZERO;
                gpu.refill(
                    self.encoder.buffer("picture")?,
                    tops.len() * lefts.len(),
                    |i, bytes| {
                        let (r, c) = tile(i);
                        pixels(&layout, planes, (h, w), (tops[r], lefts[c]), bytes);
                        Ok(())
                    },
                    |i| {
                        took += gpu.run_plan(&self.encoder, 0..self.encoder.plan.calls.len(), 1)?;
                        hand(tile(i), gpu.read(&self.encoder, "latents")?);
                        Ok(())
                    },
                )?;
                Ok(took)
            },
        )?;
        latents.iter_mut().for_each(|v| *v *= KandinskySr::SCALE);
        Ok((latents, took))
    }

    /// The transformer's velocity for the picture's latents, laid out as they are.
    pub fn predict(&self, latents: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let gpu = self.transformer.gpu;
        gpu.fill(&self.transformer, "latents", &self.flash.given(latents))?;
        let took = gpu.run_plan(&self.transformer, 0..self.transformer.plan.calls.len(), 1)?;
        Ok((self.flash.read(&gpu.read(&self.transformer, "prediction")?), took))
    }

    /// The picture of corrected latents: three planes of the padded size, 0 to 1.
    pub fn decode(&self, latents: &[f32]) -> Result<(Vec<f32>, Duration)> {
        let [h, w] = self.padded;
        let [(tops, th), (lefts, tw)] = &self.grids;
        let (gpu, layout) = (self.decoder.gpu, Decoder::flux1(th / 16, tw / 16));
        let (down, across) = (Along::new(tops, *th, h), Along::new(lefts, *tw, w));
        blended(
            Blend::new(3, &down, &across),
            |bytes| made(bytes, *tw as usize),
            |hand| {
                let mut took = Duration::ZERO;
                for (r, c) in (0..tops.len()).flat_map(|r| (0..lefts.len()).map(move |c| (r, c))) {
                    let tile = cut(latents, (h / 8, w / 8), (tops[r] / 8, lefts[c] / 8), (th / 8, tw / 8));
                    let scaled: Vec<f32> = tile.iter().map(|v| v / KandinskySr::SCALE).collect();
                    gpu.fill(&self.decoder, "tokens", &layout.tokens(&scaled).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    took += gpu.run_plan(&self.decoder, 0..self.decoder.plan.calls.len(), 1)?;
                    hand((r, c), gpu.read(&self.decoder, "packed")?);
                }
                Ok(took)
            },
        )
    }

    /// A picture (three bytes a pixel) upscaled `factor` times (1, 2 or 4) to the size the models were laid out for.
    pub fn upscale(&self, rgb: &[u8], width: u32, height: u32, factor: u32) -> Result<Upscaled> {
        ensure!(rgb.len() == (width * height * 3) as usize, "a picture of {width} x {height}, three bytes a pixel");
        let ([h, w], [ph, pw]) = (self.size, self.padded);
        ensure!([height * factor, width * factor] == self.size, "laid out for {w} x {h}, not {factor} times {width} x {height}");
        let start = Instant::now();
        let small = planar(&rgb.iter().map(|v| *v as f32 / 255.0).collect::<Vec<f32>>());
        let mut like = if factor == 1 { small } else { bicubic(&small, height, width, h, w) };
        like.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
        let mut padded = vec![0f32; (3 * ph * pw) as usize];
        by_rows(&mut padded, pw as usize, |r, line| {
            let (plane, y) = (r / ph as usize, (r % ph as usize).min(h as usize - 1));
            let from = &like[(plane * h as usize + y) * w as usize..][..w as usize];
            line[..from.len()].copy_from_slice(from);
            line[from.len()..].fill(from[from.len() - 1]);
        });
        let (latents, encoder) = self.encode(&padded)?;
        let (velocity, transformer) = self.predict(&latents)?;
        let corrected: Vec<f32> = latents.iter().zip(&velocity).map(|(x, v)| x - self.t * v).collect();
        let (made, decoder) = self.decode(&corrected)?;
        let made = low_frequencies_of(&cut(&made, (ph, pw), (0, 0), (h, w)), &like, h as usize, w as usize);
        // (To bytes as PyTorch's `.to(torch.uint8)` does: truncated.)
        let (mut rgb, plane) = (vec![0u8; made.len()], made.len() / 3);
        by_rows(&mut rgb, w as usize * 3, |y, line| {
            for (x, pixel) in line.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *pixel = std::array::from_fn(|c| (made[c * plane + y * w as usize + x] * 255.0) as u8);
            }
        });
        let tiles = self.grids[0].0.len() * self.grids[1].0.len();
        Ok(Upscaled { width: w, height: h, rgb, tiles, took: start.elapsed(), on_card: Parts { encoder, transformer, decoder } })
    }
}

/// `Encoder::given` of a tile of a picture's planes (0 to 1; the tile from (`top`, `left`)), written to `bytes` over the
/// machine's cores.
fn pixels(layout: &Encoder, planes: &[f32], (h, w): (u32, u32), (top, left): (u32, u32), bytes: &mut [u8]) {
    const HELD: usize = 2 * Encoder::HELD as usize;
    let (image, first, plane) = (layout.picture(), layout.picture().at(0, 0), (h * w) as usize);
    let (line0, pixel0) = ((first / image.row) as usize, (first % image.row) as usize);
    by_rows(bytes, image.row as usize * HELD, |line, bytes| {
        let Some(y) = line.checked_sub(line0).filter(|y| *y < image.height as usize) else { return bytes.fill(0) };
        let from = (top as usize + y) * w as usize + left as usize;
        for (x, pixel) in bytes.chunks_mut(HELD).enumerate() {
            // (Each pixel written whole and once: the card's memory may be what is written to.)
            let mut numbers = [0u8; HELD];
            if let Some(x) = x.checked_sub(pixel0).filter(|x| *x < image.width as usize) {
                for c in 0..3 {
                    numbers[2 * c..2 * c + 2].copy_from_slice(&to_bf16(planes[c * plane + from + x] * 2.0 - 1.0).to_le_bytes());
                }
            }
            pixel.copy_from_slice(&numbers[..pixel.len()]);
        }
    });
}

/// The decoder's picture, packed (`Packed`: three bf16 a pixel, -1 to 1, rows of `width` pixels), as three planes from 0
/// to 1, over the machine's cores.
fn made(packed: &[u8], width: usize) -> Vec<f32> {
    let numbers = packed.as_chunks::<2>().0;
    let mut planes = vec![0f32; numbers.len()];
    let height = numbers.len() / 3 / width;
    by_rows(&mut planes, width, |r, line| {
        let from = &numbers[r % height * width * 3 + r / height..];
        for (out, v) in line.iter_mut().zip(from.iter().step_by(3)) {
            *out = (from_bf16(u16::from_le_bytes(*v)).clamp(-1.0, 1.0) + 1.0) * 0.5;
        }
    });
    planes
}

/// A rectangle of every plane of `all` (planes of `h` x `w`): from (`top`, `left`), `th` x `tw`.
fn cut(all: &[f32], (h, w): (u32, u32), (top, left): (u32, u32), (th, tw): (u32, u32)) -> Vec<f32> {
    let planes = all.len() / (h * w) as usize;
    let mut part = Vec::with_capacity(planes * (th * tw) as usize);
    for plane in 0..planes {
        for y in top..top + th {
            let at = plane * (h * w) as usize + (y * w + left) as usize;
            part.extend_from_slice(&all[at..at + tw as usize]);
        }
    }
    part
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kandinsky_sr_pipeline::interleaved;

    #[test]
    fn the_transformer_is_laid_out_whole() {
        let flash = Flash { step: KandinskySr::step_of(0.244).unwrap(), shift: 3.0, down: 40, across: 34 };
        let plan = flash.plan();
        // Every tensor of the published file (479) but the last modulation and the baked vectors of time.
        let tensors: usize = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum();
        assert_eq!(tensors, 479 - 3);
        // Published: 4 072 936 632 bytes with the file's header and the three tensors read on the CPU.
        let rest = 4_072_936_632 - plan.bytes(Kind::Weight) - (5120 * 512 + 5120 + 26 * 512) * 4;
        assert!(rest < 100_000, "{rest} bytes apart");
        assert_eq!(flash.tokens(), 5 * 6 * 64);
        // A picture past the MLPs' rows runs them in parts.
        let large = Flash { down: 256, across: 256, ..flash }.plan();
        assert_eq!(large.calls.len(), plan.calls.len() + 47 * 4 + 2);
        // No dispatch, no buffer past what a card takes, up to the largest picture.
        let largest = Flash { down: 512, across: 512, ..flash }.plan();
        assert!(largest.calls.iter().all(|c| c.groups[1] <= 65535 && c.groups[2] <= 65535));
        assert!(largest.buffers.iter().all(|b| b.bytes < 1 << 32));
    }

    #[test]
    fn latents_go_through_the_cells_and_back() {
        let flash = Flash { step: 0, shift: 0.0, down: 33, across: 42 };
        let latents: Vec<f32> = (0..16 * 66 * 84).map(|i| (i % 251) as f32).collect();
        // The model takes a pixel's channels together and gives a channel's pixels together: turned from one to the
        // other.
        let given = flash.given(&latents);
        assert_eq!(given.len(), flash.tokens() as usize * 128);
        let mut turned = vec![0u8; given.len()];
        for (to, from) in turned.as_chunks_mut::<128>().0.iter_mut().zip(given.as_chunks::<128>().0) {
            for i in 0..64 {
                let at = (i % 4) * 16 + i / 4;
                to[2 * i..2 * i + 2].copy_from_slice(&from[2 * at..2 * at + 2]);
            }
        }
        assert_eq!(flash.read(&turned), latents);
    }

    #[test]
    fn the_autoencoders_tiles_are_the_references() {
        // `vae_grid`, run on these sides.
        assert_eq!(grid(640, 1024), (vec![0], 640));
        assert_eq!(grid(1600, 1024), (vec![0, 672], 928));
        assert_eq!(grid(2048, 1024), (vec![0, 592, 1184], 864));
        assert_eq!(grid(3072, 1024), (vec![0, 704, 1408, 2112], 960));
    }

    #[test]
    fn pixels_go_in_and_out_as_the_autoencoder_lays_them() {
        let (h, w) = (40u32, 56u32);
        let all: Vec<f32> = (0..3 * h * w).map(|i| (i * 7 % 101) as f32 / 101.0).collect();
        let (encoder, at) = (Encoder::flux1(24, 32), (8, 16));
        let tile: Vec<f32> = interleaved(&cut(&all, (h, w), at, (24, 32))).iter().map(|v| v * 2.0 - 1.0).collect();
        let mut given = vec![7u8; encoder.picture().bytes(Encoder::HELD, BF) as usize];
        pixels(&encoder, &all, (h, w), at, &mut given);
        assert_eq!(given, encoder.given(&tile));
        let packed: Vec<u8> = (0..3 * 20 * 30).flat_map(|i| to_bf16((i % 97) as f32 / 40.0 - 1.2).to_le_bytes()).collect();
        let numbers: Vec<f32> = packed.as_chunks::<2>().0.iter().map(|v| (from_bf16(u16::from_le_bytes(*v)).clamp(-1.0, 1.0) + 1.0) * 0.5).collect();
        assert_eq!(made(&packed, 30), planar(&numbers));
    }

    #[test]
    fn tiles_blend_to_the_picture_they_were_cut_from() {
        let (h, w) = (192u32, 112u32);
        let all: Vec<f32> = (0..3 * h * w).map(|i| (i * 7 % 101) as f32 / 101.0).collect();
        let ((tops, th), (lefts, tw)) = (grid(h, 64), grid(w, 64));
        let tile = |r: usize, c: usize| cut(&all, (h, w), (tops[r], lefts[c]), (th, tw));
        let (down, across) = (Along::new(&tops, th, h), Along::new(&lefts, tw, w));
        let mut made = Blend::new(3, &down, &across);
        (0..tops.len() * lefts.len()).map(|i| (i / lefts.len(), i % lefts.len())).for_each(|(r, c)| made.add((r, c), &tile(r, c)));
        assert!(tops.len() > 2 && made.all.iter().zip(&all).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn low_frequencies_follow_the_other_picture() {
        // A constant apart goes away whole; a checkerboard stays.
        let (h, w) = (64usize, 48usize);
        let like = vec![0.5f32; 3 * h * w];
        let board = |i: usize| if (i / w + i % w).is_multiple_of(2) { 0.1 } else { -0.1 };
        let made: Vec<f32> = (0..3 * h * w).map(|i| 0.3 + board(i % (h * w))).collect();
        let out = low_frequencies_of(&made, &like, h, w);
        let middle = 32 * w + 24;
        assert!((out[middle] - 0.5 - board(middle)).abs() < 1e-3, "{}", out[middle]);
    }
}
