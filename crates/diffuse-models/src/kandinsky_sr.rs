//! Kandinsky ImageSR 2.0's transformer (kandinskylab/Kandinsky-ImageSR-2.0, `kandinsky_image_sr`'s
//! `KandinskyImageSRBakedTransformer3DModel` over diffusers' Kandinsky 5 blocks), as a plan, and the tiling its
//! pipeline upscales a picture with.
//!
//! The model corrects a picture in one step. A tile of 1024 x 1024 pixels (the low-resolution picture's tile
//! enlarged by bicubic interpolation) is encoded by FLUX.1's encoder into 128 x 128 latents; they are taken as the
//! flow's state at time `t` (0.005 to 0.38: the "creativity"), the transformer predicts the velocity, and
//! `latents - t * velocity` is decoded. Tiles overlap by a quarter and are blended with Hann windows.
//!
//! One stream, 2560 wide, 20 heads of 128, 50 blocks of the same shape: LayerNorm without weights times
//! `1 + scale` plus `shift`; queries, keys and values (layers with a bias), each head's queries and keys normed
//! (learnt weights) and turned (RoPE on three axes); attention; a layer with a bias, gated and added to the stream,
//! then a vector added (what the cross-attention to an empty prompt gave, baked into the file a timestep each);
//! the same norm for an MLP (`gelu(w1 x)`, 10240 wide, no biases), gated and added. The timestep's modulation of
//! every block is baked into the file too, for 26 timesteps: a plan binds the rows of the timestep it runs at.

use crate::flux2::{self, SingleBlock, from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{GateAdd, Norm, QkRope, Side};

/// The transformer over one tile, at one of the baked timesteps.
#[derive(Clone, Copy, Debug)]
pub struct KandinskySr {
    /// The timestep's place in `TIMESTEPS`.
    pub step: usize,
    /// The attentions' scores bounded by the learnt scales: the softmax's shift (`SingleBlock::shift`), or none
    /// for a softmax that keeps its largest score.
    pub shift: Option<f32>,
}

/// The upscaling factors and, for each, the timesteps of creativity 0 to 8 (`pipeline.py`'s
/// `CREATIVITY_TIMESTEPS`; level 4 is the default).
pub const CREATIVITY: [(u32, [f32; 9]); 3] = [
    (1, [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118]),
    (2, [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30]),
    (4, [0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38]),
];

impl KandinskySr {
    pub const WIDTH: u32 = 2560;
    pub const HEADS: u32 = 20;
    pub const DIM: u32 = 128;
    pub const HIDDEN: u32 = 10240;
    /// Latent channels, and a token's numbers: a 2 x 2 patch of them.
    pub const CHANNELS: u32 = 16;
    pub const LATENT: u32 = 64;
    pub const BLOCKS: u32 = 50;
    /// Numbers of the timestep's vector (baked: `time_embed_table`).
    pub const TIME: u32 = 512;
    /// RoPE: three axes (the frame, always 0; the row; the column) and the base of their frequencies.
    pub const AXES: [u32; 4] = [32, 48, 48, 0];
    pub const THETA: f64 = 10000.0;
    /// The stream's norms (PyTorch's LayerNorm's default), and the queries' and keys' (an `RMSNorm` without an
    /// eps takes the float's).
    pub const EPS: f32 = 1e-5;
    pub const QK_EPS: f32 = f32::EPSILON;
    /// A tile: pixels of a side, latent pixels of a side, tokens.
    pub const TILE: u32 = 1024;
    pub const SIDE: u32 = 128;
    pub const TOKENS: u32 = 4096;
    /// The fraction of a low-resolution tile its neighbour overlaps.
    pub const OVERLAP: f64 = 0.25;
    /// FLUX.1's latents' scale: the pipeline multiplies the encoder's mean by it and divides by it before the
    /// decoder, without the shift the model's config also gives.
    pub const SCALE: f32 = 0.3611;
    /// The timesteps baked into the file (`baked_timesteps`), in its order.
    pub const TIMESTEPS: [f32; 26] = [
        0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27,
        0.278, 0.3, 0.312, 0.346, 0.38,
    ];
    /// Bytes of a timestep's row of a block's modulation (six vectors of bf16) and of its baked vector (floats).
    pub const MODULATION_ROW: u64 = 6 * Self::WIDTH as u64 * 2;
    pub const BIAS_ROW: u64 = Self::WIDTH as u64 * 4;

    /// The place of a timestep among the baked ones, if it is one.
    pub fn step_of(t: f32) -> Option<usize> {
        Self::TIMESTEPS.iter().position(|v| (v - t).abs() <= 1e-6)
    }

    /// The timestep of a creativity level (0 to 8) at an upscaling factor (1, 2 or 4).
    pub fn creativity(factor: u32, level: u32) -> Option<f32> {
        CREATIVITY.iter().find(|(f, _)| *f == factor).and_then(|(_, levels)| levels.get(level as usize).copied())
    }

    /// The plan. Given before a run: `latents` (4096 x 64, the tile's latents in 2 x 2 patches, `ZImage::pack`'s
    /// order), `turns` (each token's 64 pairs of cos and sin, floats: `turns()`) and `last` (the last layer's
    /// shift then scale, 2560 bf16 each: `OutModulation`). The result is `prediction` (4096 x 64, a token's
    /// numbers channel by channel, each channel's 2 x 2 patch: `unpack`).
    pub fn plan(&self) -> Plan {
        let (w, tokens) = (Self::WIDTH, Self::TOKENS);
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let narrow = Tiling::workgroup(128, 128, 64, 64);
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;
        assert!(self.step < Self::TIMESTEPS.len(), "a baked timestep");

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(tokens, Self::LATENT), Kind::Input);
        let turns = p.buffer("turns", tokens as u64 * Self::DIM as u64 * 4, Kind::Input);
        let last = p.buffer("last", rows_of(1, 2 * w), Kind::Input);
        let (a, b) = (p.buffer("tokens.a", rows_of(tokens, w), Kind::Scratch), p.buffer("tokens.b", rows_of(tokens, w), Kind::Scratch));
        let qkv = p.buffer("qkv", rows_of(tokens + SingleBlock::key_slack(tokens), 3 * w), Kind::Scratch);
        p.zeros_from(qkv, rows_of(tokens, 3 * w));
        let normed = p.buffer("normed", rows_of(tokens, w), Kind::Scratch);
        let attended = p.buffer("attended", rows_of(tokens, w), Kind::Scratch);
        let projected = p.buffer("projected", rows_of(tokens, w), Kind::Scratch);
        let hidden = p.buffer("hidden", rows_of(tokens, Self::HIDDEN), Kind::Scratch);
        let prediction = p.buffer("prediction", rows_of(tokens, Self::LATENT), Kind::Output);

        // The patches into the stream's width.
        let g = Gemm { bias: true, ..Gemm::new(tokens, w, Self::LATENT, bf, tile) };
        let (weights, bias) = (
            weight(&mut p, "visual_embeddings.in_layer.weight", rows_of(w, Self::LATENT)),
            weight(&mut p, "visual_embeddings.in_layer.bias", rows_of(1, w)),
        );
        p.call("image in", g.kernel(), g.groups(), &[(latents, 0), (weights, 0), (a, 0), (bias, 0)], flops(&g));

        let (mods_at, bias_at) = (self.step as u64 * Self::MODULATION_ROW, self.step as u64 * Self::BIAS_ROW);
        for n in 0..Self::BLOCKS {
            let name = format!("visual_transformer_blocks.{n}");
            let of = |part: &str| format!("{name}.{part}");
            let mods = weight(&mut p, &of("visual_modulation_table"), Self::TIMESTEPS.len() as u64 * Self::MODULATION_ROW);
            let baked = weight(&mut p, &of("xattn_bias_table"), Self::TIMESTEPS.len() as u64 * Self::BIAS_ROW);

            // Attention: the norm with the timestep's shift and scale (the row's first two vectors).
            let norm = Norm { tokens, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: Self::EPS };
            p.call(format!("{name}: norm"), norm.kernel(), norm.groups(), &[(a, 0), (mods, mods_at), (normed, 0)], 0.0);
            let parts = |what: &str| ["to_query", "to_key", "to_value"].map(|l| of(&format!("self_attention.{l}.{what}")));
            let weights = p.weights(&of("self_attention.qkv.weight"), &parts("weight"), rows_of(3 * w, w));
            let bias = p.weights(&of("self_attention.qkv.bias"), &parts("bias"), rows_of(1, 3 * w));
            let g = Gemm { bias: true, ..Gemm::new(tokens, 3 * w, w, bf, tile) };
            p.call(format!("{name}: queries, keys, values"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv, 0), (bias, 0)], flops(&g));
            let qk = QkRope {
                tokens,
                heads: Self::HEADS,
                dim: Self::DIM,
                stride: 3 * w,
                q_at: 0,
                k_at: w,
                elem: bf,
                scales: bf,
                eps: Self::QK_EPS,
                halves: false,
                side: Side::Both,
                turned: Self::DIM,
                norm: true,
                position: false,
                codes: false,
            };
            let scales = [
                weight(&mut p, &of("self_attention.query_norm.weight"), rows_of(1, Self::DIM)),
                weight(&mut p, &of("self_attention.key_norm.weight"), rows_of(1, Self::DIM)),
            ];
            let binds = [(qkv, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
            p.call(format!("{name}: queries and keys, norm and RoPE"), qk.kernel(), qk.groups(), &binds, 0.0);
            let attention = Attention {
                heads: Self::HEADS,
                tokens,
                dim: Self::DIM,
                elem: bf,
                scale: 1.0 / (Self::DIM as f32).sqrt(),
                stride: 3 * w,
                q_at: 0,
                k_at: w,
                v_at: 2 * w,
                out_stride: w,
                out_offset: 0,
                threads: 256,
                rows: 128,
                keys: SingleBlock::KEYS,
                narrow: 32,
                bounded: self.shift.is_some(),
                shift: self.shift.unwrap_or(0.0),
                reload: false,
                kv_group: 1,
                causal: false,
                limit: false,
                parts: 1,
                walk: SingleBlock::WALK,
                kv_tokens: 0,
                kv_stride: 0,
                int8: false,
            };
            let scores = 4.0 * tokens as f64 * tokens as f64 * w as f64;
            p.call(format!("{name}: attention"), attention.kernel(), attention.groups(), &[(qkv, 0), (qkv, 0), (qkv, 0), (attended, 0)], scores);
            let (weights, bias) = (
                weight(&mut p, &of("self_attention.out_layer.weight"), rows_of(w, w)),
                weight(&mut p, &of("self_attention.out_layer.bias"), rows_of(1, w)),
            );
            let g = Gemm { bias: true, ..Gemm::new(tokens, w, w, bf, tile) };
            p.call(
                format!("{name}: attention's layer"),
                g.kernel(),
                g.groups(),
                &[(attended, 0), (weights, 0), (projected, 0), (bias, 0)],
                flops(&g),
            );
            let closing = GateAdd { tokens, width: w, elem: bf, gates: bf, gate_at: 2 * w };
            let binds = [(a, 0), (projected, 0), (mods, mods_at), (baked, bias_at), (b, 0)];
            p.call(format!("{name}: gate, sum and the prompt's vector"), closing.kernel(), closing.groups(), &binds, 0.0);

            // The MLP: the norm with the row's fourth and fifth vectors, GELU, the second layer gated by the sixth
            // and added.
            let norm = Norm { shift_at: 3 * w, scale_at: 4 * w, ..norm };
            p.call(format!("{name}: second norm"), norm.kernel(), norm.groups(), &[(b, 0), (mods, mods_at), (normed, 0)], 0.0);
            let weights = weight(&mut p, &of("feed_forward.in_layer.weight"), rows_of(Self::HIDDEN, w));
            let g = Gemm { gelu: true, ..Gemm::new(tokens, Self::HIDDEN, w, bf, tile) };
            p.call(format!("{name}: the MLP"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0)], flops(&g));
            let weights = weight(&mut p, &of("feed_forward.out_layer.weight"), rows_of(w, Self::HIDDEN));
            let g = Gemm { plus: Some(Plus::Gated(5 * w)), ..Gemm::new(tokens, w, Self::HIDDEN, bf, tile) };
            let binds = [(hidden, 0), (weights, 0), (a, 0), (b, 0), (mods, mods_at)];
            p.call(format!("{name}: second layer, gated and summed"), g.kernel(), g.groups(), &binds, flops(&g));
        }

        // The last layer: the norm with its own shift and scale, then to the patches.
        let norm = Norm { tokens, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: Self::EPS };
        p.call("last norm", norm.kernel(), norm.groups(), &[(a, 0), (last, 0), (normed, 0)], 0.0);
        let g = Gemm { bias: true, ..Gemm::new(tokens, Self::LATENT, w, bf, narrow) };
        let (weights, bias) = (
            weight(&mut p, "out_layer.out_layer.weight", rows_of(Self::LATENT, w)),
            weight(&mut p, "out_layer.out_layer.bias", rows_of(1, Self::LATENT)),
        );
        p.call("last layer", g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (prediction, 0), (bias, 0)], flops(&g));
        p
    }

    /// The `turns` buffer: token (row, column) of the 64 x 64 grid at the place (0, row, column).
    pub fn turns() -> Vec<f32> {
        let side = Self::SIDE / 2;
        let places: Vec<[f32; 4]> = (0..side).flat_map(|r| (0..side).map(move |c| [0.0, r as f32, c as f32, 0.0])).collect();
        flux2::turns(&places, Self::AXES, Self::THETA)
    }

    /// The prediction's tokens back to latents (16 channels of 128 x 128, channel by channel): a token's 64 numbers
    /// are its channels in turn, each the patch's four pixels (top left, top right, bottom left, bottom right).
    pub fn unpack(tokens: &[f32]) -> Vec<f32> {
        let (side, c) = (Self::SIDE as usize, Self::CHANNELS as usize);
        assert_eq!(tokens.len(), c * side * side, "a tile's prediction");
        (0..c * side * side)
            .map(|i| {
                let (ch, y, x) = (i / (side * side), i / side % side, i % side);
                tokens[((y / 2) * (side / 2) + x / 2) * 4 * c + ch * 4 + (y % 2) * 2 + x % 2]
            })
            .collect()
    }
}

/// The buffer of a weight, made the first time it is asked for.
fn weight(p: &mut Plan, name: &str, bytes: u64) -> usize {
    p.find(name).unwrap_or_else(|| p.buffer(name, bytes, Kind::Weight))
}

/// The last layer's shift and scale, on the CPU: a layer (5120 x 512, with its bias, floats in the file) of
/// `silu` of the timestep's baked vector, in bf16 as the reference's autocast computes it.
pub struct OutModulation {
    weights: Vec<f32>,
    bias: Vec<f32>,
    times: Vec<f32>,
}

impl OutModulation {
    /// From `out_layer.modulation.out_layer.weight` and `.bias`, and `time_embed_table` (floats).
    pub fn new(weights: &[u8], bias: &[u8], times: &[u8]) -> OutModulation {
        let floats = |b: &[u8]| -> Vec<f32> { b.as_chunks::<4>().0.iter().map(|v| from_bf16(to_bf16(f32::from_le_bytes(*v)))).collect() };
        let (w, t) = (2 * KandinskySr::WIDTH as usize, KandinskySr::TIME as usize);
        assert!(weights.len() == w * t * 4 && bias.len() == w * 4, "the last modulation is 5120 x 512 with its bias, floats");
        assert_eq!(times.len(), KandinskySr::TIMESTEPS.len() * t * 4, "a baked vector a timestep");
        let times = times.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes(*v)).collect();
        OutModulation { weights: floats(weights), bias: floats(bias), times }
    }

    /// The plan's `last` for a timestep's place: the shift, then the scale, bf16.
    pub fn last(&self, step: usize) -> Vec<u8> {
        let t = KandinskySr::TIME as usize;
        let silu: Vec<f32> = self.times[step * t..(step + 1) * t].iter().map(|v| from_bf16(to_bf16(v / (1.0 + (-v).exp())))).collect();
        self.weights
            .chunks_exact(t)
            .zip(&self.bias)
            .flat_map(|(row, b)| {
                let mut sums = [0f32; 8];
                for (a, v) in row.as_chunks::<8>().0.iter().zip(silu.as_chunks::<8>().0) {
                    for i in 0..8 {
                        sums[i] += a[i] * v[i];
                    }
                }
                to_bf16(sums.iter().sum::<f32>() + b).to_le_bytes()
            })
            .collect()
    }
}

/// Where tiles of `tile` start along a side of `length` at `stride` apart, the last one moved back to end where
/// the side does (`tiling.py`'s `tile_positions`).
pub fn tile_positions(length: u32, tile: u32, stride: u32) -> Vec<u32> {
    if length <= tile {
        return vec![0];
    }
    let mut at: Vec<u32> = (0..length - tile).step_by(stride as usize).collect();
    if at.last().is_some_and(|last| last + tile < length) {
        at.push(length - tile);
    }
    at
}

/// The weight of a tile's pixels along one side: a Hann window, flat (1) over the half that touches the picture's
/// edge, if it does (`boundary_aware_window`).
pub fn window(length: u32, before: bool, after: bool) -> Vec<f32> {
    (0..length)
        .map(|i| {
            let flat = (before && i < length / 2) || (after && i >= length / 2);
            if flat { 1.0 } else { 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / length as f32).cos() }
        })
        .collect()
}

/// A picture, three planes of floats (red, green, blue, each `height` x `width`), as PyTorch's bicubic
/// interpolation enlarges it (`F.interpolate(mode="bicubic", align_corners=False)`: Keys' cubic with a = -0.75,
/// the source's pixels repeated past its edges) to `to_h` x `to_w`.
pub fn bicubic(planes: &[f32], height: u32, width: u32, to_h: u32, to_w: u32) -> Vec<f32> {
    let (h, w) = (height as usize, width as usize);
    assert_eq!(planes.len(), 3 * h * w, "three planes");
    // For each output place along a side, the four source places and their weights.
    let taps = |from: usize, to: usize| -> Vec<([usize; 4], [f32; 4])> {
        let scale = from as f32 / to as f32;
        (0..to)
            .map(|o| {
                let x = (o as f32 + 0.5) * scale - 0.5;
                let x0 = x.floor();
                let t = x - x0;
                let a = -0.75f32;
                let near = |d: f32| ((a + 2.0) * d - (a + 3.0)) * d * d + 1.0;
                let far = |d: f32| ((a * d - 5.0 * a) * d + 8.0 * a) * d - 4.0 * a;
                let weights = [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)];
                let at = |k: i64| (x0 as i64 + k).clamp(0, from as i64 - 1) as usize;
                ([at(-1), at(0), at(1), at(2)], weights)
            })
            .collect()
    };
    let (rows, cols) = (taps(h, to_h as usize), taps(w, to_w as usize));
    let (th, tw) = (to_h as usize, to_w as usize);
    let mut out = vec![0f32; 3 * th * tw];
    // Rows of the output in parallel: each reads the source's four rows and interpolates along them, then across.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = (3 * th).div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk, part) in out.chunks_mut(per * tw).enumerate() {
            let (rows, cols) = (&rows, &cols);
            s.spawn(move || {
                for (r, line) in part.chunks_mut(tw).enumerate() {
                    let row = chunk * per + r;
                    let (c, y) = (row / th, row % th);
                    let (ys, wy) = rows[y];
                    let plane = &planes[c * h * w..(c + 1) * h * w];
                    for (x, v) in line.iter_mut().enumerate() {
                        let (xs, wx) = cols[x];
                        let mut sum = 0f32;
                        for i in 0..4 {
                            let src = &plane[ys[i] * w..ys[i] * w + w];
                            let along = wx[0] * src[xs[0]] + wx[1] * src[xs[1]] + wx[2] * src[xs[2]] + wx[3] * src[xs[3]];
                            sum += wy[i] * along;
                        }
                        *v = sum;
                    }
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transformer_is_laid_out_whole() {
        let model = KandinskySr { step: KandinskySr::step_of(0.244).unwrap(), shift: None };
        assert_eq!(model.step, 19);
        let plan = model.plan();
        // The weights: every tensor of the published file but the last modulation and the baked vectors of time
        // (read on the CPU).
        let tensors: usize = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum();
        assert_eq!(tensors, 707 - 3);
        let w = 2560u64;
        let block = 4 * w * w + 4 * w + 2 * 128 + 2 * w * 10240 + 26 * 6 * w;
        let bytes = 50 * (2 * block + 26 * w * 4) + 2 * (64 * w + w + 64 * w + 64);
        assert_eq!(plan.bytes(Kind::Weight), bytes);
        // Published: 7 929 931 224 bytes with the file's header and the three tensors read on the CPU.
        let cpu = (5120 * 512 + 5120 + 26 * 512) * 4;
        assert!((7_929_931_224 - bytes - cpu) < 200_000, "{} bytes apart", 7_929_931_224 - bytes - cpu);
        assert_eq!(plan.calls.len(), 1 + 50 * 9 + 2);
        // A tile's sums: 32.2 TFLOP of layers, 8.6 of attention.
        assert!((40.7e12..40.9e12).contains(&plan.flops()), "{} TFLOP", plan.flops() / 1e12);
    }

    #[test]
    fn creativity_names_baked_timesteps() {
        for (factor, levels) in CREATIVITY {
            for (level, t) in levels.iter().enumerate() {
                assert_eq!(KandinskySr::creativity(factor, level as u32), Some(*t));
                assert!(KandinskySr::step_of(*t).is_some(), "x{factor} level {level}");
            }
        }
        assert_eq!((KandinskySr::creativity(3, 4), KandinskySr::creativity(4, 9)), (None, None));
    }

    #[test]
    fn tiles_cover_the_picture_and_windows_flatten_at_its_edges() {
        // x4 of a 1024-pixel side: tiles of 256 every 192, the last moved back to end at 1024.
        assert_eq!(tile_positions(1024, 256, 192), [0, 192, 384, 576, 768]);
        assert_eq!(tile_positions(1000, 256, 192), [0, 192, 384, 576, 744]);
        assert_eq!(tile_positions(200, 256, 192), [0]);
        let w = window(8, true, false);
        assert_eq!(&w[..4], &[1.0; 4]);
        assert!((w[4] - 1.0).abs() < 1e-6 && (w[6] - 0.5).abs() < 1e-6 && w[7] < 0.15);
        assert_eq!(window(4, false, false)[0], 0.0);
    }

    #[test]
    fn bicubic_keeps_flat_pictures_and_interpolates_ramps() {
        let flat = bicubic(&[0.25; 3 * 4 * 4], 4, 4, 16, 16);
        assert!(flat.iter().all(|v| (v - 0.25).abs() < 1e-6));
        // A ramp along x, doubled: output 9 is read at 4.25, between source pixels 4 and 5 with weights (from 3 to
        // 6) -0.10547, 0.87891, 0.26172, -0.03516 (Keys' cubic at a = -0.75 overshoots a line: 4.296875).
        let ramp: Vec<f32> = (0..3 * 8 * 8).map(|i| (i % 8) as f32).collect();
        let up = bicubic(&ramp, 8, 8, 16, 16);
        assert!((up[8] - 3.703125).abs() < 1e-5 && (up[9] - 4.296875).abs() < 1e-5, "{} {}", up[8], up[9]);
        // The first output pixel reads at -0.25: pixel 0 repeated before the edge, pixel 1 weighed -0.10547.
        assert!((up[0] + 0.105469).abs() < 1e-5, "{}", up[0]);
        assert_eq!(up.len(), 3 * 16 * 16);
    }

    #[test]
    fn predictions_unpack_channel_by_channel() {
        let tokens: Vec<f32> = (0..16 * 128 * 128).map(|i| i as f32).collect();
        let latents = KandinskySr::unpack(&tokens);
        // Channel 1 at (0, 1): token 0's number 4 + 1.
        assert_eq!((latents[128 * 128 + 1], latents[128]), (5.0, 2.0));
    }
}
