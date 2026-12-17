//! FLUX.2's transformer, written from the published model. So far: its single-stream block.
//!
//! The block, on tokens of `width` numbers (text and image together): a norm with the timestep's shift and
//! scale; a first layer making queries, keys and values (3 x width) and the two halves of an MLP (2 x 3 x width);
//! queries and keys normed, scaled and turned (RoPE); attention; `silu(first half) * second half`; a second layer
//! over the attention's result joined to that; `input + gate * result`. No layer has a bias.
//!
//! Here it is six kernels and four buffers written. The first layer is two products, so that the MLP's halves
//! are never written: the second product holds a pair of tiles and writes the gated pairs straight into the
//! second layer's input, beside the attention's result. The second layer ends with the gate and the sum.

use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::rows::{Norm, QkRope};
use diffuse_spirv::{Elem, Kernel};

/// A buffer a single-stream block reads or writes. Everything is bf16 but the turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    /// The block's input: tokens x width.
    Input,
    /// The timestep's modulation, one for all the blocks of a step: shift, scale, gate, `width` numbers each.
    Mods,
    /// The first layer's weights, as the file holds them: 9 x width outputs of `width`.
    First,
    /// The second layer's weights: `width` outputs of 4 x width.
    Second,
    /// The scales of the queries' and of the keys' norm: one for each number of a head.
    QueryScale,
    KeyScale,
    /// Each token's turns: for each pair of a head's numbers, its angle's cos then sin, in floats.
    Turns,
    /// Written: the input normed, shifted and scaled.
    Normed,
    /// Written: queries, keys and values, 3 x width a token.
    Qkv,
    /// Written: the second layer's input, 4 x width a token (the attention's result, then the gated pairs).
    Joined,
    /// Written: the block's result. Not the input's buffer: a block of results is read again where blocks overlap.
    Output,
}

/// One kernel of a block, and the buffers it binds in order.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: &'static str,
    pub kernel: Kernel,
    pub groups: [u32; 3],
    pub buffers: Vec<Slot>,
}

/// A single-stream block at a size.
#[derive(Clone, Copy, Debug)]
pub struct SingleBlock {
    /// Text and image tokens together. A multiple of 128 for now: the attention has no mask yet.
    pub tokens: u32,
    pub width: u32,
    pub heads: u32,
    /// The scores cannot pass what `exp` holds in a float (see `score_bound`): the softmax needs no largest score.
    pub bounded: bool,
}

impl SingleBlock {
    /// FLUX.2 Klein 4B's: 3072 wide, 24 heads of 128.
    pub fn klein(tokens: u32, bounded: bool) -> SingleBlock {
        SingleBlock { tokens, width: 3072, heads: 24, bounded }
    }

    /// The numbers of a head.
    pub fn dim(&self) -> u32 {
        self.width / self.heads
    }

    /// What no score of a block can pass: queries and keys are normed to a mean square of 1, then scaled.
    pub fn score_bound(&self, query_scales: &[f32], key_scales: &[f32]) -> f32 {
        let largest = |s: &[f32]| s.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        (self.dim() as f32).sqrt() * largest(query_scales) * largest(key_scales)
    }

    /// The scores a bounded softmax may be given: `exp` of them, summed over the keys, must fit a float.
    pub const BOUNDED_UNDER: f32 = 70.0;

    /// A buffer's size in bytes.
    pub fn bytes(&self, slot: Slot) -> u64 {
        let (t, w, d) = (self.tokens as u64, self.width as u64, self.dim() as u64);
        match slot {
            Slot::Input | Slot::Normed | Slot::Output => t * w * 2,
            Slot::Mods => 3 * w * 2,
            Slot::First => 9 * w * w * 2,
            Slot::Second => w * 4 * w * 2,
            Slot::QueryScale | Slot::KeyScale => d * 2,
            Slot::Turns => t * d * 4,
            Slot::Qkv => t * 3 * w * 2,
            Slot::Joined => t * 4 * w * 2,
        }
    }

    /// The buffers the block writes: the memory it needs beside its input and its weights.
    pub const WRITTEN: [Slot; 4] = [Slot::Normed, Slot::Qkv, Slot::Joined, Slot::Output];

    /// The products' operations, two a multiply-add: the two layers and the attention's two products.
    pub fn flops(&self) -> f64 {
        let (t, w) = (self.tokens as f64, self.width as f64);
        2.0 * t * w * 13.0 * w + 4.0 * t * t * w
    }

    /// The block's kernels, in the order they run.
    pub fn parts(&self) -> Vec<Part> {
        let (tokens, width, heads, dim) = (self.tokens, self.width, self.heads, self.dim());
        assert!(tokens.is_multiple_of(128), "the tokens are taken 128 at a time: the attention has no mask yet");
        let (bf, qkv, joined) = (Elem::Bf16, 3 * width, 4 * width);
        // The tile that multiplies fastest, and the pair of half tiles that holds as many sums (`docs/BENCH.md`).
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));

        let norm = Norm { tokens, width, elem: bf, mods: bf, shift_at: 0, scale_at: width, eps: 1e-6 };
        let first = Gemm::new(tokens, qkv, width, bf, tile);
        let qk = QkRope { tokens, heads, dim, stride: qkv, q_at: 0, k_at: width, elem: bf, scales: bf, eps: 1e-6 };
        let attention = Attention {
            heads,
            tokens,
            dim,
            elem: bf,
            scale: 1.0 / (dim as f32).sqrt(),
            stride: qkv,
            q_at: 0,
            k_at: width,
            v_at: 2 * width,
            out_stride: joined,
            out_offset: 0,
            threads: 256,
            rows: 128,
            keys: 64,
            narrow: 32,
            bounded: self.bounded,
            reload: false,
        };
        // The MLP's halves are 3 x width outputs each, a pair 3 x width rows apart in the weights.
        let pairs = Gemm { w_at: qkv, pair: qkv, out_stride: joined, out_at: width, ..Gemm::new(tokens, qkv, width, bf, half_tiles) }.cached();
        let second = Gemm { plus: Some(2 * width), ..Gemm::new(tokens, width, joined, bf, tile) };

        let part = |name, kernel, groups, buffers: &[Slot]| Part { name, kernel, groups, buffers: buffers.to_vec() };
        vec![
            part("norm, shift and scale", norm.kernel(), norm.groups(), &[Slot::Input, Slot::Mods, Slot::Normed]),
            part("first layer: queries, keys, values", first.kernel(), first.groups(), &[Slot::Normed, Slot::First, Slot::Qkv]),
            part("queries and keys, norm and RoPE", qk.kernel(), qk.groups(), &[Slot::Qkv, Slot::QueryScale, Slot::KeyScale, Slot::Turns]),
            part("attention", attention.kernel(), attention.groups(), &[Slot::Qkv, Slot::Qkv, Slot::Qkv, Slot::Joined]),
            part("first layer: the MLP, gated", pairs.kernel(), pairs.groups(), &[Slot::Normed, Slot::First, Slot::Joined]),
            part(
                "second layer, gate and sum",
                second.kernel(),
                second.groups(),
                &[Slot::Joined, Slot::Second, Slot::Output, Slot::Input, Slot::Mods],
            ),
        ]
    }
}

/// The names of a single-stream block's weights in FLUX.2's files.
pub fn single_block_weights(block: u32) -> [(Slot, String); 4] {
    [
        (Slot::First, format!("single_blocks.{block}.linear1.weight")),
        (Slot::Second, format!("single_blocks.{block}.linear2.weight")),
        (Slot::QueryScale, format!("single_blocks.{block}.norm.query_norm.scale")),
        (Slot::KeyScale, format!("single_blocks.{block}.norm.key_norm.scale")),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn klein_s_block_is_six_kernels_over_four_written_buffers() {
        let block = SingleBlock::klein(4608, true);
        let parts = block.parts();
        assert_eq!(parts.len(), 6);
        for p in &parts {
            assert_eq!(p.kernel.buffers as usize, p.buffers.len(), "{}", p.name);
        }
        // 243 MB written at 4608 tokens, and the weights as large as the file's tensors.
        let written: u64 = SingleBlock::WRITTEN.iter().map(|s| block.bytes(*s)).sum();
        assert_eq!(written, 4608 * 3072 * 2 * (1 + 3 + 4 + 1));
        assert_eq!((block.bytes(Slot::First), block.bytes(Slot::Second)), (27648 * 3072 * 2, 3072 * 12288 * 2));
        assert_eq!(block.flops().round() as u64, 1_391_569_403_904);
        assert!(block.score_bound(&[1.5; 128], &[2.0; 128]) < SingleBlock::BOUNDED_UNDER);
    }
}
