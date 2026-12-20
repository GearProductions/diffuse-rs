//! The text tower of Gemma 4 12B as LTX-2.5 reads its prompts (`gemma4_unified`, LTX's own training of it):
//! written from the published model (`transformers`' `modeling_gemma4_unified`, LTX-2's `ltx_core` and the weight
//! file `gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`). The prompt is read as it is written: its ids after `<bos>`,
//! no chat template; LTX pads it on the left to 1024 tokens and reads all 49 states (the embeddings, every layer's
//! result, the last one normed), so the plan runs every layer and keeps every state.
//!
//! A layer, on tokens of 3840 numbers ("sandwich" norms: each half of the layer normed before and after):
//! - a norm by the root mean square with learnt weights (`x * w`, not Gemma 3's `x * (1 + w)`);
//! - queries, keys and values from one product. Five layers in six are local (16 heads of 256, keys and values in
//!   8 heads, each shared by 2 of queries); every sixth is global (16 heads of 512 sharing one head of keys, whose
//!   values are the keys as the product made them, before their norm and turn);
//! - queries and keys normed by head and scaled, then turned (RoPE, a head's halves paired): local layers on all
//!   128 pairs (base 10 000), global ones on their first 64 pairs of 256 only, at the frequencies a 512-wide head
//!   would have (base 1 000 000, "proportional"); values normed by head without weights;
//! - attention with no scale (the norms set it), each token seeing itself and the tokens before it;
//! - the attention's layer, normed with learnt weights and added to the layer's input;
//! - a second norm, the MLP (`gelu_tanh(gate) * up`, 15360 wide), its sum normed and added;
//! - the whole stream times the layer's learnt scalar.
//!
//! A local layer's window (1024 tokens) is the prompt's whole length, so no layer here sees less than all the
//! tokens before it.

use crate::flux2::{from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{CopyTo, NormTo, QkRope, RmsNorm, Sandwich, Side};

/// Gemma 4's text tower at a prompt's length: from the tokens' embeddings to the 49 states.
#[derive(Clone, Copy, Debug)]
pub struct Gemma4 {
    /// Rows the plan runs on: the prompt's tokens (`<bos>` first) and rows after them to a multiple of 128, which
    /// no token of the prompt sees.
    pub tokens: u32,
}

impl Gemma4 {
    pub const WIDTH: u32 = 3840;
    pub const HEADS: u32 = 16;
    /// A local layer's heads (and its keys' 8), a global layer's (and its keys' one).
    pub const DIM: u32 = 256;
    pub const KV_HEADS: u32 = 8;
    pub const GLOBAL_DIM: u32 = 512;
    pub const HIDDEN: u32 = 15360;
    pub const LAYERS: u32 = 48;
    /// The states LTX reads: the embeddings and the 48 layers' results.
    pub const STATES: u32 = 49;
    pub const EPS: f32 = 1e-6;
    /// The length LTX pads every prompt to, on the left: the prompt's tokens are the places just before it.
    pub const PADDED: u32 = 1024;
    pub const BOS: u32 = 2;
    /// RoPE's bases, and the pairs a global layer turns (a quarter of its head).
    pub const LOCAL_THETA: f64 = 10_000.0;
    pub const GLOBAL_THETA: f64 = 1_000_000.0;
    pub const GLOBAL_TURNED: u32 = 64;

    /// Every sixth layer, from the sixth, sees with a head of 512 and one head of keys.
    pub fn global(layer: u32) -> bool {
        layer % 6 == 5
    }

    /// The plan. Given before a run: `embeddings` (tokens x 3840, bf16: `Gemma4::embeddings`), `turns.local` and
    /// `turns.global` (`Gemma4::turns`), `ones` (512 bf16 ones: the values' norm, which has no weights) and
    /// `prompt` (one unsigned integer: the prompt's tokens, `<bos>` included). The result is `states` (tokens x 49
    /// x 3840, bf16): each token's 49 states one after another, as LTX lays them before it norms them.
    pub fn plan(&self) -> Plan {
        let (w, t, hidden_width) = (Self::WIDTH, self.tokens, Self::HIDDEN);
        assert!(t.is_multiple_of(128), "the tokens are taken 128 at a time");
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 };
        let all_states = Self::STATES * w;

        let mut p = Plan::new();
        let embeddings = p.buffer("embeddings", size(t, w), Kind::Input);
        let turns = [
            p.buffer("turns.local", t as u64 * Self::DIM as u64 * 4, Kind::Input),
            p.buffer("turns.global", t as u64 * Self::GLOBAL_DIM as u64 * 4, Kind::Input),
        ];
        let ones = p.buffer("ones", size(1, Self::GLOBAL_DIM), Kind::Input);
        let prompt = p.buffer("prompt", 4, Kind::Input);
        let states = p.buffer("states", size(t, all_states), Kind::Output);
        // Written on the way: the stream (in place), the normed tokens, the queries, keys and values (the widest a
        // global layer's), what the attention made, a layer's result before its norm, the MLP's hidden numbers.
        let stream = p.buffer("tokens", size(t, w), Kind::Scratch);
        let normed = p.buffer("normed", size(t, w), Kind::Scratch);
        let widest = Self::HEADS * Self::GLOBAL_DIM + 2 * Self::GLOBAL_DIM;
        let qkv_buffer = p.buffer("qkv", size(t, widest.max(Self::HEADS * Self::DIM + 2 * Self::KV_HEADS * Self::DIM)), Kind::Scratch);
        let attended = p.buffer("attended", size(t, Self::HEADS * Self::GLOBAL_DIM), Kind::Scratch);
        let result = p.buffer("result", size(t, w), Kind::Scratch);
        let hidden = p.buffer("hidden", size(t, hidden_width), Kind::Scratch);

        // The embeddings are the first state, and the stream's start.
        let first = CopyTo { tokens: t, width: w, elem: bf, out_stride: all_states, out_at: 0 };
        p.call("the embeddings as the first state", first.kernel(), first.groups(), &[(embeddings, 0), (states, 0)], 0.0);
        let copy = CopyTo { out_stride: w, ..first };
        p.call("the embeddings as the stream", copy.kernel(), copy.groups(), &[(embeddings, 0), (stream, 0)], 0.0);

        let norm = RmsNorm { tokens: t, width: w, elem: bf, weights: bf, eps: Self::EPS };
        for n in 0..Self::LAYERS {
            let layer = format!("model.layers.{n}");
            let weight = |p: &mut Plan, name: &str, bytes: u64| p.buffer(&format!("{layer}.{name}"), bytes, Kind::Weight);
            let global = Self::global(n);
            let (dim, kv_heads) = if global { (Self::GLOBAL_DIM, 1) } else { (Self::DIM, Self::KV_HEADS) };
            let (q, kv) = (Self::HEADS * dim, kv_heads * dim);
            let qkv = q + 2 * kv;

            let weights = weight(&mut p, "input_layernorm.weight", size(1, w));
            p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(stream, 0), (weights, 0), (normed, 0)], 0.0);
            // A global layer's values are its keys as made: the keys' weights twice.
            let values = if global { "k_proj" } else { "v_proj" };
            let parts = ["q_proj", "k_proj", values].map(|part| format!("{layer}.self_attn.{part}.weight"));
            let weights = p.weights(&format!("{layer}.self_attn.qkv"), &parts, size(qkv, w));
            let g = Gemm::new(t, qkv, w, bf, tile);
            p.call(format!("{n}: queries, keys, values"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv_buffer, 0)], flops(&g));

            let rope = QkRope {
                tokens: t,
                heads: Self::HEADS,
                dim,
                stride: qkv,
                q_at: 0,
                k_at: q,
                elem: bf,
                scales: bf,
                eps: Self::EPS,
                halves: true,
                side: Side::Queries,
                turned: dim,
                norm: true,
                position: false,
                codes: false,
            };
            let scales = [weight(&mut p, "self_attn.q_norm.weight", size(1, dim)), weight(&mut p, "self_attn.k_norm.weight", size(1, dim))];
            let turns = turns[usize::from(global)];
            let binds = [(qkv_buffer, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
            p.call(format!("{n}: queries, norm and RoPE"), rope.kernel(), rope.groups(), &binds, 0.0);
            let keys = QkRope { heads: kv_heads, side: Side::Keys, ..rope };
            p.call(format!("{n}: keys, norm and RoPE"), keys.kernel(), keys.groups(), &binds, 0.0);
            // The values normed by head with no weights: the queries' side of the same kernel at the values, ones
            // for its scale, nothing turned.
            let values = QkRope { heads: kv_heads, q_at: q + kv, turned: 0, ..rope };
            let binds = [(qkv_buffer, 0), (ones, 0), (ones, 0), (turns, 0)];
            p.call(format!("{n}: values, norm"), values.kernel(), values.groups(), &binds, 0.0);

            // Heads of 256 or 512 as parts of 128.
            let attention = Attention {
                heads: Self::HEADS,
                tokens: t,
                dim: 128,
                elem: bf,
                scale: 1.0,
                stride: qkv,
                q_at: 0,
                k_at: q,
                v_at: q + kv,
                out_stride: q,
                out_offset: 0,
                threads: 256,
                rows: 128,
                keys: 64,
                narrow: 32,
                bounded: false,
                shift: 0.0,
                reload: true,
                kv_group: Self::HEADS / kv_heads,
                causal: true,
                limit: true,
                parts: dim / 128,
                walk: 1,
                kv_tokens: 0,
                kv_stride: 0,
                int8: false,
            };
            // A causal attention walks, on average, half the keys.
            let attention_flops = 2.0 * t as f64 * t as f64 * q as f64;
            let binds = [(qkv_buffer, 0), (qkv_buffer, 0), (qkv_buffer, 0), (attended, 0), (prompt, 0)];
            p.call(format!("{n}: attention"), attention.kernel(), attention.groups(), &binds, attention_flops);
            let weights = weight(&mut p, "self_attn.o_proj.weight", size(w, q));
            let g = Gemm::new(t, w, q, bf, tile);
            p.call(format!("{n}: attention's layer"), g.kernel(), g.groups(), &[(attended, 0), (weights, 0), (result, 0)], flops(&g));
            let close = Sandwich { tokens: t, width: w, elem: bf, weights: bf, eps: Self::EPS, scalar: false, also: None };
            let weights = weight(&mut p, "post_attention_layernorm.weight", size(1, w));
            let binds = [(stream, 0), (result, 0), (weights, 0), (stream, 0)];
            p.call(format!("{n}: attention's norm and sum"), close.kernel(), close.groups(), &binds, 0.0);

            let weights = weight(&mut p, "pre_feedforward_layernorm.weight", size(1, w));
            p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(stream, 0), (weights, 0), (normed, 0)], 0.0);
            let parts = ["gate_proj", "up_proj"].map(|part| format!("{layer}.mlp.{part}.weight"));
            let weights = p.weights(&format!("{layer}.mlp.gate_up"), &parts, size(2 * hidden_width, w));
            let g = Gemm { pair: hidden_width, tanh: true, ..Gemm::new(t, hidden_width, w, bf, half_tiles) }.cached();
            p.call(format!("{n}: the MLP, gated"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0)], flops(&g));
            let weights = weight(&mut p, "mlp.down_proj.weight", size(w, hidden_width));
            let g = Gemm::new(t, w, hidden_width, bf, tile);
            p.call(format!("{n}: second layer"), g.kernel(), g.groups(), &[(hidden, 0), (weights, 0), (result, 0)], flops(&g));
            // The MLP's norm and the layer's scalar in one buffer; the result is a state too, but the last layer's
            // (that one is read after the last norm).
            let parts = [format!("{layer}.post_feedforward_layernorm.weight"), format!("{layer}.layer_scalar")];
            let weights = p.weights(&format!("{layer}.closing"), &parts, size(1, w + 1));
            let also = (n + 1 < Self::LAYERS).then_some((all_states, (n + 1) * w));
            let close = Sandwich { scalar: true, also, ..close };
            let mut binds = vec![(stream, 0), (result, 0), (weights, 0), (stream, 0)];
            binds.extend(also.map(|_| (states, 0)));
            p.call(format!("{n}: the MLP's norm and sum, the layer's scalar"), close.kernel(), close.groups(), &binds, 0.0);
        }
        let last =
            NormTo { tokens: t, width: w, elem: bf, weights: Some(bf), eps: Self::EPS, times: 1.0, out_stride: all_states, out_at: Self::LAYERS * w };
        let weights = p.buffer("model.norm.weight", size(1, w), Kind::Weight);
        p.call("the last norm, the last state", last.kernel(), last.groups(), &[(stream, 0), (weights, 0), (states, 0)], 0.0);
        p
    }

    /// The plan's `embeddings` for a prompt's ids (`<bos>` first, no padding): their rows of the model's table
    /// (`model.embed_tokens.weight`, given as its bytes) times the square root of the width as bf16 (62), each
    /// product rounded to bf16 as the reference rounds it; zeros to `tokens` rows.
    pub fn embeddings(&self, ids: &[u32], table: &[u8]) -> Vec<u8> {
        let row = Self::WIDTH as usize * 2;
        let scale = from_bf16(to_bf16((Self::WIDTH as f32).sqrt()));
        let mut out = Vec::with_capacity(self.tokens as usize * row);
        for &id in ids {
            for b in table[id as usize * row..(id as usize + 1) * row].as_chunks::<2>().0 {
                out.extend(to_bf16(from_bf16(u16::from_le_bytes(*b)) * scale).to_le_bytes());
            }
        }
        out.resize(self.tokens as usize * row, 0);
        out
    }

    /// The plan's `turns.local` and `turns.global` for a prompt of `prompt` tokens: row `i` is at place
    /// `1024 - prompt + i`, as LTX's left padding puts it. For each of a head's pairs, the cos then the sin of the
    /// place times the pair's frequency, each rounded to bf16 as the reference rounds them; a global layer's pairs
    /// past its first 64 turn by nothing (cos 1, sin 0).
    pub fn turns(&self, prompt: u32) -> [Vec<f32>; 2] {
        let first = Self::PADDED.saturating_sub(prompt);
        let side = |dim: u32, theta: f64, turned: u32| {
            let pairs = dim / 2;
            // The frequencies as the reference makes them: `1 / theta^(2i / dim)` in floats.
            let frequencies: Vec<f32> =
                (0..pairs).map(|i| if i < turned { (1.0 / theta.powf(2.0 * i as f64 / dim as f64)) as f32 } else { 0.0 }).collect();
            let mut turns = Vec::with_capacity((self.tokens * dim) as usize);
            for row in 0..self.tokens {
                let place = (first + row) as f32;
                for f in &frequencies {
                    let angle = (place * f) as f64;
                    turns.extend([from_bf16(to_bf16(angle.cos() as f32)), from_bf16(to_bf16(angle.sin() as f32))]);
                }
            }
            turns
        };
        [side(Self::DIM, Self::LOCAL_THETA, Self::DIM / 2), side(Self::GLOBAL_DIM, Self::GLOBAL_THETA, Self::GLOBAL_TURNED)]
    }

    /// The plan's `ones`.
    pub fn ones() -> Vec<u8> {
        to_bf16(1.0).to_le_bytes().repeat(Self::GLOBAL_DIM as usize)
    }

    /// The ids LTX gives Gemma for a prompt: `<bos>` and the prompt's, white space at its ends taken away, cut to
    /// 1024 in all.
    pub fn ids(tokenizer: &diffuse_text::SentencePiece, prompt: &str) -> Vec<u32> {
        let mut ids = vec![Self::BOS];
        ids.extend(tokenizer.encode(prompt.trim()));
        ids.truncate(Self::PADDED as usize);
        ids
    }

    /// Rows a prompt of `prompt` tokens is run on.
    pub fn rows(prompt: u32) -> u32 {
        prompt.div_ceil(128).max(1) * 128
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tower_is_48_layers_of_12_kernels_and_reads_its_whole_weight_file_but_the_table() {
        let model = Gemma4 { tokens: 256 };
        let plan = model.plan();
        assert_eq!(plan.calls.len(), 2 + 48 * 12 + 1);
        // The tower's weights: 40 local layers, 8 global (no values of their own; their keys loaded twice).
        let (w, h) = (3840u64, 15360u64);
        let local = (4096 * w + 2 * 2048 * w) + 2 * 256 + 3840 * 4096 + 3 * w * h + 4 * w + 1;
        let global = (8192 * w + 2 * 512 * w) + 2 * 512 + 3840 * 8192 + 3 * w * h + 4 * w + 1;
        assert_eq!(plan.bytes(Kind::Weight), 2 * (40 * local + 8 * global + w));
        // Every state is written: the first by the copy, 47 by the layers, the last by the last norm.
        let writes = plan.calls.iter().filter(|c| c.label.contains("state") || c.label.contains("scalar")).count();
        assert_eq!(writes, 1 + 48 + 1);
    }

    #[test]
    fn global_layers_turn_their_first_64_pairs_and_places_end_at_1024() {
        let model = Gemma4 { tokens: 128 };
        let [local, global] = model.turns(10);
        assert_eq!((local.len(), global.len()), (128 * 256, 128 * 512));
        // Row 9, the prompt's last token, is at place 1023; pair 0 turns by the place itself.
        let (cos, sin) = (local[9 * 256], local[9 * 256 + 1]);
        assert_eq!((cos, sin), (from_bf16(to_bf16(1023f32.cos())), from_bf16(to_bf16(1023f32.sin()))));
        // A global row's pairs from the 64th turn by nothing.
        assert!(global[512 * 9 + 2 * 64..512 * 10].chunks(2).all(|p| p == [1.0, 0.0]));
        assert_ne!(global[512 * 9 + 2 * 63 + 1], 0.0);
        assert_eq!(Gemma4::rows(129), 256);
    }
}
