//! Qwen3 as a text encoder, written from the published model (the `transformers` implementation and the weight
//! files): the language model FLUX.2 Klein and Z-Image read their prompts through. Klein takes the tokens' states
//! after layers 9, 18 and 27 of the 4B model's 36, Z-Image the state after layer 35; the plan runs as many layers
//! as the last state read and loads no more: no embedding table (the prompt's rows are gathered on the CPU), no
//! layers after it, no last norm.
//!
//! A layer, on tokens of 2560 numbers: a norm by the root mean square with learnt weights; queries (32 heads of
//! 128), keys and values (8 heads, each shared by 4 heads of queries) from one product; queries and keys normed
//! by head, scaled and turned by the token's position (RoPE, a head's first half paired with its second);
//! attention where a token sees itself and the tokens before it, and none of the padding; a layer over the
//! result, added to the layer's input; a second norm; a gated MLP (`silu(gate) * up`, 9728 wide) and its sum.
//! No layer has a bias.

use crate::flux2::{from_bf16, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::attention::Attention;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{QkRope, RmsNorm, Side};

/// Qwen3-4B's first layers at a prompt's length: from the tokens' embeddings to the states Klein reads.
#[derive(Clone, Copy, Debug)]
pub struct Qwen3 {
    /// Tokens of the prompt, padding included: a multiple of 128 for now (the reference pipeline's is 512).
    pub tokens: u32,
    /// True when every layer's scores stay under `SingleBlock::BOUNDED_UNDER` by the learnt scales.
    pub bounded: bool,
    /// The layers whose results are read (`Qwen3::KLEIN`, `Qwen3::Z_IMAGE`): the plan runs to the last.
    pub states: &'static [u32],
}

impl Qwen3 {
    pub const WIDTH: u32 = 2560;
    pub const HEADS: u32 = 32;
    /// Heads of queries that share one head of keys and values.
    pub const SHARED: u32 = 4;
    pub const DIM: u32 = 128;
    pub const HIDDEN: u32 = 9728;
    /// The layers whose results Klein reads (the state after layer 9 is the 9th layer's result), and so the
    /// number of layers run.
    pub const STATES: [u32; 3] = [9, 18, 27];
    pub const LAYERS: u32 = 27;
    pub const KLEIN: &'static [u32] = &Self::STATES;
    /// Z-Image reads the state after layer 35 (`hidden_states[-2]` of the 36).
    pub const Z_IMAGE: &'static [u32] = &[35];
    /// The base of RoPE's frequencies.
    pub const THETA: f64 = 1_000_000.0;

    /// The plan. Given before a run: `embeddings` (tokens x 2560, bf16), `turns` (a token's 64 pairs of cos and
    /// sin, floats) and `prompt` (one unsigned integer: how many tokens are not padding). The results are
    /// `states.9`, `states.18` and `states.27` (tokens x 2560, bf16).
    pub fn plan(&self) -> Plan {
        let (w, t, dim, heads) = (Self::WIDTH, self.tokens, Self::DIM, Self::HEADS);
        assert!(t.is_multiple_of(128), "the tokens are taken 128 at a time");
        let bf = Elem::Bf16;
        let (tile, half_tiles) = (Tiling::workgroup(128, 128, 128, 64), Tiling::workgroup(128, 128, 64, 64));
        let (q, kv) = (heads * dim, heads / Self::SHARED * dim);
        let qkv = q + 2 * kv;
        let size = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64 * if g.pair == 0 { 1.0 } else { 2.0 };

        let mut p = Plan::new();
        let embeddings = p.buffer("embeddings", size(t, w), Kind::Input);
        let turns = p.buffer("turns", t as u64 * dim as u64 * 4, Kind::Input);
        let prompt = p.buffer("prompt", 4, Kind::Input);
        // Written on the way: the tokens between layers (two buffers in turn) and after the attention, the
        // normed tokens, the queries, keys and values, what the attention made, the MLP's hidden numbers.
        let stream = [p.buffer("tokens.a", size(t, w), Kind::Scratch), p.buffer("tokens.b", size(t, w), Kind::Scratch)];
        let middle = p.buffer("tokens.middle", size(t, w), Kind::Scratch);
        let normed = p.buffer("normed", size(t, w), Kind::Scratch);
        let qkv_buffer = p.buffer("qkv", size(t, qkv), Kind::Scratch);
        let attended = p.buffer("attended", size(t, q), Kind::Scratch);
        let hidden = p.buffer("hidden", size(t, Self::HIDDEN), Kind::Scratch);

        let attention = Attention {
            heads,
            tokens: t,
            dim,
            elem: bf,
            scale: 1.0 / (dim as f32).sqrt(),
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
            bounded: self.bounded,
            shift: 0.0,
            reload: false,
            kv_group: Self::SHARED,
            causal: true,
            limit: true,
            parts: 1,
            walk: 1,
        };
        // A causal attention walks, on average, half the keys.
        let attention_flops = 2.0 * t as f64 * t as f64 * q as f64;
        let rope = QkRope {
            tokens: t,
            heads,
            dim,
            stride: qkv,
            q_at: 0,
            k_at: q,
            elem: bf,
            scales: bf,
            eps: 1e-6,
            halves: true,
            side: Side::Queries,
            turned: dim,
            position: false,
        };
        let norm = RmsNorm { tokens: t, width: w, elem: bf, weights: bf, eps: 1e-6 };

        let mut from = embeddings;
        for n in 0..self.layers() {
            let layer = format!("model.layers.{n}");
            let weight = |p: &mut Plan, name: &str, bytes: u64| p.buffer(&format!("{layer}.{name}"), bytes, Kind::Weight);
            // The layer's result: one of the states Klein reads, or the buffer of the two the layer does not read.
            let to = if self.states.contains(&(n + 1)) {
                p.buffer(&format!("states.{}", n + 1), size(t, w), Kind::Output)
            } else if from == stream[0] {
                stream[1]
            } else {
                stream[0]
            };

            let weights = weight(&mut p, "input_layernorm.weight", size(1, w));
            p.call(format!("{n}: norm"), norm.kernel(), norm.groups(), &[(from, 0), (weights, 0), (normed, 0)], 0.0);
            let parts = ["q_proj", "k_proj", "v_proj"].map(|part| format!("{layer}.self_attn.{part}.weight"));
            let weights = p.weights(&format!("{layer}.self_attn.qkv"), &parts, size(qkv, w));
            let g = Gemm::new(t, qkv, w, bf, tile);
            p.call(format!("{n}: queries, keys, values"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (qkv_buffer, 0)], flops(&g));
            let scales = [weight(&mut p, "self_attn.q_norm.weight", size(1, dim)), weight(&mut p, "self_attn.k_norm.weight", size(1, dim))];
            let binds = [(qkv_buffer, 0), (scales[0], 0), (scales[1], 0), (turns, 0)];
            p.call(format!("{n}: queries, norm and RoPE"), rope.kernel(), rope.groups(), &binds, 0.0);
            let keys = QkRope { heads: heads / Self::SHARED, side: Side::Keys, ..rope };
            p.call(format!("{n}: keys, norm and RoPE"), keys.kernel(), keys.groups(), &binds, 0.0);
            let binds = [(qkv_buffer, 0), (qkv_buffer, 0), (qkv_buffer, 0), (attended, 0), (prompt, 0)];
            p.call(format!("{n}: attention"), attention.kernel(), attention.groups(), &binds, attention_flops);
            let weights = weight(&mut p, "self_attn.o_proj.weight", size(w, q));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(t, w, q, bf, tile) };
            p.call(
                format!("{n}: attention's layer and sum"),
                g.kernel(),
                g.groups(),
                &[(attended, 0), (weights, 0), (middle, 0), (from, 0)],
                flops(&g),
            );

            let weights = weight(&mut p, "post_attention_layernorm.weight", size(1, w));
            p.call(format!("{n}: second norm"), norm.kernel(), norm.groups(), &[(middle, 0), (weights, 0), (normed, 0)], 0.0);
            let parts = ["gate_proj", "up_proj"].map(|part| format!("{layer}.mlp.{part}.weight"));
            let weights = p.weights(&format!("{layer}.mlp.gate_up"), &parts, size(2 * Self::HIDDEN, w));
            let g = Gemm { pair: Self::HIDDEN, ..Gemm::new(t, Self::HIDDEN, w, bf, half_tiles) }.cached();
            p.call(format!("{n}: the MLP, gated"), g.kernel(), g.groups(), &[(normed, 0), (weights, 0), (hidden, 0)], flops(&g));
            let weights = weight(&mut p, "mlp.down_proj.weight", size(w, Self::HIDDEN));
            let g = Gemm { plus: Some(Plus::Start), ..Gemm::new(t, w, Self::HIDDEN, bf, tile) };
            p.call(format!("{n}: second layer and sum"), g.kernel(), g.groups(), &[(hidden, 0), (weights, 0), (to, 0), (middle, 0)], flops(&g));
            from = to;
        }
        p
    }

    /// Layers the plan runs: to the last state read.
    pub fn layers(&self) -> u32 {
        self.states.iter().copied().max().unwrap_or(0)
    }

    /// The names of each layer's learnt scales of the queries and of the keys: with their values,
    /// `SingleBlock::score_bound` says whether the plan may be `bounded`.
    /// `layers`: those the plan runs.
    pub fn attention_scales(layers: u32) -> Vec<(String, String)> {
        (0..layers).map(|n| (format!("model.layers.{n}.self_attn.q_norm.weight"), format!("model.layers.{n}.self_attn.k_norm.weight"))).collect()
    }

    /// The plan's `embeddings` buffer for a prompt's ids: their rows of the model's table
    /// (`model.embed_tokens.weight`, given as its bytes).
    pub fn embeddings(ids: &[u32], table: &[u8]) -> Vec<u8> {
        let row = Self::WIDTH as usize * 2;
        ids.iter().flat_map(|id| &table[*id as usize * row..(*id as usize + 1) * row]).copied().collect()
    }

    /// The plan's `turns` buffer: for token `n` and each of a head's 64 pairs, the cos then the sin of `n` times
    /// the pair's frequency.
    pub fn turns(tokens: u32) -> Vec<f32> {
        let pairs = Self::DIM / 2;
        let mut turns = Vec::with_capacity((tokens * Self::DIM) as usize);
        for n in 0..tokens {
            for pair in 0..pairs {
                let frequency = 1.0 / Self::THETA.powf(pair as f64 / pairs as f64);
                let (sin, cos) = (n as f64 * frequency).sin_cos();
                turns.extend([cos as f32, sin as f32]);
            }
        }
        turns
    }

    /// What FLUX.2 Klein's transformer reads (`context`: tokens x 7680, bf16): each token's three states one
    /// after another, from the plan's three results as their bytes.
    pub fn context(states: [&[u8]; 3]) -> Vec<u8> {
        let row = Self::WIDTH as usize * 2;
        let tokens = states[0].len() / row;
        let mut context = Vec::with_capacity(3 * states[0].len());
        for token in 0..tokens {
            for state in states {
                context.extend_from_slice(&state[token * row..(token + 1) * row]);
            }
        }
        context
    }

    /// Bytes of bf16 as numbers, and back: for what the CPU reads of the model.
    pub fn numbers(bytes: &[u8]) -> Vec<f32> {
        bytes.as_chunks::<2>().0.iter().map(|b| from_bf16(u16::from_le_bytes(*b))).collect()
    }

    pub fn bytes(numbers: &[f32]) -> Vec<u8> {
        numbers.iter().flat_map(|v| to_bf16(*v).to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_text_encoder_is_27_layers_of_nine_kernels() {
        let plan = Qwen3 { tokens: 512, bounded: false, states: Qwen3::KLEIN }.plan();
        assert_eq!(plan.calls.len(), 27 * 9);
        // A layer's kernels are the same for every layer.
        assert_eq!(plan.kernels.len(), 8);
        let weights: Vec<_> = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).collect();
        assert_eq!(weights.len(), 27 * 8);
        assert_eq!(weights.iter().map(|b| b.tensors().len()).sum::<usize>(), 27 * 11);
        let layer = 2 * (2 * 2560 + 2 * 128 + (4096 + 2 * 1024) * 2560 + 2560 * 4096 + 3 * 9728 * 2560);
        assert_eq!(plan.bytes(Kind::Weight), 27 * layer);
        assert_eq!(
            plan.buffers.iter().filter(|b| b.kind == Kind::Output).map(|b| b.name.as_str()).collect::<Vec<_>>(),
            ["states.9", "states.18", "states.27"]
        );
        // The first token is not turned; a token's states follow each other in the context.
        let turns = Qwen3::turns(2);
        assert_eq!((turns.len(), turns[0], turns[1], turns[128], turns[129]), (256, 1.0, 0.0, 1f32.cos(), 1f32.sin()));
        let row = |v: f32| Qwen3::bytes(&vec![v; 2560]);
        let context = Qwen3::numbers(&Qwen3::context([&row(1.0), &row(2.0), &row(3.0)]));
        assert_eq!((context.len(), context[0], context[2560], context[7679]), (7680, 1.0, 2.0, 3.0));
        assert_eq!(Qwen3::numbers(&Qwen3::embeddings(&[1], &[row(5.0), row(6.0)].concat()))[0], 6.0);
        // Z-Image's: 35 layers, one state.
        let z = Qwen3 { tokens: 128, bounded: false, states: Qwen3::Z_IMAGE }.plan();
        assert_eq!(z.calls.len(), 35 * 9);
        assert_eq!(z.buffers.iter().filter(|b| b.kind == Kind::Output).map(|b| b.name.as_str()).collect::<Vec<_>>(), ["states.35"]);
    }
}
