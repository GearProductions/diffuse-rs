//! FLUX 3 Image Klein's transformer (black-forest-labs/flux-3-image-klein, `src/flux3/dit.py`), as a plan.
//!
//! One kind of block throughout, and it is FLUX.2's single-stream block number for number: a norm with the
//! timestep's shift and scale, one layer to queries, keys, values and the MLP's gated pairs, attention, and one
//! layer over the attention's result and the MLP's hidden numbers, gated and added to the block's input. The
//! file holds that as six tensors a block (`q_proj`, `k_proj`, `v_proj`, `mlp_in`; `attn_out`, `mlp_out`), which
//! are joined at load into the two layers FLUX.2's kernels read (`SingleBlock`).
//!
//! What differs is who attends to whom and whose modulation a token gets. The first 5 blocks are a set for the
//! image and a set for the text, each attending within itself; the 28 that follow run over both together. The
//! image's tokens are modulated by the timestep, the text's by timestep 0, each through layers of its own
//! (`early_stream_modulations`, `single_stream_modulations`). A model distilled to jump (a "flow map") adds the
//! time the step lands on to both.
//!
//! Reference images (the model's `image_cond` tokens) are not laid out yet: a prompt alone.

use crate::flux2::{self, Part, SingleBlock, Slot, TimeIn, to_bf16};
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_spirv::rows::{Guided, Norm};

/// FLUX 3 Image Klein's transformer at a size: one pass from noisy latents, the prompt's states and a timestep
/// to the predicted velocity.
#[derive(Clone, Copy, Debug)]
pub struct Klein3 {
    /// Text tokens (the prompt padded as the text encoder pads it) and image tokens: any numbers from 128 up.
    pub txt: u32,
    pub img: u32,
    /// Passes run together on the same latents and timestep, each with its own prompt: 1, or 2 for a guided
    /// step (the empty prompt and the prompt).
    pub batch: u32,
    pub bounded: bool,
    /// For a sampling of so many steps: the plan ends with the step itself and holds every step's vectors
    /// (see `flux2::Klein::sampling`).
    pub sampling: Option<u32>,
}

impl Klein3 {
    pub const WIDTH: u32 = 3072;
    pub const HEADS: u32 = 24;
    pub const DIM: u32 = 128;
    /// Numbers of a latent token, and of a text token as the text encoder gives it (eight hidden states of 2560).
    pub const LATENT: u32 = 128;
    pub const CONTEXT: u32 = 20480;
    /// Blocks each kind of token goes through alone, then blocks over all of them.
    pub const EARLY: u32 = 5;
    pub const SINGLE: u32 = 28;
    pub const AXES: [u32; 4] = [32, 32, 32, 32];
    pub const THETA: f64 = 10000.0;
    /// An image token's row and column count half along their axes.
    pub const IMAGE_PLACE_SCALE: f32 = 0.5;
    /// Rows of the buffer a step's vectors are given in (a product takes at least a tile of rows): row 0 is the
    /// image tokens' vector after its `silu`, row 1 the text tokens'; the others are 0.
    pub const VEC_ROWS: u32 = 128;
    pub const STEP_ROW: u64 = flux2::Klein::STEP_ROW;
    pub const VEC_STEP: u64 = Self::VEC_ROWS as u64 * Self::WIDTH as u64 * 2;

    /// The names of a block's tensors in the model's file, under the block's own name (`single_blocks.3`): the
    /// four the first layer is made of, the two the second is, and the scales of the queries' and keys' norms.
    pub fn block_weights(block: &str) -> ([String; 4], [String; 2], [String; 2]) {
        let of = |name: &str| format!("{block}.{name}");
        (
            ["q_proj.weight", "k_proj.weight", "v_proj.weight", "mlp_in.weight"].map(of),
            ["attn_out.weight", "mlp_out.weight"].map(of),
            ["norm.query_norm.scale", "norm.key_norm.scale"].map(of),
        )
    }

    /// Every block's name in the model's file, in the order they run: for each of the first 5, the image's then
    /// the text's; then the 28 over both.
    pub fn blocks() -> Vec<String> {
        let early = (0..Self::EARLY).flat_map(|n| [format!("content_mode_blocks.image.{n}"), format!("txt_mode_blocks.{n}")]);
        early.chain((0..Self::SINGLE).map(|n| format!("single_blocks.{n}"))).collect()
    }

    /// The plan. Given before a run: `latents` (img x 128, read by every pass of the batch), `context` (for each
    /// pass, txt x 20480), `vec` (see `VEC_ROWS`) and `turns` (a token's pairs of cos and sin, image tokens
    /// first); the result is `prediction` (for each pass, img x 128). All bf16 but the turns. In the buffers
    /// written on the way a pass's tokens follow each other, the image's first.
    pub fn plan(&self) -> Plan {
        let (w, dim, txt, img, batch) = (Self::WIDTH, Self::DIM, self.txt, self.img, self.batch);
        let (t, all) = (img + txt, batch * (img + txt));
        assert!(batch >= 1 && txt >= 128 && img >= 128, "a block of 128 tokens must fit the text and the image");
        let bf = Elem::Bf16;
        let tile = Tiling::workgroup(128, 128, 128, 64);
        let rows_of = |rows: u32, numbers: u32| rows as u64 * numbers as u64 * 2;
        let flops = |g: &Gemm| 2.0 * g.m as f64 * g.n as f64 * g.k as f64;

        let mut p = Plan::new();
        let latents = p.buffer("latents", rows_of(img, Self::LATENT), Kind::Input);
        let context = p.buffer("context", rows_of(batch * txt, Self::CONTEXT), Kind::Input);
        let steps = self.sampling.unwrap_or(1);
        let vec = p.buffer("vec", rows_of(steps * Self::VEC_ROWS, w), Kind::Input);
        let turns = p.buffer("turns", t as u64 * dim as u64 * 4, Kind::Input);
        let (a, b) = (p.buffer("tokens.a", rows_of(all, w), Kind::Scratch), p.buffer("tokens.b", rows_of(all, w), Kind::Scratch));
        let normed = p.buffer("normed", rows_of(all, w), Kind::Scratch);
        // (An attention reads whole blocks of keys: past the last token of the image, of the text or of a pass, to
        // the end of the last block it walks. After the image that is the text's rows first.)
        let slack = SingleBlock::key_slack(img).saturating_sub(txt).max(SingleBlock::key_slack(txt)).max(SingleBlock::key_slack(t));
        let qkv = p.buffer("qkv", rows_of(all + slack, 3 * w), Kind::Scratch);
        p.zeros_from(qkv, rows_of(all, 3 * w));
        let joined = p.buffer("joined", rows_of(all, 4 * w), Kind::Scratch);
        let prediction = p.buffer("prediction", rows_of(batch * img, Self::LATENT), Kind::Output);
        let weight = |p: &mut Plan, name: &str, outs: u32, ins: u32| p.buffer(name, rows_of(outs, ins), Kind::Weight);

        // The modulations, each a layer over the step's vectors: its row 0 is the image tokens', its row 1 the
        // text tokens' (every layer is computed for both rows, and each kind of token reads its own).
        let mut mods = [(0usize, 0u64); 5];
        let layers = [
            ("mods.early.image", "early_stream_modulations.image.lin.weight", 3 * w, 0),
            ("mods.early.txt", "early_stream_modulations.txt.lin.weight", 3 * w, 1),
            ("mods.single.image", "single_stream_modulations.image.lin.weight", 3 * w, 0),
            ("mods.single.txt", "single_stream_modulations.txt.lin.weight", 3 * w, 1),
            ("mods.final", "final_layer.image.adaLN_modulation.1.weight", 2 * w, 0),
        ];
        for (i, (name, file, n, row)) in layers.into_iter().enumerate() {
            let buffer = p.buffer(name, rows_of(Self::VEC_ROWS, n), Kind::Scratch);
            let weights = weight(&mut p, file, n, w);
            let g = Gemm::new(Self::VEC_ROWS, n, w, bf, tile);
            p.call(name, g.kernel(), g.groups(), &[(vec, 0), (weights, 0), (buffer, 0)], 0.0);
            mods[i] = (buffer, rows_of(row, n));
        }
        let [early_image, early_txt, single_image, single_txt, last] = mods;

        // Image and text into tokens: a pass's image rows, then its text's.
        let (image_in, text_in) = (Gemm::new(img, w, Self::LATENT, bf, tile), Gemm::new(txt, w, Self::CONTEXT, bf, tile));
        let (image_weights, text_weights) =
            (weight(&mut p, "emb_in.image.weight", w, Self::LATENT), weight(&mut p, "txt_in.weight", w, Self::CONTEXT));
        for s in 0..batch {
            let binds = [(latents, 0), (image_weights, 0), (a, rows_of(s * t, w))];
            p.call(format!("image in, pass {s}"), image_in.kernel(), image_in.groups(), &binds, flops(&image_in));
            let binds = [(context, rows_of(s * txt, Self::CONTEXT)), (text_weights, 0), (a, rows_of(s * t + img, w))];
            p.call(format!("text in, pass {s}"), text_in.kernel(), text_in.groups(), &binds, flops(&text_in));
        }

        // A block's kernels at the four sizes they run at: the image's tokens, the text's, a pass's, all.
        let block = |tokens: u32| {
            SingleBlock {
                tokens,
                width: w,
                heads: Self::HEADS,
                bounded: self.bounded,
                f8: false,
                eight: crate::flux2::Eight::Floats,
                int8_scores: false,
            }
            .parts()
        };
        let (of_image, of_text, of_pass, of_all) = (block(img), block(txt), block(t), block(all));
        // A block's weights: the first layer's four tensors one after another, the second's two side by side.
        let weights_of = |p: &mut Plan, name: &str| -> [usize; 4] {
            let (first, second, scales) = Self::block_weights(name);
            [
                p.weights(&format!("{name}.first"), &first, rows_of(9 * w, w)),
                p.weights_beside(&format!("{name}.second"), &second, rows_of(w, 4 * w), w),
                p.buffer(&scales[0], dim as u64 * 2, Kind::Weight),
                p.buffer(&scales[1], dim as u64 * 2, Kind::Weight),
            ]
        };
        // One of a block's kernels over the rows that start at `first`: `from` and `to` are the tokens' buffers,
        // `turns_at` the first of those rows' turns.
        struct Rows {
            first: u32,
            mods: (usize, u64),
            turns_at: u32,
        }
        let run = |p: &mut Plan, label: String, part: &Part, weights: [usize; 4], from: usize, to: usize, rows: Rows| {
            let binds: Vec<(usize, u64)> = part
                .buffers
                .iter()
                .map(|slot| match slot {
                    Slot::Input => (from, rows_of(rows.first, w)),
                    Slot::Output => (to, rows_of(rows.first, w)),
                    Slot::Normed => (normed, rows_of(rows.first, w)),
                    Slot::Qkv => (qkv, rows_of(rows.first, 3 * w)),
                    Slot::Joined => (joined, rows_of(rows.first, 4 * w)),
                    Slot::Mods => rows.mods,
                    Slot::Turns => (turns, rows.turns_at as u64 * dim as u64 * 4),
                    Slot::First => (weights[0], 0),
                    Slot::Second => (weights[1], 0),
                    Slot::QueryScale => (weights[2], 0),
                    Slot::KeyScale => (weights[3], 0),
                    Slot::FirstScales
                    | Slot::SecondScales
                    | Slot::Codes
                    | Slot::CodeScales
                    | Slot::QkCodes
                    | Slot::QueryCodeScales
                    | Slot::KeyCodeScales => unreachable!("FLUX 3's blocks are in bf16"),
                })
                .collect();
            p.call(label, part.kernel.clone(), part.groups, &binds, part.flops);
        };

        // The first blocks: the image's tokens through the image's block, the text's through the text's, each
        // attending within itself. Read from one buffer of tokens, written to the other.
        let (mut from, mut to) = (a, b);
        for n in 0..Self::EARLY {
            let (image, text) = (weights_of(&mut p, &format!("content_mode_blocks.image.{n}")), weights_of(&mut p, &format!("txt_mode_blocks.{n}")));
            for s in 0..batch {
                for part in &of_image {
                    let rows = Rows { first: s * t, mods: early_image, turns_at: 0 };
                    run(&mut p, format!("{n} image {s}: {}", part.name), part, image, from, to, rows);
                }
                for part in &of_text {
                    let rows = Rows { first: s * t + img, mods: early_txt, turns_at: img };
                    run(&mut p, format!("{n} text {s}: {}", part.name), part, text, from, to, rows);
                }
            }
            (from, to) = (to, from);
        }

        // The blocks over image and text together. The norm and the last layer take each kind of token with its
        // own modulation; the two products of the first layer run over all the passes' rows at once; the
        // queries' and keys' kernel and the attention over a pass's.
        for n in 0..Self::SINGLE {
            let weights = weights_of(&mut p, &format!("single_blocks.{n}"));
            let kinds = |s: u32| [(&of_image, s * t, single_image), (&of_text, s * t + img, single_txt)];
            for s in 0..batch {
                for (parts, first, mods) in kinds(s) {
                    run(&mut p, format!("{n}: {}", parts[0].name), &parts[0], weights, from, to, Rows { first, mods, turns_at: 0 });
                }
            }
            run(&mut p, format!("{n}: {}", of_all[1].name), &of_all[1], weights, from, to, Rows { first: 0, mods: single_image, turns_at: 0 });
            for s in 0..batch {
                for part in &of_pass[2..4] {
                    run(
                        &mut p,
                        format!("{n}: {}, pass {s}", part.name),
                        part,
                        weights,
                        from,
                        to,
                        Rows { first: s * t, mods: single_image, turns_at: 0 },
                    );
                }
            }
            run(&mut p, format!("{n}: {}", of_all[4].name), &of_all[4], weights, from, to, Rows { first: 0, mods: single_image, turns_at: 0 });
            for s in 0..batch {
                for (parts, first, mods) in kinds(s) {
                    run(&mut p, format!("{n}: {}", parts[5].name), &parts[5], weights, from, to, Rows { first, mods, turns_at: 0 });
                }
            }
            (from, to) = (to, from);
        }

        // The image's tokens, normed with the last shift and scale, to a latent's numbers.
        let norm = Norm { tokens: img, width: w, elem: bf, mods: bf, shift_at: 0, scale_at: w, eps: 1e-6 };
        let g = Gemm::new(img, Self::LATENT, w, bf, tile);
        let weights = weight(&mut p, "final_layer.image.linear.weight", Self::LATENT, w);
        for s in 0..batch {
            let rows = rows_of(s * t, w);
            p.call(format!("last norm, shift and scale, pass {s}"), norm.kernel(), norm.groups(), &[(from, rows), last, (normed, rows)], 0.0);
            let binds = [(normed, rows), (weights, 0), (prediction, rows_of(s * img, Self::LATENT))];
            p.call(format!("last layer, pass {s}"), g.kernel(), g.groups(), &binds, flops(&g));
        }

        // A sampling's step, as FLUX.2 Klein's: the latents kept in floats move along the prediction (the guided
        // one of two passes, or one pass's own) and are written as the next pass's input.
        if self.sampling.is_some() {
            assert!(batch <= 2, "a step has one pass, or two for guidance: the empty prompt's, then the prompt's");
            let state = p.buffer("state", img as u64 * Self::LATENT as u64 * 4, Kind::Input);
            let rows = p.buffer("steps", steps as u64 * Self::STEP_ROW, Kind::Input);
            let step = Guided { numbers: img * Self::LATENT, elem: bf, passes: batch };
            let name = if batch == 2 { "guided step" } else { "step" };
            p.call(name, step.kernel(), step.groups(), &[(prediction, 0), (state, 0), (latents, 0), (rows, 0)], 0.0);
        }
        p
    }

    /// The timesteps of a sampling in `steps` steps, from 1 (noise) to 0 (the image): evenly spaced, then moved
    /// towards the noise by `alpha`, whatever the image's size. The published code samples with 16 (since 17
    /// October 2026; 6.93 before, which the model's page still names).
    pub fn schedule(steps: u32, alpha: f64) -> Vec<f64> {
        (0..=steps)
            .map(|i| {
                let u = 1.0 - i as f64 / steps as f64;
                alpha * u / (1.0 + (alpha - 1.0) * u)
            })
            .collect()
    }

    /// The tokens' places for an image of `rows` x `cols` latent tokens and a prompt of `txt` tokens, image
    /// first: (time, row, column, position in the text), an image token's row and column halved.
    pub fn places(rows: u32, cols: u32, txt: u32) -> Vec<[f32; 4]> {
        let scale = Self::IMAGE_PLACE_SCALE;
        let image = (0..rows).flat_map(|r| (0..cols).map(move |c| [0.0, r as f32 * scale, c as f32 * scale, 0.0]));
        image.chain((0..txt).map(|l| [0.0, 0.0, 0.0, l as f32])).collect()
    }

    /// Each token's turns for RoPE, as the plan's `turns` buffer holds them.
    pub fn turns(places: &[[f32; 4]]) -> Vec<f32> {
        flux2::turns(places, Self::AXES, Self::THETA)
    }
}

/// The model's layers that make a step's times the vectors every modulation is computed from: `time_in`, and for
/// a model distilled to jump, `ref_time_in` for the time the step lands on.
pub struct Times {
    time: TimeIn,
    jump: Option<TimeIn>,
}

impl Times {
    /// From the two layers of `time_in` as their bf16 bytes, and those of `ref_time_in` where the file has them.
    pub fn new(time_in: [&[u8]; 2], ref_time_in: Option<[&[u8]; 2]>) -> Times {
        Times { time: TimeIn::new(time_in[0], time_in[1]), jump: ref_time_in.map(|layers| TimeIn::new(layers[0], layers[1])) }
    }

    /// Whether the model jumps: its steps then say where they land.
    pub fn jumps(&self) -> bool {
        self.jump.is_some()
    }

    /// The plan's `vec` buffer for a step from `timestep` (1 at pure noise) that lands on `lands`: the image
    /// tokens' vector is the timestep's, the text tokens' timestep 0's, and a model that jumps adds the landing
    /// time's vector to both; each after the `silu` the modulations start with, rounded to bf16 where the
    /// reference implementation rounds.
    pub fn vec(&self, timestep: f32, lands: f32) -> Vec<u8> {
        let w = Klein3::WIDTH as usize;
        let jump = self.jump.as_ref().map(|layers| layers.embedded(lands));
        let mut bytes = vec![0u8; Klein3::VEC_ROWS as usize * w * 2];
        for (row, time) in [timestep, 0.0].into_iter().enumerate() {
            let vector = self.time.embedded(time);
            for (i, to) in bytes[row * w * 2..(row + 1) * w * 2].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                // (The sum of two bf16 is rounded to one, as the reference's is.)
                let v = jump.as_ref().map_or(vector[i], |jump| flux2::from_bf16(to_bf16(vector[i] + jump[i])));
                *to = to_bf16(TimeIn::silu(v)).to_le_bytes();
            }
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn klein_3_s_transformer_is_laid_out_whole() {
        let plan = Klein3 { txt: 240, img: 1024, batch: 1, bounded: false, sampling: None }.plan();
        // 5 modulations, 2 inputs, 5 x 2 early blocks of 6 kernels, 28 blocks of 8 runs (two norms, two last
        // layers), the last norm and layer.
        assert_eq!(plan.calls.len(), 5 + 2 + 5 * 2 * 6 + 28 * 8 + 2);
        // The published file's tensors but those of reference images (5 blocks, two modulations, an input) and
        // the timestep's layers, which the CPU reads: 38 blocks of 8, 5 modulations, 2 inputs, the last layer.
        let tensors: usize = plan.buffers.iter().filter(|b| b.kind == Kind::Weight).map(|b| b.tensors().len()).sum();
        assert_eq!(tensors, 38 * 8 + 5 + 2 + 1);
        let (w, block) = (3072u64, 13 * 3072u64 * 3072 + 2 * 128);
        let numbers = 38 * block + 4 * 3 * w * w + 2 * w * w + 128 * w + w * 128 + w * 20480;
        assert_eq!(plan.bytes(Kind::Weight), 2 * numbers);
        // With the reference images' tensors and the timestep's, that is the published base model's count.
        assert_eq!(numbers + 5 * block + 2 * 3 * w * w + w * 128 + w * 256 + w * w, 5_538_458_368);
        // A guided sampling's plan runs every per-pass kernel twice and ends with the step.
        let guided = Klein3 { txt: 240, img: 1024, batch: 2, bounded: false, sampling: Some(50) }.plan();
        assert_eq!(guided.calls.len(), 5 + 4 + 5 * 4 * 6 + 28 * (4 + 1 + 4 + 1 + 4) + 4 + 1);
        assert_eq!(guided.calls.last().unwrap().label, "guided step");
    }

    #[test]
    fn the_schedule_runs_from_noise_to_the_image() {
        let s = Klein3::schedule(16, 16.0);
        assert_eq!((s.len(), s[0], s[16]), (17, 1.0, 0.0));
        assert!(s.windows(2).all(|p| p[1] < p[0]));
        // Halfway along, alpha 16 is still close to the noise: 16 * 0.5 / (1 + 15 * 0.5).
        assert!((s[8] - 8.0 / 8.5).abs() < 1e-12);
    }

    #[test]
    fn places_put_the_image_first_and_halve_its_rows_and_columns() {
        let p = Klein3::places(2, 3, 2);
        assert_eq!(p.len(), 8);
        assert_eq!(p[5], [0.0, 0.5, 1.0, 0.0]);
        assert_eq!(p[7], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(Klein3::turns(&p).len(), 8 * 128);
    }
}
