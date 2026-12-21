//! Metal's translation of the small kernels, run on any machine: what it refuses is known without a Mac.

pub struct Shader {
    pub source: String,
    #[allow(dead_code)]
    pub grid: Option<[u32; 3]>,
    pub threads: u32,
}

#[path = "../src/metal/scalar.rs"]
mod scalar;

use diffuse_spirv::window::{Noise, Normed, PatchBytes, Spread, Turn};

#[test]
fn the_diffusion_decoder_s_small_kernels_are_translated() {
    let normed = Normed { frames: 8, rows: 8, cols: 8, width: 256, shift: true, eps: 1e-6 };
    let turn = Turn { frames: 8, rows: 8, cols: 8, heads: 4, stride: 256, at: 0, eps: 1e-6, times: 0.18, shift: None };
    let spread = Spread { frames: 4, rows: 4, cols: 4, channels: 256, time: 2, space: 2, dropped: 1, plus: true, planes: false };
    let kernels = [
        ("norm", normed.kernel()),
        ("norm without shifts", Normed { shift: false, ..normed }.kernel()),
        ("turn", turn.kernel()),
        ("turn with shifts", Turn { shift: Some((42.0, 110.0)), ..turn }.kernel()),
        ("spread", spread.kernel()),
        ("spread of planes", Spread { planes: true, dropped: 0, plus: false, ..spread }.kernel()),
        ("noise", Noise { frames: 8, rows: 8, cols: 8, width: 48 }.kernel()),
        ("bytes", PatchBytes { frames: 8, rows: 8, cols: 8 }.kernel()),
    ];
    let refused: Vec<String> = kernels
        .iter()
        .filter_map(|(name, kernel)| match scalar::translate(kernel) {
            Ok(shader) => (!shader.source.contains("kernel void compute") || shader.threads != kernel.needs.threads).then(|| name.to_string()),
            Err(why) => Some(format!("{name}: {why}")),
        })
        .collect();
    assert!(refused.is_empty(), "{refused:#?}");
}
