//! MLX affine Q4, 64 values per (scale, bias). The large matrices stay
//! compressed. Plans reuse one BF16 scratch matrix for the next projection.
use anyhow::{Context, Result, ensure};
use diffuse_spirv::{
    Elem, Kb, Kernel,
    plan::{Kind, Plan},
};
use diffuse_weights::{Dtype, WeightFile};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(crate) struct Affine(HashSet<String>);
impl Affine {
    pub fn from_file(file: &WeightFile) -> Result<Self> {
        if !file.metadata().get("diffuse.quantization").is_some_and(|s| s == "affine4-64") {
            return Ok(Self::default());
        }
        let mut packed = HashSet::new();
        for t in file.tensors().filter(|t| t.dtype == Dtype::U32 && t.name.ends_with(".weight")) {
            let base = t.name.trim_end_matches(".weight");
            ensure!(t.shape.len() == 2 && t.shape[1].is_multiple_of(8), "invalid affine matrix {base}");
            for suffix in ["scales", "biases"] {
                let p = file.get(&format!("{base}.{suffix}")).with_context(|| format!("missing {base}.{suffix}"))?;
                ensure!(p.dtype == Dtype::BF16 && p.shape == [t.shape[0], t.shape[1] / 8], "wrong affine parameters for {base}");
            }
            packed.insert(t.name.clone());
        }
        ensure!(!packed.is_empty(), "no Q4 matrices");
        Ok(Self(packed))
    }

    pub fn used(&self) -> bool {
        !self.0.is_empty()
    }

    pub fn plan(&self, plan: Plan) -> Result<Plan> {
        Ok(self.plan_with_offsets(plan)?.0)
    }

    /// Map the original call boundaries to the packed plan. A projection
    /// can expand to an unpack and a product, or stay a single fused call.
    pub fn plan_with_offsets(&self, mut plan: Plan) -> Result<(Plan, Vec<usize>)> {
        if !self.used() {
            return Ok((plan, Vec::new()));
        }
        let mut widths = HashMap::new();
        let mut largest = 0;
        for i in 0..plan.buffers.len() {
            let space = &plan.buffers[i];
            if space.kind != Kind::Weight || !space.tensors().iter().any(|name| self.0.contains(*name)) {
                continue;
            }
            let bytes = space.bytes;
            let name = space.name.clone();
            let parts = space.tensors();
            ensure!(space.rows == 0 && parts.iter().all(|n| self.0.contains(*n)) && bytes.is_multiple_of(4096), "unsupported packed weight {name}");
            let params = |suffix: &str| parts.iter().map(|n| format!("{}.{suffix}", n.trim_end_matches(".weight"))).collect::<Vec<_>>();
            let (scales, biases) = (params("scales"), params("biases"));
            let scale = plan.weights(&format!("{name}.q4_scale"), &scales, bytes / 64);
            let bias = plan.weights(&format!("{name}.q4_bias"), &biases, bytes / 64);
            plan.buffers[i].bytes = bytes / 4;
            largest = largest.max(bytes);
            widths.insert(i, (scale, bias, bytes));
        }
        ensure!(largest > 0, "no affine weight in this plan");
        let wide = plan.buffer("affine.wide", largest, Kind::Scratch);
        let mut kernels = HashMap::new();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let mut fused = HashMap::new();
        let mut offsets = Vec::with_capacity(plan.calls.len() + 1);
        for mut call in std::mem::take(&mut plan.calls) {
            offsets.push(plan.calls.len());
            // Short products read a weight tile only once. Unpack directly
            // inside the product, leaving the full scratch matrix untouched.
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(&(w, 0)) = call.binds.get(1)
                && let Some(&(scale, bias, bytes)) = widths.get(&w)
                && let Some(&diffuse_spirv::Matrix::Product(g)) = plan.kernels[call.kernel].matrix.as_deref()
                && g.m == 128
                && g.n.is_multiple_of(32)
                && g.k.is_multiple_of(128)
                && g.k <= 65535
                && g.conv.is_none()
                && g.a == Elem::Bf16
                && g.w == Elem::Bf16
                && g.w_at == 0
                && g.pair == 0
                && bytes == 2 * g.n as u64 * g.k as u64
            {
                call.kernel = *fused.entry(call.kernel).or_insert_with(|| {
                    let mut kernel = plan.kernels[call.kernel].clone();
                    kernel.matrix = Some(Box::new(diffuse_spirv::Matrix::Affine4(g)));
                    kernel.buffers += 2;
                    kernel.words.clear();
                    kernel.ptx = None;
                    plan.kernels.push(kernel);
                    plan.kernels.len() - 1
                });
                call.binds.extend([(scale, 0), (bias, 0)]);
                plan.calls.push(call);
                continue;
            }
            let mut used = false;
            for (b, at) in &mut call.binds {
                if let Some(&(scale, bias, bytes)) = widths.get(b) {
                    ensure!(!used && *at == 0, "unexpected affine binding in {}", call.label);
                    let kernel = kernels.entry(bytes).or_insert_with(widen);
                    plan.call(
                        format!("{}: Q4 to BF16", call.label),
                        kernel.clone(),
                        [(bytes / 4096) as u32, 1, 1],
                        &[(*b, 0), (scale, 0), (bias, 0), (wide, 0)],
                        0.,
                    );
                    *b = wide;
                    used = true;
                }
            }
            plan.calls.push(call);
        }
        offsets.push(plan.calls.len());
        Ok((plan, offsets))
    }
}

// One word of eight 4-bit values per thread. In each group of eight threads
// the scale and bias are shared. MLX packs the first value in the low bits.
fn widen() -> Kernel {
    let mut kb = Kb::new(256);
    let packed = kb.storage(Elem::U32, true);
    let scales = kb.storage(Elem::Bf16, true);
    let biases = kb.storage(Elem::Bf16, true);
    let out = kb.storage(Elem::Bf16, false);
    let (block, lane, threads) = (kb.workgroup_id(0), kb.local_index(), kb.cu(256));
    let base = kb.mul(block, threads);
    let idx = kb.add(base, lane);
    let eight = kb.cu(8);
    let group = kb.udiv(idx, eight);
    let bits = kb.load_u32(packed, idx);
    let (s, b) = (kb.load(scales, group), kb.load(biases, group));
    let first = kb.mul(idx, eight);
    let mask = kb.cu(15);
    for j in 0..8 {
        let shift = kb.cu(4 * j);
        let data = kb.ushr(bits, shift);
        let value = kb.band(data, mask);
        let value = kb.u2f(value);
        let scaled = kb.fmul(value, s);
        let result = kb.fadd(scaled, b);
        let j = kb.cu(j);
        let at = kb.add(first, j);
        kb.store(out, at, result);
    }
    kb.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use diffuse_spirv::rows::Add;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn fused_affine_product_matches_cpu_with_bias_and_residual() -> Result<()> {
        use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
        let gpu = diffuse_vk::Gpu::open()?;
        let mut p = Plan::new();
        let g = Gemm { bias: true, plus: Some(Plus::Start), ..Gemm::new(128, 128, 256, Elem::Bf16, Tiling::workgroup(128, 128, 128, 32)) };
        let x = p.buffer("x", 128 * 256 * 2, Kind::Input);
        let w = p.buffer("w.weight", 128 * 256 * 2, Kind::Weight);
        let y = p.buffer("y", 128 * 128 * 2, Kind::Scratch);
        let res = p.buffer("res", 128 * 128 * 2, Kind::Input);
        let bias = p.buffer("bias", 128 * 2, Kind::Input);
        p.call("short", g.kernel(), g.groups(), &[(x, 0), (w, 0), (y, 0), (res, 0), (bias, 0)], 0.);
        let p = Affine(["w.weight".to_owned()].into()).plan(p)?;
        assert_eq!(p.calls.len(), 1);
        let loaded = gpu.load(p)?;
        let bf = |v: i32| half::bf16::from_f32(v as f32).to_le_bytes();
        let input = |i: usize| (i % 7) as i32 - 3;
        let scale = |i: usize| (i % 3) as i32 + 1;
        let shift = |i: usize| (i % 17) as i32 - 9;
        let packed: Vec<u8> = (0..128 * 128).map(|i| (i * 37 + i / 131) as u8).collect();
        gpu.fill(&loaded, "w.weight", &packed)?;
        gpu.fill(&loaded, "w.weight.q4_scale", &(0..512).map(scale).flat_map(bf).collect::<Vec<_>>())?;
        gpu.fill(&loaded, "w.weight.q4_bias", &(0..512).map(shift).flat_map(bf).collect::<Vec<_>>())?;
        gpu.fill(&loaded, "x", &(0..128 * 256).map(input).flat_map(bf).collect::<Vec<_>>())?;
        gpu.fill(&loaded, "res", &bf(-3).repeat(128 * 128))?;
        gpu.fill(&loaded, "bias", &(0..128).flat_map(bf).collect::<Vec<_>>())?;
        gpu.run_plan(&loaded, 0..1, 1)?;
        for (i, &value) in gpu.read(&loaded, "y")?.as_chunks::<2>().0.iter().enumerate() {
            let (row, col) = (i / 128, i % 128);
            let mut sum = col as i32 - 3;
            for k in 0..256 {
                let j = col * 256 + k;
                let code = (packed[j / 2] >> (4 * (j % 2))) & 15;
                sum += input(row * 256 + k) * (i32::from(code) * scale(j / 64) + shift(j / 64));
            }
            assert_eq!(value, bf(sum), "element {i}");
        }
        Ok(())
    }

    #[test]
    fn one_expansion_buffer_and_one_unpack_before_each_read() -> Result<()> {
        let mut p = Plan::new();
        let a = p.weights("pair", &["a.weight".into(), "b.weight".into()], 8192);
        let b = p.buffer("c.weight", 8192, Kind::Weight);
        let x = p.buffer("x", 8192, Kind::Scratch);
        let add = Add { tokens: 32, width: 128, elem: Elem::Bf16 };
        for weight in [a, b, a] {
            p.call("read", add.kernel(), add.groups(), &[(x, 0), (weight, 0), (x, 0)], 0.);
        }
        let affine = Affine(["a.weight", "b.weight", "c.weight"].map(String::from).into());
        let (p, offsets) = affine.plan_with_offsets(p)?;
        assert_eq!(offsets, [0, 2, 4, 6]);
        let wide = p.find("affine.wide").unwrap();
        assert_eq!(p.buffers[wide].bytes, 8192);
        assert_eq!(p.buffers[a].bytes, 2048);
        assert_eq!(p.buffers[p.find("pair.q4_scale").unwrap()].tensors(), ["a.scales", "b.scales"]);
        assert_eq!(p.calls.len(), 6);
        for (pair, weight) in p.calls.as_chunks::<2>().0.iter().zip([a, b, a]) {
            assert_eq!(pair[0].groups, [2, 1, 1]);
            assert_eq!(pair[0].binds[0], (weight, 0));
            assert_eq!(pair[0].binds[3], (wide, 0));
            assert_eq!(pair[1].binds[1], (wide, 0));
        }
        Ok(())
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn affine_nibbles_match_cpu() -> Result<()> {
        let gpu = diffuse_vk::Gpu::open()?;
        let mut p = Plan::new();
        let inputs = ["codes", "scale", "bias", "result"];
        let binds = std::array::from_fn::<_, 4, _>(|i| (p.buffer(inputs[i], [1024, 64, 64, 4096][i], Kind::Scratch), 0));
        p.call("widen", widen(), [1, 1, 1], &binds, 0.);
        let loaded = gpu.load(p)?;
        gpu.fill(&loaded, "codes", &(0u8..=255).cycle().take(1024).collect::<Vec<_>>())?;
        let halves = |v: f32| half::bf16::from_f32(v).to_le_bytes();
        gpu.fill(&loaded, "scale", &halves(0.5).repeat(32))?;
        gpu.fill(&loaded, "bias", &(0..32).flat_map(|i| halves(i as f32 - 8.)).collect::<Vec<_>>())?;
        gpu.run_plan(&loaded, 0..1, 1)?;
        let bytes = gpu.read(&loaded, "result")?;
        for (i, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let code = ((i / 2) >> (4 * (i % 2))) & 15;
            assert_eq!(*pair, halves(code as f32 * 0.5 + (i / 64) as f32 - 8.));
        }
        Ok(())
    }
}
