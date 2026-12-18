//! Whether a product adding into its own start gives the same result every time: one gated product with a bias
//! (LTX-2.5's layers after its attentions), run from the same buffers again and again, in place and not, at the
//! sizes of LTX-2.5's two stages. Prints how many different results each made, and whether in place and into
//! another buffer agree. (It found the panels' spare workgroups moved back onto a last block, which added a sum
//! to a stream more than once when they did not run at the same moment: `Gemm::cached`.)
//!
//! Then a product of more blocks of rows than one dispatch takes, against two products that each fit one.
//!
//!   gemm_race [runs]

use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Gemm, Plus, Tiling};
use diffuse_spirv::plan::{Kind, Plan};
use diffuse_vk::Gpu;
use std::collections::HashSet;

/// Numbers that look like a stream's (bf16 bytes), from a seed.
fn numbers(count: usize, seed: u64, size: f32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .flat_map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let v = ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * size;
            diffuse_models::flux2::to_bf16(v).to_le_bytes()
        })
        .collect()
}

fn main() -> Result<()> {
    let runs: usize = std::env::args().nth(1).map(|v| v.parse()).transpose()?.unwrap_or(12);
    let gpu = Gpu::open()?;
    println!("{} (driver {}), {runs} runs each", gpu.caps.name, gpu.caps.driver);
    let (n, k) = (4096u32, 4096u32);
    // The first two cases' results: in place and into another buffer, the same product.
    let mut firsts: Vec<Vec<u8>> = Vec::new();
    let (workgroup, subgroup) = (Tiling::workgroup(128, 128, 128, 64), Tiling::subgroup(2, 2, 16));
    for (m, in_place, bias, tiling, tiles) in [
        (2688, true, true, workgroup, "workgroup"),
        (2688, false, true, workgroup, "workgroup"),
        (2688, true, false, workgroup, "workgroup"),
        (768, true, true, workgroup, "workgroup"),
        (1536, true, true, workgroup, "workgroup"),
        (2048, true, true, workgroup, "workgroup"),
        (4096, true, true, workgroup, "workgroup"),
        (2688, true, true, subgroup, "subgroup"),
        (768, true, true, subgroup, "subgroup"),
    ] {
        let g = Gemm { bias, plus: Some(Plus::Gated(0)), ..Gemm::new(m, n, k, Elem::Bf16, tiling) };
        let mut p = Plan::new();
        let a = p.buffer("a", m as u64 * k as u64 * 2, Kind::Input);
        let w = p.buffer("w", n as u64 * k as u64 * 2, Kind::Input);
        let stream = p.buffer("stream", m as u64 * n as u64 * 2, Kind::Input);
        let out = if in_place { stream } else { p.buffer("out", m as u64 * n as u64 * 2, Kind::Output) };
        let gates = p.buffer("gates", n as u64 * 2, Kind::Input);
        let mut binds = vec![(a, 0), (w, 0), (out, 0), (stream, 0), (gates, 0)];
        if bias {
            binds.push((p.buffer("bias", n as u64 * 2, Kind::Input), 0));
        }
        p.call("product", g.kernel(), g.groups(), &binds, 0.0);
        let loaded = gpu.load(p)?;
        let start = numbers((m * n) as usize, 3, 4.0);
        gpu.fill(&loaded, "a", &numbers((m * k) as usize, 1, 2.0))?;
        gpu.fill(&loaded, "w", &numbers((n * k) as usize, 2, 0.02))?;
        gpu.fill(&loaded, "gates", &numbers(n as usize, 4, 1.0))?;
        if bias {
            gpu.fill(&loaded, "bias", &numbers(n as usize, 5, 0.5))?;
        }
        let (mut seen, mut restored) = (HashSet::new(), 0);
        let mut results = Vec::new();
        for _ in 0..runs {
            gpu.fill(&loaded, "stream", &start)?;
            // (The restore itself, read back.)
            restored += (gpu.read(&loaded, "stream")? == start) as usize;
            gpu.run_plan(&loaded, 0..1, 1)?;
            let result = gpu.read(&loaded, if in_place { "stream" } else { "out" })?;
            if seen.insert(result.clone()) {
                results.push(result);
            }
        }
        if firsts.len() < 2 {
            firsts.push(results[0].clone());
            if firsts.len() == 2 {
                println!("    in place and into another buffer: {}", if firsts[0] == firsts[1] { "the same, bit for bit" } else { "DIFFERENT" });
            }
        }
        // How the different results differ from the first: places, the largest difference, and where they are.
        let value = |b: &[u8], i: usize| diffuse_models::flux2::from_bf16(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]));
        for other in results.iter().skip(1).take(2) {
            let differ: Vec<usize> = (0..(m * n) as usize).filter(|&i| value(&results[0], i) != value(other, i)).collect();
            let worst = differ.iter().map(|&i| (value(&results[0], i) - value(other, i)).abs()).fold(0f32, f32::max);
            let rows: HashSet<usize> = differ.iter().map(|&i| i / n as usize).collect();
            let cols: HashSet<usize> = differ.iter().map(|&i| i % n as usize).collect();
            let first = differ.first().map(|&i| (i / n as usize, i % n as usize));
            println!(
                "    {} places differ (in {} rows, {} columns; the first at {first:?}), by at most {worst}",
                differ.len(),
                rows.len(),
                cols.len()
            );
        }
        println!(
            "{m} x {n} x {k}, {}, {}, {tiles} tiles: {} different results (the start restored {restored} times of {runs})",
            if in_place { "in place" } else { "into another buffer" },
            if bias { "a bias" } else { "no bias" },
            seen.len()
        );
        gpu.unload(loaded);
    }

    // A product of more blocks of rows than a dispatch takes along y (`gemm::MOST_GROUPS`: folded into z), in place
    // with gates and a bias, against the same rows made by two products that each fit a dispatch.
    let (blocks, n, k) = (70_001u32, 32u32, 16u32);
    let (m, half) = (32 * blocks, 32 * blocks.div_ceil(2));
    let made = |parts: &[(u32, u32)]| -> Result<(Vec<u8>, Vec<[u32; 3]>)> {
        let mut p = Plan::new();
        let a = p.buffer("a", m as u64 * k as u64 * 2, Kind::Input);
        let w = p.buffer("w", n as u64 * k as u64 * 2, Kind::Input);
        let stream = p.buffer("stream", m as u64 * n as u64 * 2, Kind::Input);
        let gates = p.buffer("gates", n as u64 * 2, Kind::Input);
        let bias = p.buffer("bias", n as u64 * 2, Kind::Input);
        let mut groups = Vec::new();
        for (i, &(first, rows)) in parts.iter().enumerate() {
            let g = Gemm { bias: true, plus: Some(Plus::Gated(0)), ..Gemm::new(rows, n, k, Elem::Bf16, Tiling::subgroup(2, 2, 16)) };
            let (at_a, at_c) = (first as u64 * k as u64 * 2, first as u64 * n as u64 * 2);
            groups.push(g.groups());
            p.call(format!("part {i}"), g.kernel(), g.groups(), &[(a, at_a), (w, 0), (stream, at_c), (stream, at_c), (gates, 0), (bias, 0)], 0.0);
        }
        let loaded = gpu.load(p)?;
        gpu.fill(&loaded, "a", &numbers((m * k) as usize, 1, 2.0))?;
        gpu.fill(&loaded, "w", &numbers((n * k) as usize, 2, 0.2))?;
        gpu.fill(&loaded, "stream", &numbers((m * n) as usize, 3, 4.0))?;
        gpu.fill(&loaded, "gates", &numbers(n as usize, 4, 1.0))?;
        gpu.fill(&loaded, "bias", &numbers(n as usize, 5, 0.5))?;
        gpu.run_plan(&loaded, 0..parts.len(), 1)?;
        let result = gpu.read(&loaded, "stream")?;
        gpu.unload(loaded);
        Ok((result, groups))
    };
    let (whole, folded) = made(&[(0, m)])?;
    let (split, _) = made(&[(0, half), (half, m - half)])?;
    let differ = whole.chunks(2).zip(split.chunks(2)).filter(|(a, b)| a != b).count();
    println!(
        "{m} x {n} x {k} in place ({blocks} blocks of rows, dispatched as {:?}): {}",
        folded[0],
        if differ == 0 { "the same as two products, bit for bit".to_string() } else { format!("{differ} numbers DIFFERENT from two products") }
    );
    Ok(())
}
