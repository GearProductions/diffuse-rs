//! Rows packed to 8 bits on the card (`gemm::Pack8`) against the processor's (`gemm::pack_int8`), bit for bit:
//! `cargo run --release -p diffuse-models --example pack_check`. Rows of random numbers of many sizes, zeros among them.

use anyhow::{Result, ensure};
use diffuse_models::flux2::to_bf16;
use diffuse_spirv::gemm::{Pack8, pack_int8};
use diffuse_vk::{Gpu, Step};

fn main() -> Result<()> {
    let gpu = Gpu::open()?;
    println!("{} (driver {})", gpu.caps.name, gpu.caps.driver);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut wrong = 0;
    for (n, k, group) in [(4096u32, 4096u32, 128u32), (2048, 2048, 128), (512, 16384, 128), (4096, 4096, 32), (1024, 3072, 3072)] {
        let mut rows = Vec::with_capacity((n * k * 2) as usize);
        for i in 0..n as usize * k as usize {
            // (Each group at a size of its own, some of zeros.)
            let size = (((i / group as usize) % 23) as f32 - 18.0).exp2();
            let v = (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
            let v = if (i / group as usize) % 97 == 96 { 0.0 } else { v * v * v * size };
            rows.extend(to_bf16(v).to_le_bytes());
        }
        let (codes, scales) = pack_int8(&rows, k as usize, group as usize, 8);
        let scales: Vec<u8> = scales.into_iter().flat_map(f32::to_le_bytes).collect();
        let pack = Pack8 { n, k, group };
        let pipeline = gpu.pipeline(&pack.kernel())?;
        let (from, to, by) = (gpu.buffer(rows.len() as u64)?, gpu.buffer(codes.len() as u64)?, gpu.buffer(scales.len() as u64)?);
        gpu.upload(&from, 0, &rows)?;
        gpu.run(&[Step { pipeline: &pipeline, buffers: &[&from, &to, &by], groups: pack.groups(), offsets: &[], beside: false }], 1)?;
        let (ours, scaled) = (gpu.download(&to, 0, to.size)?, gpu.download(&by, 0, by.size)?);
        let of = |a: &[u8], b: &[u8], size: usize| a.chunks(size).zip(b.chunks(size)).filter(|(a, b)| a != b).count();
        let apart = ours.iter().zip(&codes).map(|(a, b)| (*a as i8 as i32 - *b as i8 as i32).abs()).max().unwrap_or(0);
        let (codes_off, scales_off) = (of(&ours, &codes, 1), of(&scaled, &scales, 4));
        println!(
            "{n} x {k}, a scale for each {group}: {codes_off} codes and {scales_off} scales are not the processor's (a code {apart} apart at most)"
        );
        wrong += codes_off + scales_off;
        [from, to, by].into_iter().for_each(|b| gpu.free(b));
        gpu.free_pipeline(pipeline);
    }
    ensure!(wrong == 0, "WRONG: the card packs other numbers");
    Ok(())
}
