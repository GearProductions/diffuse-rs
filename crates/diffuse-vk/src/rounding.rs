//! How the driver rounds a float to bf16, measured.
//!
//! A kernel converts its floats to bf16 as it writes them, and what the conversion does with the bits it drops is
//! the driver's choice: one cuts them (toward zero), another gives the nearest bf16. Cut, every written number is
//! 0.2 % too small on average, and a model that rewrites its stream at every layer drifts by several percent. So
//! the kernels can round by themselves (`diffuse_spirv::ROUNDS`), which costs a few percent of a step, and the
//! device asks them to only where this measurement says the driver does not.

use crate::{Gpu, Step};
use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{Gemm, Tiling};
use diffuse_spirv::rows::Guided;

/// The bits of the bf16 nearest to `x` (a tie goes to the even one).
fn nearest(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

fn halves(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ {
    bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b))
}

impl Gpu {
    /// Whether the driver's conversion of a float to bf16 gives the nearest bf16: for numbers written one by one
    /// (a sampling's step that moves nothing, so its next input is its state converted) and for a product's
    /// results (each a single product of two bf16, which a float holds whole). Called once, at opening, with the
    /// kernels' own rounding off. False where the device has no bf16 to measure.
    pub(crate) fn driver_rounds(&self) -> Result<bool> {
        let c = &self.caps;
        if !(c.coop_bf16 && c.storage16) {
            return Ok(false);
        }
        // Numbers between 0.5 and 2 of both signs, their dropped bits of every kind.
        let numbers = 4096u32;
        let state: Vec<f32> = (0..numbers).map(|i| f32::from_bits(0x3F00_0000 + (i % 2) * 0x8000_0000 + i * 0x0000_3A71)).collect();
        let g = Guided { numbers, elem: Elem::Bf16, passes: 1 };
        let (p, s, next, step) =
            (self.buffer(2 * numbers as u64)?, self.buffer(4 * numbers as u64)?, self.buffer(2 * numbers as u64)?, self.buffer(256)?);
        let pipeline = self.pipeline(&g.kernel());
        let ran = pipeline.as_ref().map_err(|e| anyhow::anyhow!("{e}")).and_then(|pipeline| {
            self.upload(&p, 0, &vec![0u8; 2 * numbers as usize])?;
            self.upload(&s, 0, bytemuck::cast_slice(&state))?;
            self.upload(&step, 0, &[0u8; 256])?;
            self.run(&[Step { pipeline, buffers: &[&p, &s, &next, &step], groups: g.groups(), offsets: &[], beside: false }], 1)?;
            self.download(&next, 0, 2 * numbers as u64)
        });
        if let Ok(pipeline) = pipeline {
            self.free_pipeline(pipeline);
        }
        for b in [p, s, next, step] {
            self.free(b);
        }
        if !halves(&ran?).zip(&state).all(|(got, x)| got == nearest(*x)) {
            return Ok(false);
        }

        // A product whose outputs each read one input: `C[i][j] = A[i][j % k] * W[j][j % k]`.
        let by_workgroup = c.coop2.workgroup_scope && c.coop2.flexible;
        let tiling = if by_workgroup { Tiling::workgroup(128, 128, 128, 64) } else { Tiling::subgroup(1, 1, 16) };
        let (m, n, k) = (128u32, 128u32, 64u32);
        // bf16 between 1 and 2 of both signs: a sign, the exponent of 1, seven bits.
        let number = |i: u32| -> u16 { (((i * 7) & 1) << 15 | 0x3F80 | (i.wrapping_mul(2_654_435_761) >> 25)) as u16 };
        let a: Vec<u16> = (0..m * k).map(number).collect();
        let mut w = vec![0u16; (n * k) as usize];
        for j in 0..n {
            w[(j * k + j % k) as usize] = number(j + 77_777);
        }
        let g = Gemm::new(m, n, k, Elem::Bf16, tiling);
        let (ab, wb, cb) = (self.buffer(2 * a.len() as u64)?, self.buffer(2 * w.len() as u64)?, self.buffer(2 * (m * n) as u64)?);
        let pipeline = self.pipeline(&g.kernel());
        let ran = pipeline.as_ref().map_err(|e| anyhow::anyhow!("{e}")).and_then(|pipeline| {
            self.upload(&ab, 0, bytemuck::cast_slice(&a))?;
            self.upload(&wb, 0, bytemuck::cast_slice(&w))?;
            self.run(&[Step { pipeline, buffers: &[&ab, &wb, &cb], groups: g.groups(), offsets: &[], beside: false }], 1)?;
            self.download(&cb, 0, 2 * (m * n) as u64)
        });
        if let Ok(pipeline) = pipeline {
            self.free_pipeline(pipeline);
        }
        for b in [ab, wb, cb] {
            self.free(b);
        }
        let float = |bits: u16| half::bf16::from_bits(bits).to_f32();
        let exact = |at: usize| {
            float(a[at / n as usize * k as usize + at % n as usize % k as usize])
                * float(w[at % n as usize * k as usize + at % n as usize % k as usize])
        };
        Ok(halves(&ran?).enumerate().all(|(at, got)| got == nearest(exact(at))))
    }
}

#[cfg(test)]
mod tests {
    use super::nearest;

    #[test]
    fn the_nearest_bf16_is_the_library_s() {
        for x in [1.0f32, 1.003, -1.0039062, 1.0039063, 1.9999, -0.3333, 3.0e38, 1.0e-30, 0.0, 255.5, 256.5 * 65536.0] {
            assert_eq!(nearest(x), half::bf16::from_f32(x).to_bits(), "{x}");
        }
        // Ties go to the even one: 1 + 1/256 is halfway between 1 and 1 + 1/128; 1 + 3/256 between 1 + 1/128 and 1 + 2/128.
        assert_eq!(nearest(1.0 + 1.0 / 256.0), 0x3F80);
        assert_eq!(nearest(1.0 + 3.0 / 256.0), 0x3F82);
    }
}
