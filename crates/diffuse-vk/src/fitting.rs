//! Whether a product's walk over its inner numbers runs faster rolled, measured.
//!
//! The walk's bounds are constants, so the driver unrolls it. On a Quadro RTX 6000 the unrolled walk runs 2.5 to 3
//! times slower when its blocks are not a multiple of 8 (3840 inner numbers in blocks of 64), and the rolled walk
//! does not; on whole eights the unrolled walk is the faster. Which a card does is measured when it is opened: a
//! product of a layer's size with 60 blocks, unrolled and rolled, the least time of a few runs of each.

use crate::{Gpu, Step};
use anyhow::Result;
use diffuse_spirv::Elem;
use diffuse_spirv::gemm::{self, Gemm, Tiling};
use std::time::Duration;

impl Gpu {
    /// True where the rolled walk takes at most three quarters of the unrolled one's time. False where workgroups
    /// cannot hold the units' tiles (the products the models make there are not measured here).
    pub(crate) fn rolled_walks(&self) -> Result<bool> {
        let c = &self.caps;
        if !(c.coop2.workgroup_scope && c.coop2.flexible && c.coop_bf16 && c.storage16) {
            return Ok(false);
        }
        let (m, n, k) = (2048u32, 3072u32, 3840u32);
        let (a, w, out) = (self.buffer(2 * (m * k) as u64)?, self.buffer(2 * (n * k) as u64)?, self.buffer(2 * (m * n) as u64)?);
        // Small numbers, so that no sum is out of range.
        let fill: Vec<u8> = (0..2 * (n * k) as usize).map(|i| if i % 2 == 1 { 0x3C } else { (i * 37) as u8 }).collect();
        let timed = (|| -> Result<[Duration; 2]> {
            self.upload(&a, 0, &fill[..2 * (m * k) as usize])?;
            self.upload(&w, 0, &fill)?;
            let mut best = [Duration::MAX; 2];
            for (i, rolled) in [false, true].into_iter().enumerate() {
                gemm::set_rolled(rolled);
                let g = Gemm::new(m, n, k, Elem::Bf16, Tiling::workgroup(128, 128, 128, 64));
                let kernel = g.kernel();
                gemm::set_rolled(false);
                let pipeline = self.pipeline(&kernel).map_err(|e| anyhow::anyhow!("{e}"))?;
                let steps = [Step { pipeline: &pipeline, buffers: &[&a, &w, &out], groups: g.groups(), offsets: &[], beside: false }];
                let ran = (|| -> Result<()> {
                    self.run(&steps, 1)?;
                    for _ in 0..3 {
                        best[i] = best[i].min(self.run(&steps, 3)?);
                    }
                    Ok(())
                })();
                self.free_pipeline(pipeline);
                ran?;
            }
            Ok(best)
        })();
        for b in [a, w, out] {
            self.free(b);
        }
        let [unrolled, rolled] = timed?;
        Ok(rolled.as_secs_f64() <= 0.75 * unrolled.as_secs_f64())
    }
}
