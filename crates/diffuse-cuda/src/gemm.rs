//! The product of a batch of rows by a layer's weights in PTX: `C[m][n] = sum over k of A[m][k] * W[n][k]`, bf16
//! numbers, sums in floats, `C` written in bf16 (the nearest). `W` is read as the weight files hold it (a row an
//! output), so both operands are rows of inner numbers, as cuBLAS's "TN" products are.
//!
//! The way cuBLAS and CUTLASS build theirs, from Ampere on: a block of `bm` x `bn` results held by its warps, each
//! warp `bm / warps_m` x `bn / warps_n`; the inner numbers walked 32 at a time, each step's tiles of `A` and `W`
//! copied from memory into shared memory by `cp.async`, `stages` steps ahead of the step being multiplied, so that
//! the copies and the products overlap. Shared memory holds a tile's rows of 32 numbers (64 bytes) with their four
//! 16-byte pieces swapped by row (`piece ^ (row / 2) % 4`), so that `ldmatrix`, which reads eight rows at once, reads
//! eight different banks. The products are `mma.sync` of 16 x 8 x 16.

/// A product's sizes and how its blocks are cut.
#[derive(Clone, Copy, Debug)]
pub struct Product {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// A block's rows and outputs.
    pub bm: u32,
    pub bn: u32,
    /// Its warps along the rows and along the outputs.
    pub warps_m: u32,
    pub warps_n: u32,
    /// Steps of the inner numbers in shared memory at once.
    pub stages: u32,
    /// Blocks of rows that go through the outputs together: the blocks run `group` blocks of rows by every block of
    /// outputs, then the next `group`, so that the rows the running blocks read stay in the card's cache while the
    /// weights go by (one after the other along the outputs, a layer's weights larger than the cache were read again
    /// for every few blocks of rows).
    pub group: u32,
}

/// Inner numbers a step.
const BK: u32 = 32;

impl Product {
    /// The cut cuBLAS's fastest bf16 products use on these cards: blocks of 128 x 256, eight warps of 64 x 64, three
    /// steps ahead.
    pub fn new(m: u32, n: u32, k: u32) -> Product {
        Product { m, n, k, bm: 128, bn: 256, warps_m: 2, warps_n: 4, stages: 4, group: 8 }
    }

    pub fn threads(&self) -> u32 {
        32 * self.warps_m * self.warps_n
    }

    /// Bytes of shared memory a block uses: its steps' tiles of `A` and `W`.
    pub fn shared(&self) -> u32 {
        self.stages * self.stage()
    }

    fn stage(&self) -> u32 {
        (self.bm + self.bn) * BK * 2
    }

    pub fn groups(&self) -> [u32; 3] {
        [(self.n / self.bn) * (self.m / self.bm), 1, 1]
    }

    /// The PTX module; its kernel is `product(A, W, C)`, the three the card's addresses.
    pub fn ptx(&self) -> String {
        let p = *self;
        let threads = p.threads();
        let (wtm, wtn) = (p.bm / p.warps_m, p.bn / p.warps_n);
        assert!(p.m.is_multiple_of(p.bm) && p.n.is_multiple_of(p.bn) && p.k.is_multiple_of(BK), "the product is whole blocks");
        assert!(wtm.is_multiple_of(16) && wtn.is_multiple_of(16), "a warp holds whole 16 x 16 tiles");
        assert!((p.bm * 4).is_multiple_of(threads) && (p.bn * 4).is_multiple_of(threads), "each thread copies whole pieces");
        let steps = p.k / BK;
        assert!(p.stages >= 2 && steps >= p.stages - 1, "the steps fill the stages");
        // Each thread's 16-byte pieces of a step's tiles, of its tiles of 16 rows (A) and 16 outputs (W), of results.
        let (ca, cb) = (p.bm * 4 / threads, p.bn * 4 / threads);
        let (mi, nb) = (wtm / 16, wtn / 16);
        let ni = wtn / 8;
        let acc = mi * ni * 4;
        let stage = p.stage();
        let mut s = String::new();
        let mut w = |line: &str| {
            s.push_str(line);
            s.push('\n');
        };
        w(".version 7.0\n.target sm_80\n.address_size 64\n.extern .shared .align 128 .b8 smem[];");
        w(&format!(".visible .entry product(.param .u64 pa, .param .u64 pw, .param .u64 pc)\n.maxntid {threads}, 1, 1\n{{"));
        w(&format!(
            ".reg .pred %p<4>;\n.reg .b32 %r<48>;\n.reg .b64 %rd<24>;\n.reg .f32 %acc<{acc}>;\n.reg .b32 %fa<{}>;\n.reg .b32 %fb<{}>;\n\
             .reg .b64 %ga<{ca}>;\n.reg .b64 %gb<{cb}>;\n.reg .b32 %sa<{ca}>;\n.reg .b32 %sb<{cb}>;\n.reg .b32 %oa<2>;\n.reg .b32 %ob<2>;",
            2 * mi * 4,
            2 * nb * 4
        ));
        w("ld.param.u64 %rd0, [pa];\nld.param.u64 %rd1, [pw];\nld.param.u64 %rd2, [pc];");
        w("cvta.to.global.u64 %rd0, %rd0;\ncvta.to.global.u64 %rd1, %rd1;\ncvta.to.global.u64 %rd2, %rd2;");
        // %r0 the thread, %r1 the block of outputs, %r2 the block of rows, %r3 shared memory, %r4 the warp, %r5 its
        // lane, %r6 the block's first row, %r7 its first output.
        w("mov.u32 %r0, %tid.x;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r3, smem;");
        // The block's place from its number: groups of `group` blocks of rows (the last one maybe fewer), each
        // through every block of outputs, a block of rows after the other within a block of outputs.
        let (down, across) = (p.m / p.bm, p.n / p.bn);
        let group = p.group.clamp(1, down);
        w(&format!("div.u32 %r40, %r1, {};\nrem.u32 %r41, %r1, {};\nmul.lo.u32 %r42, %r40, {group};", group * across, group * across));
        w(&format!(
            "sub.u32 %r43, {down}, %r42;\nmin.u32 %r43, %r43, {group};\nrem.u32 %r2, %r41, %r43;\nadd.u32 %r2, %r2, %r42;\ndiv.u32 %r1, %r41, %r43;"
        ));
        w("shr.u32 %r4, %r0, 5;\nand.b32 %r5, %r0, 31;");
        w(&format!("mul.lo.u32 %r6, %r2, {};\nmul.lo.u32 %r7, %r1, {};", p.bm, p.bn));
        // The thread's pieces: piece `id` of a tile is row id / 4, piece id % 4 of the row; in memory at row's start
        // plus 16 bytes a piece, in shared memory swapped.
        let pieces = |w: &mut dyn FnMut(&str), count: u32, first: &str, base: &str, global: &str, shared: &str, offset: u32| {
            for i in 0..count {
                w(&format!("add.u32 %r8, %r0, {};\nshr.u32 %r9, %r8, 2;\nand.b32 %r10, %r8, 3;", i * threads));
                w(&format!("add.u32 %r11, {first}, %r9;\nmul.wide.u32 %rd3, %r11, {};\nshl.b32 %r12, %r10, 4;", p.k * 2));
                w(&format!("cvt.u64.u32 %rd4, %r12;\nadd.u64 %rd3, %rd3, %rd4;\nadd.u64 {global}{i}, {base}, %rd3;"));
                w("shr.u32 %r13, %r9, 1;\nand.b32 %r13, %r13, 3;\nxor.b32 %r13, %r13, %r10;\nshl.b32 %r13, %r13, 4;");
                w(&format!("mad.lo.u32 {shared}{i}, %r9, 64, %r13;\nadd.u32 {shared}{i}, {shared}{i}, {offset};"));
            }
        };
        pieces(&mut w, ca, "%r6", "%rd0", "%ga", "%sa", 0);
        pieces(&mut w, cb, "%r7", "%rd1", "%gb", "%sb", p.bm * 64);
        // The fragments' places: A's tile rows from the warp's first (lane % 16), its piece (lane / 16) of the step's
        // half `kk`; W's outputs (lane % 8, and 8 more for lanes 16 on), its piece (lane / 8) % 2. Both swapped by
        // (row / 2) % 4, which is (lane / 2) % 4 for each.
        w(&format!("div.u32 %r14, %r4, {};\nrem.u32 %r15, %r4, {};", p.warps_n, p.warps_n));
        w(&format!("and.b32 %r16, %r5, 15;\nmad.lo.u32 %r16, %r14, {wtm}, %r16;\nshr.u32 %r17, %r5, 1;\nand.b32 %r17, %r17, 3;"));
        w("shr.u32 %r18, %r5, 4;");
        for kk in 0..2 {
            w(&format!("add.u32 %r19, %r18, {};\nxor.b32 %r19, %r19, %r17;\nshl.b32 %r19, %r19, 4;\nmad.lo.u32 %oa{kk}, %r16, 64, %r19;", kk * 2));
        }
        w("shr.u32 %r20, %r5, 3;\nand.b32 %r21, %r5, 7;\nshr.u32 %r22, %r20, 1;\nshl.b32 %r22, %r22, 3;\nadd.u32 %r21, %r21, %r22;");
        w(&format!("mad.lo.u32 %r21, %r15, {wtn}, %r21;\nand.b32 %r23, %r20, 1;"));
        for kk in 0..2 {
            w(&format!(
                "add.u32 %r24, %r23, {};\nxor.b32 %r24, %r24, %r17;\nshl.b32 %r24, %r24, 4;\nmad.lo.u32 %ob{kk}, %r21, 64, %r24;\nadd.u32 %ob{kk}, %ob{kk}, {};",
                kk * 2,
                p.bm * 64
            ));
        }
        for i in 0..acc {
            w(&format!("mov.f32 %acc{i}, 0f00000000;"));
        }
        // A step's copies: into stage %r25 (its shared address), of step %r26 (k / 32), when %p0.
        let copies = |w: &mut dyn FnMut(&str)| {
            w("mul.wide.u32 %rd10, %r26, 64;");
            for (count, g, sh) in [(ca, "%ga", "%sa"), (cb, "%gb", "%sb")] {
                for i in 0..count {
                    w(&format!("add.u32 %r27, %r25, {sh}{i};\nadd.u64 %rd11, {g}{i}, %rd10;\n@%p0 cp.async.cg.shared.global [%r27], [%rd11], 16;"));
                }
            }
            w("cp.async.commit_group;");
        };
        w("setp.eq.u32 %p0, %r0, %r0;");
        for st in 0..p.stages - 1 {
            w(&format!("add.u32 %r25, %r3, {};\nmov.u32 %r26, {st};", st * stage));
            copies(&mut w);
        }
        // Half `kk` of the stage at shared address %r31: its fragments read, and its products.
        let fragments = |w: &mut dyn FnMut(&str), kk: u32| {
            w(&format!("add.u32 %r32, %r31, %oa{kk};\nadd.u32 %r33, %r31, %ob{kk};"));
            for i in 0..mi {
                let r = (kk * mi + i) * 4;
                w(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fa{}, %fa{}, %fa{}, %fa{}}}, [%r32+{}];",
                    r,
                    r + 1,
                    r + 2,
                    r + 3,
                    i * 16 * 64
                ));
            }
            for j in 0..nb {
                let r = (kk * nb + j) * 4;
                w(&format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fb{}, %fb{}, %fb{}, %fb{}}}, [%r33+{}];",
                    r,
                    r + 1,
                    r + 2,
                    r + 3,
                    j * 16 * 64
                ));
            }
        };
        let products = |w: &mut dyn FnMut(&str), kk: u32| {
            for i in 0..mi {
                for j in 0..ni {
                    let c = (i * ni + j) * 4;
                    let b = (kk * nb + j / 2) * 4 + (j % 2) * 2;
                    let a = (kk * mi + i) * 4;
                    w(&format!(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%acc{c}, %acc{}, %acc{}, %acc{}}}, {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%fb{b}, %fb{}}}, {{%acc{c}, %acc{}, %acc{}, %acc{}}};",
                        c + 1,
                        c + 2,
                        c + 3,
                        a,
                        a + 1,
                        a + 2,
                        a + 3,
                        b + 1,
                        c + 1,
                        c + 2,
                        c + 3
                    ));
                }
            }
        };
        // The walk, software-pipelined as CUTLASS's is: the first half's fragments of a step are read before the step
        // begins (behind the barrier that says its tiles have landed), the second half's while the first half
        // multiplies, and the next step's first half while the second half multiplies, so that no warp waits on
        // shared memory before a product. The copies of the step `stages - 1` ahead go out at the start of a step,
        // into the stage every warp finished reading before the previous barrier.
        // %r28 the step multiplied, %r26 the step copied, %r29 the stage copied into, %r30 the stage multiplied.
        w(&format!("mov.u32 %r28, 0;\nmov.u32 %r26, {};\nmov.u32 %r29, {};\nmov.u32 %r30, 0;", p.stages - 1, p.stages - 1));
        w(&format!("cp.async.wait_group {};\nbar.sync 0;\nmov.u32 %r31, %r3;", p.stages - 2));
        fragments(&mut w, 0);
        w("STEP:");
        fragments(&mut w, 1);
        w(&format!("setp.lt.u32 %p0, %r26, {steps};\nmad.lo.u32 %r25, %r29, {stage}, %r3;"));
        copies(&mut w);
        products(&mut w, 0);
        w(&format!(
            "add.u32 %r28, %r28, 1;\nadd.u32 %r26, %r26, 1;\nadd.u32 %r29, %r29, 1;\nsetp.eq.u32 %p1, %r29, {};\n@%p1 mov.u32 %r29, 0;",
            p.stages
        ));
        w(&format!("add.u32 %r30, %r30, 1;\nsetp.eq.u32 %p1, %r30, {};\n@%p1 mov.u32 %r30, 0;", p.stages));
        w(&format!("cp.async.wait_group {};\nbar.sync 0;\nmad.lo.u32 %r31, %r30, {stage}, %r3;", p.stages - 2));
        // (After the last step this reads a stage no step needs: shared memory all the same, never past it.)
        fragments(&mut w, 0);
        products(&mut w, 1);
        w(&format!("setp.lt.u32 %p2, %r28, {steps};\n@%p2 bra STEP;"));
        // The results: a thread's two neighbours of row lane / 4 and of 8 rows further, columns (lane % 4) * 2.
        w(&format!("shr.u32 %r34, %r5, 2;\nmad.lo.u32 %r34, %r14, {wtm}, %r34;\nadd.u32 %r34, %r34, %r6;"));
        w(&format!("and.b32 %r35, %r5, 3;\nshl.b32 %r35, %r35, 1;\nmad.lo.u32 %r35, %r15, {wtn}, %r35;\nadd.u32 %r35, %r35, %r7;"));
        w(&format!(
            "mul.wide.u32 %rd12, %r34, {};\nmul.wide.u32 %rd13, %r35, 2;\nadd.u64 %rd12, %rd12, %rd13;\nadd.u64 %rd12, %rd12, %rd2;",
            p.n * 2
        ));
        for i in 0..mi {
            for j in 0..ni {
                let c = (i * ni + j) * 4;
                let at = (i * 16 * p.n + j * 8) * 2;
                w(&format!("cvt.rn.bf16x2.f32 %r36, %acc{}, %acc{c};\nst.global.b32 [%rd12+{at}], %r36;", c + 1));
                w(&format!("cvt.rn.bf16x2.f32 %r37, %acc{}, %acc{};\nst.global.b32 [%rd12+{}], %r37;", c + 3, c + 2, at + 8 * p.n * 2));
            }
        }
        w("ret;\n}");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_in_groups_cover_every_block_once() {
        // The kernel's arithmetic for the block's place, on 7 blocks of rows (groups of 3, the last of 1) by 5.
        let (down, across, group) = (7u32, 5u32, 3u32);
        let mut seen = std::collections::HashSet::new();
        for id in 0..down * across {
            let (g, at) = (id / (group * across), id % (group * across));
            let first = g * group;
            let size = (down - first).min(group);
            let (row, col) = (first + at % size, at / size);
            assert!(row < down && col < across && seen.insert((row, col)));
        }
        assert_eq!(seen.len(), (down * across) as usize);
    }

    #[test]
    fn a_product_s_module_declares_its_kernel_and_its_steps() {
        let p = Product::new(256, 512, 128);
        let text = p.ptx();
        assert!(text.contains(".visible .entry product("));
        assert_eq!(text.matches("mma.sync").count(), 2 * 4 * 8);
        assert_eq!(text.matches("ldmatrix").count(), 3 * (4 + 4));
        assert_eq!((p.threads(), p.shared(), p.groups()), (256, 4 * 384 * 64, [4, 1, 1]));
    }
}
