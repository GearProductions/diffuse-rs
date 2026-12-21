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
//!
//! What a layer does with its sums before they are written is done here too, as the engine's Vulkan product does it
//! (`diffuse_spirv::gemm::Gemm`): a gated pair (`silu(first) * second`, the MLP's activation), the sums gated and added
//! to a start (a block's end), and the results written into longer rows beside another kernel's.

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
    /// The row of `W` that is the first output.
    pub w_at: u32,
    /// `C`'s rows are this long (0: `n`), the results from `out_at` in each.
    pub out_stride: u32,
    pub out_at: u32,
    /// Not 0: a gated pair. Output `o` is `silu(sum of row w_at + o) * (sum of row w_at + o + pair)`, both in floats,
    /// rounded once. A block's `bn` rows of `W` are then `bn / 2` outputs' firsts and seconds: each warp's half and
    /// half, so that a thread holds an output's two sums.
    pub pair: u32,
    /// Some: `C = start + gate * sums`, rounded once; the start `m` x `n` in bf16 (a fourth buffer), output `o`'s gate
    /// the bf16 at this number plus `o` of a fifth.
    pub gated: Option<u32>,
    /// With gates, one more buffer, the last: each row's level (an integer), its gates that many times this number of
    /// gates further.
    pub levels: Option<u32>,
    /// `C = start + sums`: the start a fourth buffer, `m` x `n` in bf16.
    pub start: bool,
    /// A bias, a bf16 an output, in the next buffer: added to the sums (and the start). Then GELU or SiLU, if asked,
    /// of the result rounded to bf16 first, as a layer's result is.
    pub bias: bool,
    /// A float a row of `W` the sums are multiplied by before anything else (an 8-bit weight's scale), in the last
    /// buffer.
    pub scales: bool,
    /// GELU of the sums (with the error function; by its tanh approximation with `tanh`), and with `tanh` a pair's
    /// first through GELU's tanh approximation in place of SiLU.
    pub gelu: bool,
    pub tanh: bool,
    /// SiLU of the sums and the bias (with a bias only).
    pub silu: bool,
    /// A pair through MOSS-Image's capped gate in place of SiLU: `25 tanh(first / 25) * 4 tanh(second / 4) *
    /// sigmoid(second)`.
    pub situ: bool,
    /// `A` and `W` in 8-bit floats (e4m3), multiplied by `mma` of 16 x 8 x 32 (cards from Ada on): a step is then 64
    /// numbers, the same 64 bytes of a row.
    pub f8: bool,
    /// A float a row of `A` the sums are multiplied by (its scale, for 8-bit numbers), in the buffer after the
    /// weights' scales.
    pub row_scales: bool,
    /// Sums in 16-bit floats (`mma` with f16 accumulators), rounded once a 16 x 8 x 16 (or x 32) tile: GeForce cards
    /// multiply twice as fast so. Without `f8` the operands are then f16, not bf16. An approximate mode: the sums
    /// must stay under 65504.
    pub half: bool,
    /// With `f8`: the 8-bit numbers are integers (s8), their sums 32-bit integers, from Ampere on. GeForce cards
    /// multiply so four times as fast as bf16 with float sums.
    pub int8: bool,
}

/// Bytes of a row a step: 32 bf16 numbers, or 64 8-bit ones.
const STEP_BYTES: u32 = 64;

impl Product {
    /// The cut cuBLAS's fastest bf16 products use on these cards: blocks of 128 x 256, eight warps of 64 x 64, three
    /// steps ahead.
    pub fn new(m: u32, n: u32, k: u32) -> Product {
        Product {
            m,
            n,
            k,
            bm: 128,
            bn: 256,
            warps_m: 2,
            warps_n: 4,
            stages: 4,
            group: 8,
            w_at: 0,
            out_stride: 0,
            out_at: 0,
            pair: 0,
            gated: None,
            levels: None,
            start: false,
            bias: false,
            scales: false,
            gelu: false,
            tanh: false,
            silu: false,
            situ: false,
            f8: false,
            row_scales: false,
            half: false,
            int8: false,
        }
    }

    /// Outputs a block computes: half its rows of `W` for a gated pair.
    pub fn outputs(&self) -> u32 {
        if self.pair == 0 { self.bn } else { self.bn / 2 }
    }

    /// Whether this cut computes the product: whole blocks of outputs and steps, warps of whole tiles. Rows need not
    /// be whole blocks.
    pub fn fits(&self) -> bool {
        let (wtm, wtn) = (self.bm / self.warps_m, self.bn / self.warps_n);
        let stride = if self.out_stride == 0 { self.n } else { self.out_stride };
        self.n.is_multiple_of(self.outputs())
            && self.k.is_multiple_of(self.step())
            && self.k / self.step() >= self.stages - 1
            && self.stages >= 2
            && wtm.is_multiple_of(16)
            && wtn.is_multiple_of(if self.pair == 0 { 16 } else { 32 })
            && (self.bm * 4).is_multiple_of(self.threads())
            && (self.bn * 4).is_multiple_of(self.threads())
            && self.out_at + self.n <= stride
            && self.out_at.is_multiple_of(2)
            && stride.is_multiple_of(2)
            && self.m >= 1
            && self.ends_fit()
    }

    /// The ends the Vulkan product has, in the combinations it allows; a start is read in rows of `n`.
    fn ends_fit(&self) -> bool {
        let starts = self.gated.is_some() || self.start;
        let one_start = !(self.gated.is_some() && self.start);
        let rows_of_n = !starts || self.out_stride == 0 || self.out_stride == self.n;
        let pair = self.pair == 0 || (!starts && !self.bias && !self.gelu && !self.silu);
        // (A gated sum with a bias of its own rounds three times: not here.)
        let gated = self.gated.is_none() || !self.bias;
        let gelu = !self.gelu || (self.pair == 0 && !starts && !self.silu);
        let silu = !self.silu || (self.bias && !starts);
        let tanh = !self.tanh || self.gelu || self.pair != 0;
        let levels = self.levels.is_none() || self.gated.is_some();
        let situ = !self.situ || (self.pair != 0 && !self.tanh);
        one_start && rows_of_n && pair && gated && gelu && silu && tanh && situ && levels
    }

    pub fn threads(&self) -> u32 {
        32 * self.warps_m * self.warps_n
    }

    /// Bytes of shared memory a block uses: its steps' tiles of `A` and `W`.
    pub fn shared(&self) -> u32 {
        self.stages * self.stage()
    }

    fn stage(&self) -> u32 {
        (self.bm + self.bn) * STEP_BYTES
    }

    /// Inner numbers a step, and bytes a number.
    fn step(&self) -> u32 {
        STEP_BYTES / self.size()
    }

    fn size(&self) -> u32 {
        if self.f8 { 1 } else { 2 }
    }

    pub fn groups(&self) -> [u32; 3] {
        [(self.n / self.outputs()) * self.m.div_ceil(self.bm), 1, 1]
    }

    /// The buffers the kernel takes: `A`, `W`, `C`, the start (and the gates when gated), the bias, the scales.
    pub fn buffers(&self) -> u32 {
        let ends = u32::from(self.bias) + u32::from(self.scales) + u32::from(self.row_scales) + u32::from(self.levels.is_some());
        3 + u32::from(self.start) + 2 * u32::from(self.gated.is_some()) + ends
    }

    /// The PTX module; its kernel is `product(A, W, C[, start[, gates]][, bias][, scales][, levels])`, each the card's address of
    /// its first number.
    pub fn ptx(&self) -> String {
        let p = *self;
        let threads = p.threads();
        let (wtm, wtn) = (p.bm / p.warps_m, p.bn / p.warps_n);
        assert!(p.fits(), "the cut does not compute this product: {p:?}");
        let steps = p.k / p.step();
        let stride = if p.out_stride == 0 { p.n } else { p.out_stride };
        // Rows not whole blocks: the last block's rows past the end read the last row and write nothing.
        let ragged = !p.m.is_multiple_of(p.bm);
        // Each thread's 16-byte pieces of a step's tiles, of its tiles of 16 rows (A) and 16 outputs (W), of results.
        let (ca, cb) = (p.bm * 4 / threads, p.bn * 4 / threads);
        let (mi, nb) = (wtm / 16, wtn / 16);
        let ni = wtn / 8;
        let acc = mi * ni * 4;
        // A warp's outputs: its columns of results, half of them for a gated pair.
        let (wout, nout) = if p.pair == 0 { (wtn, ni) } else { (wtn / 2, ni / 2) };
        let stage = p.stage();
        let mut s = String::new();
        let mut w = |line: &str| {
            s.push_str(line);
            s.push('\n');
        };
        // (8-bit floats in `mma` from Ada on, PTX 8.4.)
        // (16-bit sums of 8-bit floats from PTX 8.7.)
        assert!(!p.int8 || (p.f8 && !p.half), "integers are 8-bit numbers, with integer sums");
        let (version, target) = match (p.f8 && !p.int8, p.half) {
            (true, true) => ("8.7", "sm_89"),
            (true, false) => ("8.4", "sm_89"),
            _ => ("7.0", "sm_80"),
        };
        w(&format!(".version {version}\n.target {target}\n.address_size 64\n.extern .shared .align 128 .b8 smem[];"));
        let params: Vec<String> = (0..p.buffers()).map(|i| format!(".param .u64 p{i}")).collect();
        w(&format!(".visible .entry product({})\n.maxntid {threads}, 1, 1\n{{", params.join(", ")));
        w(&format!(
            ".reg .pred %p<4>;\n.reg .pred %q<{}>;\n.reg .b32 %r<48>;\n.reg .b64 %rd<24>;\n.reg .f32 %acc<{acc}>;\n.reg .b32 %fa<{}>;\n.reg .b32 %fb<{}>;\n\
             .reg .b64 %ga<{ca}>;\n.reg .b64 %gb<{cb}>;\n.reg .b32 %sa<{ca}>;\n.reg .b32 %sb<{cb}>;\n.reg .b32 %oa<2>;\n.reg .b32 %ob<2>;\n\
             .reg .f32 %t<16>;\n.reg .b32 %h<4>;\n.reg .b32 %gt<{}>;\n.reg .b32 %cb<{}>;\n.reg .f32 %cs<{}>;\n.reg .f32 %cz<{}>;\n.reg .f32 %rs<{}>;\n.reg .b32 %lg<{}>;",
            2 * mi,
            2 * mi * 4,
            2 * nb * 4,
            nout.max(1),
            nout.max(1),
            2 * nout.max(1),
            2 * nout.max(1),
            2 * mi,
            2 * mi * nout.max(1)
        ));
        // %rd0 A, %rd1 W, %rd2 C, %rd5 the start, %rd6 the gates, %rd7 the bias, %rd8 the scales.
        let mut regs = vec!["%rd0", "%rd1", "%rd2"];
        if p.start || p.gated.is_some() {
            regs.push("%rd5");
        }
        if p.gated.is_some() {
            regs.push("%rd6");
        }
        if p.bias {
            regs.push("%rd7");
        }
        if p.scales {
            regs.push("%rd8");
        }
        if p.row_scales {
            regs.push("%rd9");
        }
        if p.levels.is_some() {
            regs.push("%rd20");
        }
        for (i, r) in regs.iter().enumerate() {
            w(&format!("ld.param.u64 {r}, [p{i}];\ncvta.to.global.u64 {r}, {r};"));
        }
        // %r0 the thread, %r1 the block of outputs, %r2 the block of rows, %r3 shared memory, %r4 the warp, %r5 its
        // lane, %r6 the block's first row, %r7 its first output.
        w("mov.u32 %r0, %tid.x;\nmov.u32 %r1, %ctaid.x;\nmov.u32 %r3, smem;");
        // The block's place from its number: groups of `group` blocks of rows (the last one maybe fewer), each
        // through every block of outputs, a block of rows after the other within a block of outputs.
        let (down, across) = (p.m.div_ceil(p.bm), p.n / p.outputs());
        let group = p.group.clamp(1, down);
        w(&format!("div.u32 %r40, %r1, {};\nrem.u32 %r41, %r1, {};\nmul.lo.u32 %r42, %r40, {group};", group * across, group * across));
        w(&format!(
            "sub.u32 %r43, {down}, %r42;\nmin.u32 %r43, %r43, {group};\nrem.u32 %r2, %r41, %r43;\nadd.u32 %r2, %r2, %r42;\ndiv.u32 %r1, %r41, %r43;"
        ));
        w("shr.u32 %r4, %r0, 5;\nand.b32 %r5, %r0, 31;");
        w(&format!("mul.lo.u32 %r6, %r2, {};\nmul.lo.u32 %r7, %r1, {};", p.bm, p.outputs()));
        // The thread's pieces: piece `id` of a tile is row id / 4, piece id % 4 of the row; in memory at row's start
        // plus 16 bytes a piece, in shared memory swapped. A tile's row is a row of `A` from the block's first (the
        // last row for rows past the end), or a row of `W` from the block's first output: for a gated pair, row r of
        // a warp's `wtn` is its output r when r is under half, else that output's second, `pair` rows further.
        let pieces = |w: &mut dyn FnMut(&str), count: u32, of_w: bool, base: &str, global: &str, shared: &str, offset: u32| {
            for i in 0..count {
                w(&format!("add.u32 %r8, %r0, {};\nshr.u32 %r9, %r8, 2;\nand.b32 %r10, %r8, 3;", i * threads));
                if !of_w {
                    w("add.u32 %r11, %r6, %r9;");
                    if ragged {
                        w(&format!("min.u32 %r11, %r11, {};", p.m - 1));
                    }
                } else if p.pair == 0 {
                    w(&format!("add.u32 %r11, %r7, %r9;\nadd.u32 %r11, %r11, {};", p.w_at));
                } else {
                    let half = wtn / 2;
                    w(&format!("div.u32 %r38, %r9, {wtn};\nrem.u32 %r39, %r9, {wtn};\nmul.lo.u32 %r11, %r38, {half};"));
                    w(&format!("rem.u32 %r38, %r39, {half};\nadd.u32 %r11, %r11, %r38;\ndiv.u32 %r38, %r39, {half};"));
                    w(&format!("mad.lo.u32 %r11, %r38, {}, %r11;\nadd.u32 %r11, %r11, %r7;\nadd.u32 %r11, %r11, {};", p.pair, p.w_at));
                }
                w(&format!("mul.wide.u32 %rd3, %r11, {};\nshl.b32 %r12, %r10, 4;", p.k * p.size()));
                w(&format!("cvt.u64.u32 %rd4, %r12;\nadd.u64 %rd3, %rd3, %rd4;\nadd.u64 {global}{i}, {base}, %rd3;"));
                w("shr.u32 %r13, %r9, 1;\nand.b32 %r13, %r13, 3;\nxor.b32 %r13, %r13, %r10;\nshl.b32 %r13, %r13, 4;");
                w(&format!("mad.lo.u32 {shared}{i}, %r9, 64, %r13;\nadd.u32 {shared}{i}, {shared}{i}, {offset};"));
            }
        };
        pieces(&mut w, ca, false, "%rd0", "%ga", "%sa", 0);
        pieces(&mut w, cb, true, "%rd1", "%gb", "%sb", p.bm * 64);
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
        if p.half {
            // Two 16-bit sums a register: the sums of 16 x 8 in two registers a thread, not four.
            w(&format!(".reg .b32 %hacc<{}>;\n.reg .f16 %hx<2>;", acc / 2));
            for i in 0..acc / 2 {
                w(&format!("mov.b32 %hacc{i}, 0;"));
            }
        } else if p.int8 {
            w(&format!(".reg .b32 %iacc<{acc}>;"));
            for i in 0..acc {
                w(&format!("mov.b32 %iacc{i}, 0;"));
            }
        } else {
            for i in 0..acc {
                w(&format!("mov.f32 %acc{i}, 0f00000000;"));
            }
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
        // (An 8-bit float `mma` of 16 x 8 x 32 takes its operands' bytes as a bf16 one of 16 x 8 x 16 does: the same
        // fragments, the same `ldmatrix`.)
        let mma = match (p.f8, p.half) {
            (true, false) if p.int8 => "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32",
            (true, false) => "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
            (true, true) => "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16",
            (false, false) => "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            (false, true) => "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16",
        };
        let products = |w: &mut dyn FnMut(&str), kk: u32| {
            for i in 0..mi {
                for j in 0..ni {
                    let c = (i * ni + j) * 4;
                    let b = (kk * nb + j / 2) * 4 + (j % 2) * 2;
                    let a = (kk * mi + i) * 4;
                    if p.half {
                        // 16-bit sums: row lane / 4's two in the first register, row 8 further's in the second.
                        let h = c / 2;
                        w(&format!(
                            "{mma} {{%hacc{h}, %hacc{}}}, {{%fa{a}, %fa{}, %fa{}, %fa{}}}, {{%fb{b}, %fb{}}}, {{%hacc{h}, %hacc{}}};",
                            h + 1,
                            a + 1,
                            a + 2,
                            a + 3,
                            b + 1,
                            h + 1
                        ));
                        continue;
                    }
                    let acc = if p.int8 { "%iacc" } else { "%acc" };
                    w(&format!(
                        "{mma} {{{acc}{c}, {acc}{}, {acc}{}, {acc}{}}}, {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%fb{b}, %fb{}}}, {{{acc}{c}, {acc}{}, {acc}{}, {acc}{}}};",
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
        if p.half {
            // The 16-bit sums as floats, where the ends read them.
            for q in 0..acc / 2 {
                w(&format!("mov.b32 {{%hx0, %hx1}}, %hacc{q};\ncvt.f32.f16 %acc{}, %hx0;\ncvt.f32.f16 %acc{}, %hx1;", 2 * q, 2 * q + 1));
            }
        }
        if p.int8 {
            // The integer sums as floats (exact under 2^24, and rounded to the nearest above).
            for i in 0..acc {
                w(&format!("cvt.rn.f32.s32 %acc{i}, %iacc{i};"));
            }
        }
        // The results: a thread's two neighbours of row lane / 4 and of 8 rows further, columns (lane % 4) * 2 of each
        // 8 of the warp's outputs. %r34 the row, %r35 the output; %rd12 where the results go.
        w(&format!("shr.u32 %r34, %r5, 2;\nmad.lo.u32 %r34, %r14, {wtm}, %r34;\nadd.u32 %r34, %r34, %r6;"));
        w(&format!("and.b32 %r35, %r5, 3;\nshl.b32 %r35, %r35, 1;\nmad.lo.u32 %r35, %r15, {wout}, %r35;\nadd.u32 %r35, %r35, %r7;"));
        w(&format!(
            "mul.wide.u32 %rd12, %r34, {};\nadd.u32 %r36, %r35, {};\nmul.wide.u32 %rd13, %r36, 2;\nadd.u64 %rd12, %rd12, %rd13;\nadd.u64 %rd12, %rd12, %rd2;",
            stride * 2,
            p.out_at
        ));
        let starts = p.start || p.gated.is_some();
        if starts {
            // The start's place (rows of n).
            w(&format!(
                "mul.wide.u32 %rd14, %r34, {};\nmul.wide.u32 %rd13, %r35, 2;\nadd.u64 %rd14, %rd14, %rd13;\nadd.u64 %rd14, %rd14, %rd5;",
                p.n * 2
            ));
        }
        if let Some(at) = p.gated {
            // The gates' place (the same for every row).
            w(&format!("add.u32 %r36, %r35, {at};\nmul.wide.u32 %rd15, %r36, 2;\nadd.u64 %rd15, %rd15, %rd6;"));
        }
        if p.bias {
            w("mul.wide.u32 %rd16, %r35, 2;\nadd.u64 %rd16, %rd16, %rd7;");
        }
        if p.scales {
            w(&format!("add.u32 %r36, %r35, {};\nmul.wide.u32 %rd17, %r36, 4;\nadd.u64 %rd17, %rd17, %rd8;", p.w_at));
        }
        if ragged {
            // Which of the thread's rows are rows of the product.
            for i in 0..2 * mi {
                w(&format!("add.u32 %r36, %r34, {};\nsetp.lt.u32 %q{i}, %r36, {};", i * 8, p.m));
            }
        }
        if p.row_scales {
            // The thread's rows' scales (the last row's for rows past the end).
            for i in 0..2 * mi {
                w(&format!(
                    "add.u32 %r36, %r34, {};\nmin.u32 %r36, %r36, {};\nmul.wide.u32 %rd18, %r36, 4;\nadd.u64 %rd18, %rd18, %rd9;",
                    i * 8,
                    p.m - 1
                ));
                w(&format!("ld.global.f32 %rs{i}, [%rd18];"));
            }
        }
        if let Some(apart) = p.levels {
            // Each of the thread's rows' gates, its level's (the last row's for rows past the end), into the
            // registers of `%lg`: two neighbours an output's 8.
            for i in 0..2 * mi {
                w(&format!(
                    "add.u32 %r36, %r34, {};\nmin.u32 %r36, %r36, {};\nmul.wide.u32 %rd18, %r36, 4;\nadd.u64 %rd18, %rd18, %rd20;",
                    i * 8,
                    p.m - 1
                ));
                w("ld.global.b32 %r36, [%rd18];");
                w(&format!("mul.wide.u32 %rd18, %r36, {};\nadd.u64 %rd18, %rd18, %rd15;", apart * 2));
                for j in 0..nout {
                    w(&format!("ld.global.b32 %lg{}, [%rd18+{}];", i * nout + j, j * 8 * 2));
                }
            }
        }
        // bf16 pairs as floats: the low number shifted up, the high one with the low bits cleared.
        let unpack = |w: &mut dyn FnMut(&str), from: &str, lo: &str, hi: &str| {
            w(&format!("shl.b32 %h3, {from}, 16;\nmov.b32 {lo}, %h3;\nand.b32 %h3, {from}, 0xffff0000;\nmov.b32 {hi}, %h3;"));
        };
        // What every row of an output shares, and a thread's starts, all read before any result is written: a start
        // may be the results' own rows, so a load after a store waits for it, and loads one after the other each
        // wait the memory's latency. The fragments' registers are free by now, and as many as a thread's starts.
        let start_reg = |j: u32, i: u32, half: u32| {
            let at = (j * mi + i) * 2 + half;
            let fa = 2 * mi * 4;
            if at < fa { format!("%fa{at}") } else { format!("%fb{}", at - fa) }
        };
        assert!(nout * mi * 2 <= 2 * mi * 4 + 2 * nb * 4, "the starts fit the fragments' registers");
        for j in 0..nout {
            if p.gated.is_some() && p.levels.is_none() {
                w(&format!("ld.global.b32 %gt{j}, [%rd15+{}];", j * 8 * 2));
            }
            if p.bias {
                w(&format!("ld.global.b32 %cb{j}, [%rd16+{}];", j * 8 * 2));
            }
            if p.scales {
                w(&format!("ld.global.v2.f32 {{%cs{}, %cs{}}}, [%rd17+{}];", 2 * j, 2 * j + 1, j * 8 * 4));
                if p.pair != 0 {
                    w(&format!("ld.global.v2.f32 {{%cz{}, %cz{}}}, [%rd17+{}];", 2 * j, 2 * j + 1, (j * 8 + p.pair) * 4));
                }
            }
            if starts {
                for i in 0..mi {
                    for half in 0..2 {
                        let row = i * 16 + half * 8;
                        let guard = if ragged { format!("@%q{} ", 2 * i + half) } else { String::new() };
                        w(&format!("{guard}ld.global.b32 {}, [%rd14+{}];", start_reg(j, i, half), (row * p.n + j * 8) * 2));
                    }
                }
            }
        }
        // exp(x) into `to` (from %t15 free): 2^(x / ln 2).
        let exp = |w: &mut dyn FnMut(&str), to: &str, x: &str| w(&format!("mul.f32 {to}, {x}, 0f3FB8AA3B;\nex2.approx.ftz.f32 {to}, {to};"));
        // silu(x) = x / (1 + exp(-x)), into `to`.
        let silu = |w: &mut dyn FnMut(&str), to: &str, x: &str| {
            w(&format!("neg.f32 %t8, {x};"));
            exp(w, "%t8", "%t8");
            w(&format!("add.f32 %t8, %t8, 0f3F800000;\ndiv.full.f32 {to}, {x}, %t8;"));
        };
        // GELU by its tanh approximation: x / 2 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 x^3))), tanh(a) as
        // 1 - 2 / (exp(2a) + 1).
        let gelu_tanh = |w: &mut dyn FnMut(&str), to: &str, x: &str| {
            w(&format!("mul.f32 %t8, {x}, {x};\nmul.f32 %t8, %t8, {x};\nmul.f32 %t8, %t8, 0f3D372713;\nadd.f32 %t8, %t8, {x};"));
            w("mul.f32 %t8, %t8, 0f3F4C422A;\nadd.f32 %t8, %t8, %t8;");
            exp(w, "%t8", "%t8");
            w("add.f32 %t8, %t8, 0f3F800000;\ndiv.full.f32 %t8, 0f40000000, %t8;\nsub.f32 %t8, 0f3F800000, %t8;");
            w(&format!("add.f32 %t8, %t8, 0f3F800000;\nmul.f32 %t9, {x}, 0f3F000000;\nmul.f32 {to}, %t9, %t8;"));
        };
        // MOSS-Image's capped gate of `out` (the hidden number) and %t15 (its gate), into `out`: tanh(a) as
        // 1 - 2 / (exp(2a) + 1).
        let situ = |w: &mut dyn FnMut(&str), out: &str| {
            let tanh = |w: &mut dyn FnMut(&str), to: &str, x: &str, twice: f32| {
                w(&format!("mul.f32 %t8, {x}, 0f{:08X};", twice.to_bits()));
                exp(w, "%t8", "%t8");
                w("add.f32 %t8, %t8, 0f3F800000;\ndiv.full.f32 %t8, 0f40000000, %t8;");
                w(&format!("sub.f32 {to}, 0f3F800000, %t8;"));
            };
            tanh(w, "%t9", out, 2.0 / 25.0);
            tanh(w, "%t10", "%t15", 2.0 / 4.0);
            w("neg.f32 %t8, %t15;");
            exp(w, "%t8", "%t8");
            w("add.f32 %t8, %t8, 0f3F800000;\ndiv.full.f32 %t10, %t10, %t8;");
            w(&format!("mul.f32 %t9, %t9, 0f{:08X};\nmul.f32 {out}, %t9, %t10;", 100f32.to_bits()));
        };
        // GELU with the error function: x / 2 * (1 + erf(x / sqrt 2)), erf by Abramowitz and Stegun's 7.1.26 as
        // the Vulkan kernels compute it.
        let gelu_erf = |w: &mut dyn FnMut(&str), to: &str, x: &str| {
            w(&format!("mul.f32 %t10, {x}, 0f3F3504F3;\nabs.f32 %t11, %t10;"));
            w("fma.rn.f32 %t12, %t11, 0f3EA7BA05, 0f3F800000;\ndiv.full.f32 %t12, 0f3F800000, %t12;");
            w("mov.f32 %t13, 0f3F87DC22;");
            for c in ["0fBFBA00E3", "0f3FB5F0E3", "0fBE91A98F", "0f3E827906"] {
                w(&format!("fma.rn.f32 %t13, %t13, %t12, {c};"));
            }
            w("mul.f32 %t13, %t13, %t12;\nmul.f32 %t14, %t11, %t11;\nneg.f32 %t14, %t14;");
            exp(w, "%t14", "%t14");
            w("mul.f32 %t13, %t13, %t14;\nsub.f32 %t13, 0f3F800000, %t13;\ncopysign.f32 %t13, %t10, %t13;");
            w(&format!("add.f32 %t13, %t13, 0f3F800000;\nmul.f32 %t9, {x}, 0f3F000000;\nmul.f32 {to}, %t9, %t13;"));
        };
        // A float rounded to the nearest bf16, kept a float (a layer's result before its activation).
        let round =
            |w: &mut dyn FnMut(&str), x: &str| w(&format!("cvt.rn.bf16x2.f32 %h2, {x}, {x};\nand.b32 %h2, %h2, 0xffff0000;\nmov.b32 {x}, %h2;"));
        for j in 0..nout {
            if p.gated.is_some() && p.levels.is_none() {
                unpack(&mut w, &format!("%gt{j}"), "%t4", "%t5");
            }
            if p.bias {
                unpack(&mut w, &format!("%cb{j}"), "%t6", "%t7");
            }
            for i in 0..mi {
                for half in 0..2 {
                    let c = (i * ni + j) * 4 + half * 2;
                    let row = i * 16 + half * 8;
                    let at = (row * stride + j * 8) * 2;
                    let guard = if ragged { format!("@%q{} ", 2 * i + half) } else { String::new() };
                    let second = (i * ni + j + nout) * 4 + half * 2;
                    if starts {
                        unpack(&mut w, &start_reg(j, i, half), "%t2", "%t3");
                    }
                    if p.levels.is_some() {
                        unpack(&mut w, &format!("%lg{}", (2 * i + half) * nout + j), "%t4", "%t5");
                    }
                    // The two neighbours' values, each through the layer's ends, into %t0 and %t1.
                    for (e, out) in [(0u32, "%t0"), (1, "%t1")] {
                        w(&format!("mov.f32 {out}, %acc{};", c + e));
                        if p.row_scales {
                            w(&format!("mul.f32 {out}, {out}, %rs{};", 2 * i + half));
                        }
                        if p.scales {
                            w(&format!("mul.f32 {out}, {out}, %cs{};", 2 * j + e));
                        }
                        if p.pair != 0 {
                            w(&format!("mov.f32 %t15, %acc{};", second + e));
                            if p.row_scales {
                                w(&format!("mul.f32 %t15, %t15, %rs{};", 2 * i + half));
                            }
                            if p.scales {
                                w(&format!("mul.f32 %t15, %t15, %cz{};", 2 * j + e));
                            }
                            if p.situ {
                                situ(&mut w, out);
                            } else {
                                if p.tanh {
                                    gelu_tanh(&mut w, out, out);
                                } else {
                                    silu(&mut w, out, out);
                                }
                                w(&format!("mul.f32 {out}, {out}, %t15;"));
                            }
                        }
                        let (start, gate, b) = (format!("%t{}", 2 + e), format!("%t{}", 4 + e), format!("%t{}", 6 + e));
                        if p.gated.is_some() {
                            w(&format!("fma.rn.f32 {out}, {gate}, {out}, {start};"));
                        } else if p.start {
                            w(&format!("add.f32 {out}, {out}, {start};"));
                        }
                        if p.bias {
                            w(&format!("add.f32 {out}, {out}, {b};"));
                        }
                        if p.gelu || p.silu {
                            if p.bias {
                                round(&mut w, out);
                            }
                            if p.silu {
                                silu(&mut w, out, out);
                            } else if p.tanh {
                                gelu_tanh(&mut w, out, out);
                            } else {
                                gelu_erf(&mut w, out, out);
                            }
                        }
                    }
                    w(&format!("cvt.rn.bf16x2.f32 %r36, %t1, %t0;\n{guard}st.global.b32 [%rd12+{at}], %r36;"));
                }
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

    #[test]
    fn a_buffer_s_address_is_never_written_over() {
        let plain = Product::new(256, 512, 1024);
        let ends = [
            plain,
            Product { bias: true, scales: true, row_scales: true, f8: true, ..plain },
            Product { start: true, bias: true, ..plain },
            Product { gated: Some(0), levels: Some(4096), ..plain },
        ];
        for p in ends {
            let text = p.ptx();
            // (Each address is read from its parameter, then made one of the card's memory.)
            let held: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("cvta.to.global.u64 ")?.split(',').next()).collect();
            assert_eq!(held.len(), p.buffers() as usize);
            for register in held {
                let writes = text.lines().filter(|l| l.split_once(' ').is_some_and(|(_, to)| to.split(',').next() == Some(register))).count();
                assert_eq!(writes, 2, "{register} is written over");
            }
        }
    }

    #[test]
    fn a_pair_s_block_holds_half_as_many_outputs_and_ragged_rows_are_guarded() {
        let p = Product { pair: 1024, ..Product::new(200, 512, 128) };
        assert!(p.fits());
        // 2 blocks of rows (the second ragged) by 4 blocks of 128 outputs.
        assert_eq!(p.groups(), [8, 1, 1]);
        let text = p.ptx();
        assert_eq!(text.matches("ex2.approx").count(), 2 * 4 * 4 * 2);
        assert!(text.contains("min.u32 %r11, %r11, 199;") && text.contains("@%q7 st.global"));
        let g = Product { gated: Some(6144), ..Product::new(256, 512, 128) };
        assert_eq!((g.buffers(), g.ptx().matches("fma.rn.f32").count()), (5, 2 * 4 * 8 * 2));
        assert!(!Product { pair: 64, gated: Some(0), ..Product::new(256, 512, 128) }.fits());
    }
}
