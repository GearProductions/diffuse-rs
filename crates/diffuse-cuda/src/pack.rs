//! Rows of bf16 numbers packed to 8-bit floats (e4m3) on the card, with a scale a row: the input of a product of
//! 8-bit floats (`gemm::Product::f8` with `row_scales`). A row's numbers over its largest magnitude times the target
//! (448, the largest e4m3, as `diffuse_spirv::gemm::pack_fp8` packs weights on the CPU), the nearest e4m3 (ties to
//! even, saturating), and the scale that largest magnitude over the target (1 for a row of zeros). A smaller target
//! keeps a product's sums small enough for 16-bit floats (`gemm::Product::half`); an 8-bit float's precision is the
//! same over its range, so only numbers under a 512th of the row's largest lose any.

/// The packing of `rows` rows of `k` numbers.
#[derive(Clone, Copy, Debug)]
pub struct Pack {
    pub rows: u32,
    pub k: u32,
    /// What the row's largest magnitude becomes: `Pack::FULL`, or less for 16-bit sums; `Pack::INT` for integers.
    pub target: f32,
    /// Codes are 8-bit integers (s8, the nearest, ties to even), not e4m3: for `gemm::Product::int8`.
    pub int8: bool,
}

const THREADS: u32 = 256;

impl Pack {
    /// The largest e4m3.
    pub const FULL: f32 = 448.0;
    /// The largest 8-bit integer a code takes (-127 to 127, symmetric).
    pub const INT: f32 = 127.0;

    pub fn threads(&self) -> u32 {
        THREADS
    }

    /// A block a row.
    pub fn groups(&self) -> [u32; 3] {
        [self.rows, 1, 1]
    }

    /// The PTX module; its kernel is `pack(rows, codes, scales)`: the bf16 rows, `rows` x `k` bytes of codes,
    /// `rows` floats.
    pub fn ptx(&self) -> String {
        let p = *self;
        assert!(p.k.is_multiple_of(8), "a row is read 8 numbers at a time");
        let chunks = p.k / 8;
        let mut s = String::new();
        let mut w = |line: &str| {
            s.push_str(line);
            s.push('\n');
        };
        // (`cvt` to e4m3 pairs from Ada on, in PTX 8.1 and later: 8.4, as the products of 8-bit floats.)
        // (Integers from Ampere on.)
        let head = if p.int8 { ".version 7.0\n.target sm_80" } else { ".version 8.4\n.target sm_89" };
        w(&format!("{head}\n.address_size 64\n.shared .align 4 .f32 most[8];"));
        w(&format!(".visible .entry pack(.param .u64 p0, .param .u64 p1, .param .u64 p2)\n.maxntid {THREADS}, 1, 1\n{{"));
        w(".reg .pred %p<4>;\n.reg .b32 %r<32>;\n.reg .b64 %rd<16>;\n.reg .f32 %f<24>;\n.reg .b16 %c<4>;");
        w("ld.param.u64 %rd0, [p0];\nld.param.u64 %rd1, [p1];\nld.param.u64 %rd2, [p2];");
        w("cvta.to.global.u64 %rd0, %rd0;\ncvta.to.global.u64 %rd1, %rd1;\ncvta.to.global.u64 %rd2, %rd2;");
        // %r0 the thread, %r1 the row; %rd3 the row's numbers, %rd4 its codes.
        w("mov.u32 %r0, %tid.x;\nmov.u32 %r1, %ctaid.x;");
        w(&format!("mul.wide.u32 %rd3, %r1, {};\nadd.u64 %rd3, %rd3, %rd0;\nmul.wide.u32 %rd4, %r1, {};\nadd.u64 %rd4, %rd4, %rd1;", p.k * 2, p.k));
        // Eight bf16 at chunk %r2 into %f0 to %f7.
        let load = |w: &mut dyn FnMut(&str)| {
            w("mul.wide.u32 %rd5, %r2, 16;\nadd.u64 %rd5, %rd5, %rd3;\nld.global.v4.b32 {%r4, %r5, %r6, %r7}, [%rd5];");
            for i in 0..4 {
                w(&format!(
                    "shl.b32 %r8, %r{}, 16;\nmov.b32 %f{}, %r8;\nand.b32 %r8, %r{}, 0xffff0000;\nmov.b32 %f{}, %r8;",
                    4 + i,
                    2 * i,
                    4 + i,
                    2 * i + 1
                ));
            }
        };
        // The largest magnitude: each thread's chunks, then the warp's, then the block's.
        w("mov.f32 %f20, 0f00000000;\nmov.u32 %r2, %r0;");
        w(&format!("MOST:\nsetp.ge.u32 %p0, %r2, {chunks};\n@%p0 bra MOSTED;"));
        load(&mut w);
        for i in 0..8 {
            w(&format!("abs.f32 %f{i}, %f{i};\nmax.f32 %f20, %f20, %f{i};"));
        }
        w(&format!("add.u32 %r2, %r2, {THREADS};\nbra MOST;\nMOSTED:"));
        for d in [16, 8, 4, 2, 1] {
            w(&format!("shfl.sync.bfly.b32 %f21, %f20, {d}, 31, 0xffffffff;\nmax.f32 %f20, %f20, %f21;"));
        }
        w(
            "shr.u32 %r9, %r0, 5;\nand.b32 %r10, %r0, 31;\nsetp.eq.u32 %p1, %r10, 0;\nshl.b32 %r11, %r9, 2;\nmov.u32 %r12, most;\nadd.u32 %r11, %r11, %r12;",
        );
        w("@%p1 st.shared.f32 [%r11], %f20;\nbar.sync 0;");
        w("ld.shared.f32 %f20, [%r12];");
        for i in 1..THREADS / 32 {
            w(&format!("ld.shared.f32 %f21, [%r12+{}];\nmax.f32 %f20, %f20, %f21;", i * 4));
        }
        // The scale, and what a number is multiplied by: the target over the largest (1 and 1 for a row of zeros).
        let target = format!("0f{:08X}", p.target.to_bits());
        w("setp.gt.f32 %p2, %f20, 0f00000000;\nmov.f32 %f22, 0f3F800000;\nmov.f32 %f23, 0f3F800000;");
        w(&format!("@%p2 div.rn.f32 %f22, %f20, {target};\n@%p2 div.rn.f32 %f23, {target}, %f20;"));
        w("setp.eq.u32 %p3, %r0, 0;\nmul.wide.u32 %rd6, %r1, 4;\nadd.u64 %rd6, %rd6, %rd2;\n@%p3 st.global.f32 [%rd6], %f22;");
        // The codes, two numbers a `cvt` (the first in the low byte).
        w("mov.u32 %r2, %r0;");
        w(&format!("CODES:\nsetp.ge.u32 %p0, %r2, {chunks};\n@%p0 bra DONE;"));
        load(&mut w);
        for i in 0..8 {
            w(&format!("mul.f32 %f{i}, %f{i}, %f23;"));
        }
        if p.int8 {
            // The nearest integer (ties to even), within -127 and 127, four bytes a register (the first lowest).
            for i in 0..8 {
                w(&format!("cvt.rni.s32.f32 %r{}, %f{i};\nmin.s32 %r{0}, %r{0}, 127;\nmax.s32 %r{0}, %r{0}, -127;", 16 + i));
            }
            for (reg, first) in [(13, 16), (14, 20)] {
                w(&format!("and.b32 %r{reg}, %r{first}, 255;"));
                for b in 1..4 {
                    w(&format!("and.b32 %r24, %r{}, 255;\nshl.b32 %r24, %r24, {};\nor.b32 %r{reg}, %r{reg}, %r24;", first + b, 8 * b));
                }
            }
        } else {
            for i in 0..4 {
                w(&format!("cvt.rn.satfinite.e4m3x2.f32 %c{i}, %f{}, %f{};", 2 * i + 1, 2 * i));
            }
            w("mov.b32 %r13, {%c0, %c1};\nmov.b32 %r14, {%c2, %c3};");
        }
        w("mul.wide.u32 %rd7, %r2, 8;\nadd.u64 %rd7, %rd7, %rd4;\nst.global.v2.b32 [%rd7], {%r13, %r14};");
        w(&format!("add.u32 %r2, %r2, {THREADS};\nbra CODES;\nDONE:\nret;\n}}"));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_a_block_and_its_numbers_go_eight_at_a_time() {
        let p = Pack { rows: 4608, k: 3072, target: Pack::FULL, int8: false };
        let text = p.ptx();
        assert_eq!(p.groups(), [4608, 1, 1]);
        assert!(text.contains(".visible .entry pack(") && text.contains("setp.ge.u32 %p0, %r2, 384;"));
        // 448 is 0x43E00000, 8 is 0x41000000.
        assert!(text.contains("div.rn.f32 %f23, 0f43E00000, %f20;"));
        assert!(Pack { target: 8.0, ..p }.ptx().contains("div.rn.f32 %f23, 0f41000000, %f20;"));
        assert_eq!(text.matches("cvt.rn.satfinite.e4m3x2.f32").count(), 4);
    }
}
