//! Attention inside windows of a video in PTX: each token of a volume of frames, rows and columns looks at the tokens
//! around it (11 x 11 x 11 of them in LTX-2.5's diffusion decoder), head by head: `out = softmax(q kT) v` over them.
//!
//! A block holds the queries of a brick: `QT` frames of a group (a row of the table below) by 8 x 8 tokens, one head.
//! The keys and values its queries see lie in a slab a little larger; they are copied into shared memory one key frame
//! at a time. A warp holds one or two tiles of 16 queries, 4 frames x 2 x 2: its keys of a frame are the 2 x 2 windows'
//! union (12 x 12 for a window of 11 x 11), 16 at a time, of which a query's own window is let through by a mask of
//! bits and the others get no weight: 1.5 times the products of the exact windows, all of them on the tensor cores.
//! Scores are taken as bounded (queries and keys normed), so the softmax is a running sum of `2^score`: nothing is
//! rescaled on the way. The scores' scale, with the base-2 logarithm of e, is in the queries already.
//!
//! Which frames a group's queries are, where their results go, which frames their keys come from and which of the
//! queries see them, is read from a table, so that one kernel serves a clip's middle and its ends, a ring of frames
//! (a long clip's keys, a few frames at a time), and keyframes that are looked at beside the clip's own.

/// Frames of queries a group.
pub const QT: u32 = 4;
/// Rows and columns of a brick, and of a tile.
const BRICK: u32 = 8;
const TILE: u32 = 2;
/// A head's numbers.
pub const DIM: u32 = 64;
/// Numbers of the table before a group's key frames: its queries' frames, their results' frames, how many key frames.
pub const HEAD: u32 = 12;
/// A query frame that is none.
pub const NONE: u32 = u32::MAX;

/// An attention in windows, and how its blocks are cut.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    /// Groups of query frames (rows of the table), and the most key frames of a group (the table's row is
    /// `HEAD + 2 * entries` numbers: a key frame, then the bits of the group's queries that see it).
    pub groups: u32,
    pub entries: u32,
    /// Tokens of a frame.
    pub rows: u32,
    pub cols: u32,
    pub heads: u32,
    /// The window's rows and columns.
    pub kh: u32,
    pub kw: u32,
    /// At a frame's border the window moves inward and stays whole; or (false) it is cut there.
    pub shifted: bool,
    /// Queries: rows of `q_stride` numbers, a head's `DIM` from `q_at + head * DIM`; keys and values likewise in rows
    /// of `kv_stride`.
    pub q_stride: u32,
    pub q_at: u32,
    pub kv_stride: u32,
    pub k_at: u32,
    pub v_at: u32,
    pub out_stride: u32,
    pub out_at: u32,
    /// One more buffer: for each query token and head, a float its scores are lowered by (scores that could pass
    /// what `2^score` can be in a float).
    pub shifts: bool,
    /// Warps of a block (16, a tile each; or 8, two each) and key frames in shared memory at once (1 or 2).
    pub warps: u32,
    pub stages: u32,
}

impl Window {
    pub fn threads(&self) -> u32 {
        32 * self.warps
    }

    fn slab(&self) -> (u32, u32) {
        (BRICK + self.kh - 1, BRICK + self.kw - 1)
    }

    /// Bytes of a key frame's slab: keys and values.
    fn stage(&self) -> u32 {
        let (h, w) = self.slab();
        h * w * 4 * DIM
    }

    pub fn shared(&self) -> u32 {
        self.stages * self.stage()
    }

    /// Along x the groups, brick of columns after brick of columns; along y the bricks of rows; along z the heads: the
    /// blocks that run together share most of their keys.
    pub fn grid(&self) -> [u32; 3] {
        [self.groups * self.cols.div_ceil(BRICK), self.rows.div_ceil(BRICK), self.heads]
    }

    pub fn row(&self) -> u32 {
        HEAD + 2 * self.entries
    }

    /// The products a run makes, in operations, for a rate: those of the windows alone (`frames` of queries, `keys`
    /// key frames a query).
    pub fn flops(&self, frames: u32, keys: u32) -> f64 {
        (frames * self.rows * self.cols) as f64 * (keys * self.kh * self.kw) as f64 * (self.heads * DIM * 4) as f64
    }

    /// The PTX module; its kernel is `window(queries, keys and values, table, results[, shifts])`.
    pub fn ptx(&self) -> String {
        let p = *self;
        assert!((p.warps == 8 || p.warps == 16) && (p.stages == 1 || p.stages == 2), "a block is 16 tiles");
        let threads = p.threads();
        let per_warp = 16 / p.warps;
        let (sh, sw) = p.slab();
        let (th, tw) = (TILE + p.kh - 1, TILE + p.kw - 1);
        // Keys of a tile a frame, by sixteens; those past the last are keys again, with no weight.
        let sets = (th * tw).div_ceil(16);
        assert!(sets >= 2 && th < 32 && tw < 32);
        let words = (sets * 16).div_ceil(32);
        let pieces = (sh * sw * 16).div_ceil(threads);
        let (kh, kw) = if p.shifted { (p.kh.min(p.rows), p.kw.min(p.cols)) } else { (p.kh, p.kw) };
        let mut s = String::new();
        let mut w = |line: &str| {
            s.push_str(line);
            s.push('\n');
        };
        w(".version 7.0\n.target sm_80\n.address_size 64\n.extern .shared .align 128 .b8 smem[];");
        let params: Vec<String> = (0..4 + u32::from(p.shifts)).map(|i| format!(".param .u64 p{i}")).collect();
        w(&format!(".visible .entry window({})\n.maxntid {threads}, 1, 1\n{{", params.join(", ")));
        w(&format!(
            ".reg .pred %p<8>;\n.reg .pred %ok<{}>;\n.reg .b32 %r<64>;\n.reg .b64 %rd<24>;\n.reg .b32 %go<{pieces}>;\n.reg .b32 %so<{pieces}>;\n\
             .reg .b32 %fq<{}>;\n.reg .f32 %o<{}>;\n.reg .f32 %sum<{}>;\n.reg .f32 %lo<{}>;\n.reg .b32 %m<{}>;\n.reg .b32 %tb<{per_warp}>;\n\
             .reg .b32 %xk<{}>;\n.reg .b32 %xv<{}>;\n.reg .b32 %kr<{sets}>;\n.reg .b32 %vr<{sets}>;\n.reg .b64 %oa<{}>;\n\
             .reg .b32 %fk<4>;\n.reg .b32 %fv<4>;\n.reg .b32 %fp<4>;\n.reg .f32 %s<8>;\n.reg .b32 %b<8>;\n.reg .b32 %mk<4>;\n.reg .f32 %t<8>;",
            2 * per_warp,
            16 * per_warp,
            32 * per_warp,
            2 * per_warp,
            2 * per_warp,
            words * per_warp,
            4 * per_warp,
            4 * per_warp,
            2 * per_warp,
        ));
        // %rd0 the queries, %rd1 the keys and values, %rd2 the group's row of the table, %rd3 the results, %rd4 the shifts.
        for i in 0..params.len() {
            w(&format!("ld.param.u64 %rd{i}, [p{i}];\ncvta.to.global.u64 %rd{i}, %rd{i};"));
        }
        // %r0 the thread, %r1 its warp, %r2 its lane, %r3 the group, %r4 the head, %r5 and %r6 the brick's first row and
        // column, %r7 shared memory.
        w("mov.u32 %r0, %tid.x;\nshr.u32 %r1, %r0, 5;\nand.b32 %r2, %r0, 31;\nmov.u32 %r8, %ctaid.x;\nmov.u32 %r7, smem;");
        w(&format!("rem.u32 %r3, %r8, {0};\ndiv.u32 %r6, %r8, {0};\nshl.b32 %r6, %r6, 3;\nmov.u32 %r5, %ctaid.y;\nshl.b32 %r5, %r5, 3;", p.groups));
        w(&format!("mov.u32 %r4, %ctaid.z;\nmul.wide.u32 %rd5, %r3, {};\nadd.u64 %rd2, %rd2, %rd5;", p.row() * 4));
        // Where the window of row (or column) `at` starts, of `len`: moved inward, or as it falls (then maybe under 0).
        let start = |w: &mut dyn FnMut(&str), to: &str, at: &str, len: u32, k: u32, full: u32| {
            w(&format!("sub.s32 {to}, {at}, {};", full / 2));
            if p.shifted {
                w(&format!("max.s32 {to}, {to}, 0;\nmin.s32 {to}, {to}, {};", len - k));
            }
        };
        // %r9 and %r10 the slab's first row and column.
        start(&mut w, "%r9", "%r5", p.rows, kh, p.kh);
        start(&mut w, "%r10", "%r6", p.cols, kw, p.kw);
        // The thread's pieces of 16 bytes of a key frame's slab: where each lies in a frame of keys and values, and in
        // shared memory. A key's slot is its numbers (128 bytes), then its value's; the eight pieces of each are
        // swapped by the key's place, so that the eight keys an `ldmatrix` reads lie in eight banks.
        for i in 0..pieces {
            w(&format!("add.u32 %r11, %r0, {};\nshr.u32 %r12, %r11, 4;\nmin.u32 %r12, %r12, {};\nand.b32 %r13, %r11, 15;", i * threads, sh * sw - 1));
            w(&format!("div.u32 %r14, %r12, {sw};\nrem.u32 %r15, %r12, {sw};"));
            w(&format!("add.s32 %r16, %r14, %r9;\nmax.s32 %r16, %r16, 0;\nmin.s32 %r16, %r16, {};", p.rows - 1));
            w(&format!("add.s32 %r17, %r15, %r10;\nmax.s32 %r17, %r17, 0;\nmin.s32 %r17, %r17, {};", p.cols - 1));
            w(&format!("mad.lo.u32 %r16, %r16, {}, %r17;\nmul.lo.u32 %r16, %r16, {};", p.cols, p.kv_stride * 2));
            w(&format!("and.b32 %r18, %r13, 7;\nshl.b32 %r17, %r18, 4;\nadd.u32 %r16, %r16, %r17;\nmad.lo.u32 %r16, %r4, {}, %r16;", DIM * 2));
            w(&format!("setp.lt.u32 %p0, %r13, 8;\nselp.b32 %r17, {}, {}, %p0;\nadd.u32 %go{i}, %r16, %r17;", p.k_at * 2, p.v_at * 2));
            w(&format!(
                "mad.lo.u32 %r17, %r14, {tw}, %r15;\nand.b32 %r17, %r17, 7;\nxor.b32 %r17, %r17, %r18;\nand.b32 %r18, %r13, 8;\nor.b32 %r17, %r17, %r18;"
            ));
            w(&format!("shl.b32 %r17, %r17, 4;\nshl.b32 %so{i}, %r12, 8;\nadd.u32 %so{i}, %so{i}, %r17;"));
        }
        // The keys a lane reads of each sixteen, from the tile's first key: of `K`, lane % 8 and 8 more for lanes 16 on;
        // of `V` (read transposed), lane % 8 and 8 more for odd eights of lanes.
        for (reg, shift) in [("%kr", 4), ("%vr", 3)] {
            for g in 0..sets {
                w(&format!("and.b32 %r11, %r2, 7;\nshr.u32 %r12, %r2, {shift};\nand.b32 %r12, %r12, 1;\nshl.b32 %r12, %r12, 3;"));
                w(&format!("add.u32 %r11, %r11, %r12;\nadd.u32 %r11, %r11, {};", g * 16));
                // (Past the last key: the key 16 before, whose pieces are swapped the same way.)
                w(&format!("setp.ge.u32 %p0, %r11, {};\n@%p0 sub.u32 %r11, %r11, 16;", th * tw));
                w(&format!("div.u32 %r12, %r11, {tw};\nrem.u32 %r13, %r11, {tw};\nmad.lo.u32 %r12, %r12, {sw}, %r13;\nshl.b32 {reg}{g}, %r12, 8;"));
            }
        }
        // The lane's two queries of a tile of 4 x 2 x 2: `lane / 4` and 8 further, at the same row and column, two frames
        // apart. %r20 the first's frame of the group, %r21 and %r22 its row and column of the tile, %r23 its first two
        // numbers of each eight.
        w(
            "shr.u32 %r20, %r2, 4;\nshr.u32 %r21, %r2, 3;\nand.b32 %r21, %r21, 1;\nshr.u32 %r22, %r2, 2;\nand.b32 %r22, %r22, 1;\nand.b32 %r23, %r2, 3;\nshl.b32 %r23, %r23, 1;",
        );
        for n in 0..per_warp {
            // %r24 and %r25 the tile's first row and column in the volume, %r26 and %r27 where its keys start.
            w(&format!("mad.lo.u32 %r11, %r1, {per_warp}, {n};\nshr.u32 %r12, %r11, 2;\nshl.b32 %r12, %r12, 1;\nadd.u32 %r24, %r5, %r12;"));
            w("and.b32 %r12, %r11, 3;\nshl.b32 %r12, %r12, 1;\nadd.u32 %r25, %r6, %r12;");
            // (A tile past the last row or column takes the last's keys, with nothing written at the end.)
            w(&format!("min.u32 %r28, %r24, {};\nmin.u32 %r29, %r25, {};", p.rows - 1, p.cols - 1));
            start(&mut w, "%r26", "%r28", p.rows, kh, p.kh);
            start(&mut w, "%r27", "%r29", p.cols, kw, p.kw);
            w("sub.s32 %r12, %r26, %r9;\nsub.s32 %r13, %r27, %r10;");
            w(&format!("mad.lo.u32 %tb{n}, %r12, {sw}, %r13;\nshl.b32 %tb{n}, %tb{n}, 8;\nadd.u32 %tb{n}, %tb{n}, %r7;"));
            w(&format!("mad.lo.u32 %r12, %r12, {tw}, %r13;\nadd.u32 %r12, %r12, %r2;\nand.b32 %r12, %r12, 7;"));
            for kk in 0..4 {
                let i = n * 4 + kk;
                w(&format!(
                    "shr.u32 %r13, %r2, 3;\nand.b32 %r13, %r13, 1;\nadd.u32 %r13, %r13, {};\nxor.b32 %r13, %r13, %r12;\nshl.b32 %xk{i}, %r13, 4;",
                    2 * kk
                ));
                w(&format!(
                    "shr.u32 %r13, %r2, 4;\nadd.u32 %r13, %r13, {};\nxor.b32 %r13, %r13, %r12;\nshl.b32 %xv{i}, %r13, 4;\nadd.u32 %xv{i}, %xv{i}, {};",
                    2 * kk,
                    DIM * 2
                ));
            }
            // The lane's queries' row and column, %r28 and %r29; whether there are such.
            w(&format!(
                "add.u32 %r28, %r24, %r21;\nadd.u32 %r29, %r25, %r22;\nsetp.lt.u32 %p1, %r28, {};\nsetp.lt.u32 %p2, %r29, {};\nand.pred %p1, %p1, %p2;",
                p.rows, p.cols
            ));
            w(&format!("min.u32 %r28, %r28, {};\nmin.u32 %r29, %r29, {};", p.rows - 1, p.cols - 1));
            // Which of the tile's keys a frame are in the queries' window: a bit a key, `th` rows of `tw`. The rows' bits
            // in %r30, the columns' in %r31: the window's, and those inside the frame.
            for (bits, at, base, len, k, full) in [("%r30", "%r28", "%r26", p.rows, kh, p.kh), ("%r31", "%r29", "%r27", p.cols, kw, p.kw)] {
                start(&mut w, "%r11", at, len, k, full);
                w(&format!("sub.s32 %r11, %r11, {base};\nmov.u32 %r12, {};\nshl.b32 {bits}, %r12, %r11;", (1u64 << k) as u32 - 1));
                w(&format!(
                    "neg.s32 %r11, {base};\nmax.s32 %r11, %r11, 0;\nmov.u32 %r12, -1;\nshl.b32 %r12, %r12, %r11;\nand.b32 {bits}, {bits}, %r12;"
                ));
                w(&format!(
                    "sub.s32 %r11, {len}, {base};\nmin.s32 %r11, %r11, 31;\nmov.u32 %r12, 1;\nshl.b32 %r12, %r12, %r11;\nsub.u32 %r12, %r12, 1;\nand.b32 {bits}, {bits}, %r12;"
                ));
            }
            for i in 0..words {
                w(&format!("mov.u32 %m{}, 0;", n * words + i));
            }
            for r in 0..th {
                let (word, bit) = (r * tw / 32, r * tw % 32);
                w(&format!(
                    "bfe.s32 %r11, %r30, {r}, 1;\nand.b32 %r11, %r11, %r31;\nshl.b32 %r12, %r11, {bit};\nor.b32 %m{0}, %m{0}, %r12;",
                    n * words + word
                ));
                if bit + tw > 32 {
                    let next = n * words + word + 1;
                    w(&format!("shr.u32 %r12, %r11, {};\nor.b32 %m{next}, %m{next}, %r12;", 32 - bit));
                }
            }
            for i in 0..words {
                // (The lane's keys of each sixteen: lane % 4 twice, the one after, and those 8 further.)
                w(&format!("shr.u32 %m{0}, %m{0}, %r23;", n * words + i));
            }
            // The two queries' numbers, their results' places, their shifts.
            for half in 0..2 {
                let ok = 2 * n + half;
                w(&format!(
                    "add.u32 %r11, %r20, {};\nmul.wide.u32 %rd6, %r11, 4;\nadd.u64 %rd6, %rd6, %rd2;\nld.global.u32 %r12, [%rd6];\nld.global.u32 %r13, [%rd6+{}];",
                    2 * half,
                    QT * 4
                ));
                w(&format!(
                    "setp.ne.u32 %p2, %r12, {NONE};\nand.pred %ok{ok}, %p1, %p2;\nselp.b32 %r12, %r12, 0, %p2;\nselp.b32 %r13, %r13, 0, %p2;"
                ));
                w(&format!(
                    "mad.lo.u32 %r14, %r28, {}, %r29;\nmad.lo.u32 %r12, %r12, {}, %r14;\nmad.lo.u32 %r13, %r13, {}, %r14;",
                    p.cols,
                    p.rows * p.cols,
                    p.rows * p.cols
                ));
                w(&format!("mul.wide.u32 %rd7, %r12, {};\nadd.u64 %rd7, %rd7, %rd0;", p.q_stride * 2));
                w(&format!(
                    "mad.lo.u32 %r15, %r4, {DIM}, %r23;\nadd.u32 %r15, %r15, {};\nmul.wide.u32 %rd8, %r15, 2;\nadd.u64 %rd7, %rd7, %rd8;",
                    p.q_at
                ));
                for kk in 0..4 {
                    for eight in 0..2 {
                        w(&format!("ld.global.b32 %fq{}, [%rd7+{}];", n * 16 + kk * 4 + eight * 2 + half, (kk * 16 + eight * 8) * 2));
                    }
                }
                w(&format!("mul.wide.u32 %rd7, %r13, {};\nadd.u64 %rd7, %rd7, %rd3;", p.out_stride * 2));
                w(&format!(
                    "mad.lo.u32 %r15, %r4, {DIM}, %r23;\nadd.u32 %r15, %r15, {};\nmul.wide.u32 %rd8, %r15, 2;\nadd.u64 %oa{ok}, %rd7, %rd8;",
                    p.out_at
                ));
                if p.shifts {
                    w(&format!(
                        "mul.wide.u32 %rd7, %r12, {};\nadd.u64 %rd7, %rd7, %rd4;\nmul.wide.u32 %rd8, %r4, 4;\nadd.u64 %rd7, %rd7, %rd8;\nld.global.f32 %lo{ok}, [%rd7];",
                        p.heads * 4
                    ));
                }
                w(&format!("mov.f32 %sum{ok}, 0f00000000;"));
            }
            for i in 0..32 {
                w(&format!("mov.f32 %o{}, 0f00000000;", n * 32 + i));
            }
        }
        // A key frame's copies: that of the table's entry %r40 into the stage at %r41, when there is one.
        let frame_bytes = p.rows as u64 * p.cols as u64 * p.kv_stride as u64 * 2;
        let copies = |w: &mut dyn FnMut(&str)| {
            w(&format!(
                "setp.lt.u32 %p3, %r40, %r42;\nmul.wide.u32 %rd9, %r40, 8;\nadd.u64 %rd9, %rd9, %rd2;\nmov.u32 %r43, 0;\n@%p3 ld.global.u32 %r43, [%rd9+{}];",
                HEAD * 4
            ));
            w(&format!("cvt.u64.u32 %rd10, %r43;\nmul.lo.u64 %rd10, %rd10, {frame_bytes};\nadd.u64 %rd10, %rd10, %rd1;"));
            for i in 0..pieces {
                w(&format!(
                    "cvt.u64.u32 %rd11, %go{i};\nadd.u64 %rd11, %rd11, %rd10;\nadd.u32 %r44, %r41, %so{i};\n@%p3 cp.async.cg.shared.global [%r44], [%rd11], 16;"
                ));
            }
            w("cp.async.commit_group;");
        };
        // %r42 the group's key frames, %r45 the one multiplied, %r46 its stage's offset.
        w(&format!("ld.global.u32 %r42, [%rd2+{}];\nmov.u32 %r45, 0;\nmov.u32 %r46, 0;", 2 * QT * 4));
        let stage = p.stage();
        if p.stages == 2 {
            w("mov.u32 %r40, 0;\nmov.u32 %r41, %r7;");
            copies(&mut w);
        }
        w("FRAME:");
        if p.stages == 2 {
            w(&format!("add.u32 %r40, %r45, 1;\nxor.b32 %r41, %r46, {stage};\nadd.u32 %r41, %r41, %r7;"));
            copies(&mut w);
            w("cp.async.wait_group 1;\nbar.sync 0;");
        } else {
            w("mov.u32 %r40, %r45;\nmov.u32 %r41, %r7;");
            copies(&mut w);
            w("cp.async.wait_group 0;\nbar.sync 0;");
        }
        // The two queries' frames' bits: all ones where they see this key frame (%r47 and %r48).
        w(&format!("mul.wide.u32 %rd9, %r45, 8;\nadd.u64 %rd9, %rd9, %rd2;\nld.global.u32 %r43, [%rd9+{}];", HEAD * 4 + 4));
        w("bfe.s32 %r47, %r43, %r20, 1;\nadd.u32 %r44, %r20, 2;\nbfe.s32 %r48, %r43, %r44, 1;");
        let mma = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
        for n in 0..per_warp {
            w(&format!("add.u32 %r49, %tb{n}, %r46;"));
            for g in 0..sets {
                for i in 0..8 {
                    w(&format!("mov.f32 %s{i}, 0f00000000;"));
                }
                w(&format!("add.u32 %r50, %r49, %kr{g};"));
                for kk in 0..4 {
                    w(&format!(
                        "add.u32 %r51, %r50, %xk{};\nldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%fk0, %fk1, %fk2, %fk3}}, [%r51];",
                        n * 4 + kk
                    ));
                    let a = n * 16 + kk * 4;
                    for j in 0..2 {
                        let c = [j * 4, j * 4 + 1, j * 4 + 2, j * 4 + 3].map(|i| format!("%s{i}")).join(", ");
                        w(&format!(
                            "{mma} {{{c}}}, {{%fq{a}, %fq{}, %fq{}, %fq{}}}, {{%fk{}, %fk{}}}, {{{c}}};",
                            a + 1,
                            a + 2,
                            a + 3,
                            2 * j,
                            2 * j + 1
                        ));
                    }
                }
                // The weights: `2^score`, no bits where the query does not see the key.
                let (word, first) = (n * words + g / 2, (g % 2) * 16);
                for (i, at) in [0, 1, 8, 9].into_iter().enumerate() {
                    w(&format!("bfe.s32 %mk{i}, %m{word}, {}, 1;", first + at));
                }
                for i in 0..8 {
                    // (Score `i`: of its eight keys the first two are the first query's, the next the second's.)
                    let (half, key) = ((i / 2) % 2, (i / 4) * 2 + i % 2);
                    if p.shifts {
                        w(&format!("sub.f32 %s{i}, %s{i}, %lo{};", 2 * n + half));
                    }
                    w(&format!(
                        "ex2.approx.ftz.f32 %s{i}, %s{i};\nmov.b32 %b{i}, %s{i};\nlop3.b32 %b{i}, %b{i}, %mk{key}, %r{}, 0x80;\nmov.b32 %s{i}, %b{i};",
                        47 + half
                    ));
                    w(&format!("add.f32 %sum{0}, %sum{0}, %s{i};", 2 * n + half));
                }
                for i in 0..4 {
                    w(&format!("cvt.rn.bf16x2.f32 %fp{i}, %s{}, %s{};", 2 * i + 1, 2 * i));
                }
                w(&format!("add.u32 %r50, %r49, %vr{g};"));
                for kk in 0..4 {
                    w(&format!(
                        "add.u32 %r51, %r50, %xv{};\nldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%fv0, %fv1, %fv2, %fv3}}, [%r51];",
                        n * 4 + kk
                    ));
                    for j in 0..2 {
                        let at = n * 32 + (kk * 2 + j) * 4;
                        let c = [at, at + 1, at + 2, at + 3].map(|i| format!("%o{i}")).join(", ");
                        w(&format!("{mma} {{{c}}}, {{%fp0, %fp1, %fp2, %fp3}}, {{%fv{}, %fv{}}}, {{{c}}};", 2 * j, 2 * j + 1));
                    }
                }
            }
        }
        // (The stage is copied over next: every warp must be done with it.)
        w("bar.sync 0;\nadd.u32 %r45, %r45, 1;");
        if p.stages == 2 {
            w(&format!("xor.b32 %r46, %r46, {stage};"));
        }
        w("setp.lt.u32 %p4, %r45, %r42;\n@%p4 bra FRAME;");
        // The results: the sums over the weights' own, a query's four lanes adding theirs up.
        for n in 0..per_warp {
            for half in 0..2 {
                let ok = 2 * n + half;
                for d in [1, 2] {
                    w(&format!(
                        "mov.b32 %b0, %sum{ok};\nshfl.sync.bfly.b32 %b1, %b0, {d}, 31, 0xffffffff;\nmov.b32 %t0, %b1;\nadd.f32 %sum{ok}, %sum{ok}, %t0;"
                    ));
                }
                // (No weight at all, every score too low for a float, gives zeros, not 0 / 0.)
                w(&format!("max.f32 %t1, %sum{ok}, 0f00800000;\ndiv.full.f32 %t1, 0f3F800000, %t1;"));
                for d in 0..8 {
                    let at = n * 32 + d * 4 + 2 * half;
                    w(&format!("mul.f32 %t2, %o{at}, %t1;\nmul.f32 %t3, %o{}, %t1;\ncvt.rn.bf16x2.f32 %b2, %t3, %t2;", at + 1));
                    w(&format!("@%ok{ok} st.global.b32 [%oa{ok}+{}], %b2;", d * 8 * 2));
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

    const DECODER: Window = Window {
        groups: 2,
        entries: 14,
        rows: 136,
        cols: 240,
        heads: 4,
        kh: 11,
        kw: 11,
        shifted: true,
        q_stride: 256,
        q_at: 0,
        kv_stride: 512,
        k_at: 0,
        v_at: 256,
        out_stride: 256,
        out_at: 0,
        shifts: false,
        warps: 16,
        stages: 1,
    };

    #[test]
    fn a_block_is_a_brick_of_a_head_and_its_slab_a_frame() {
        let p = DECODER;
        assert_eq!((p.grid(), p.threads()), ([2 * 30, 17, 4], 512));
        // 18 x 18 keys and values of 64 bf16.
        assert_eq!((p.shared(), Window { stages: 2, ..p }.shared()), (18 * 18 * 256, 2 * 18 * 18 * 256));
        // 9 sixteens of keys a tile: 8 products for their scores, 8 for their values.
        assert_eq!(p.ptx().matches("mma.sync").count(), 9 * 16);
        assert_eq!(Window { warps: 8, ..p }.ptx().matches("mma.sync").count(), 2 * 9 * 16);
    }

    #[test]
    fn a_smaller_window_ends_in_keys_without_weight() {
        // 6 x 6 keys a tile: 3 sixteens.
        let text = Window { kh: 5, kw: 5, ..DECODER }.ptx();
        assert_eq!(text.matches("ldmatrix").count(), 3 * 8);
        assert!(!text.contains("{0}"));
    }
}
