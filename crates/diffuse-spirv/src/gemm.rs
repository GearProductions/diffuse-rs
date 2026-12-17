//! The product of a batch of rows by a layer's weights, on the matrix units: `C[m][n] = sum over k of A[m][k] * W[n][k]`.
//!
//! `W` is read as the weight files hold it (a row an output, as PyTorch's `Linear`), so nothing is transposed at
//! load. A group of threads holds `tm` x `tn` tiles of results and walks the inner numbers a tile's depth at a time:
//! `tm` + `tn` loads feed `tm` x `tn` products, so larger blocks read less memory per product, until the tiles no
//! longer fit the threads' registers.
//!
//! Two ways to hold the tiles:
//! - by subgroup (32 threads, tiles of 16 x 16): what every GPU with matrix units offers;
//! - by workgroup (up to 256 threads, tiles of chosen sides): NVIDIA's second extension, where the driver cuts the
//!   tile into the units' own and stages the loads through the workgroup's shared memory.

use crate::{CoopUse, Elem, Kb, Kernel, Layout, Scope};

/// How the threads hold the tiles of a product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    /// Who holds a tile.
    pub scope: Scope,
    /// Threads of a workgroup: the subgroup's size, or what the driver asks for a workgroup's matrices.
    pub threads: u32,
    /// A tile of results: rows by outputs.
    pub rows: u32,
    pub cols: u32,
    /// Inner numbers multiplied in one go.
    pub depth: u32,
    /// Tiles a group holds along the rows and along the outputs.
    pub tm: u32,
    pub tn: u32,
}

impl Tiling {
    /// `tm` x `tn` tiles of 16 x 16 held by a subgroup, `depth` deep (16 for halves, 32 for 8-bit numbers).
    pub fn subgroup(tm: u32, tn: u32, depth: u32) -> Tiling {
        Tiling { scope: Scope::Subgroup, threads: 32, rows: 16, cols: 16, depth, tm, tn }
    }
    /// One tile of chosen sides held by a workgroup of `threads`.
    pub fn workgroup(threads: u32, rows: u32, cols: u32, depth: u32) -> Tiling {
        Tiling { scope: Scope::Workgroup, threads, rows, cols, depth, tm: 1, tn: 1 }
    }
}

/// A product's sizes and number types.
#[derive(Clone, Copy, Debug)]
pub struct Gemm {
    /// Rows of `A` and of `C` (tokens).
    pub m: u32,
    /// Outputs: rows of `W`, columns of `C`.
    pub n: u32,
    /// Inner size: columns of `A` and of `W`. A multiple of the tiling's depth.
    pub k: u32,
    pub a: Elem,
    pub w: Elem,
    /// The type the sums are kept in.
    pub acc: Elem,
    /// The type `C` is written in.
    pub out: Elem,
    pub tiling: Tiling,
}

impl Gemm {
    /// The workgroups to dispatch, along x (outputs) and y (rows).
    pub fn groups(&self) -> [u32; 3] {
        let t = self.tiling;
        [self.n.div_ceil(t.cols * t.tn), self.m.div_ceil(t.rows * t.tm), 1]
    }

    /// The kernel. Buffers: `A` (m x k), `W` (n x k), `C` (m x n), each row after row.
    pub fn kernel(&self) -> Kernel {
        let (g, t) = (*self, self.tiling);
        assert!(g.k % t.depth == 0, "the inner size is walked a tile's depth at a time");
        assert!(g.m >= t.rows * t.tm && g.n >= t.cols * t.tn, "a block of tiles must fit the product");
        let mut kb = Kb::new(t.threads);
        let a = kb.storage(g.a, true);
        let w = kb.storage(g.w, true);
        let c = kb.storage(g.out, false);
        let ta = kb.coop_ty(g.a, t.rows, t.depth, CoopUse::A, t.scope);
        let tb = kb.coop_ty(g.w, t.depth, t.cols, CoopUse::B, t.scope);
        let tc = kb.coop_ty(g.acc, t.rows, t.cols, CoopUse::Acc, t.scope);
        let tout = kb.coop_ty(g.out, t.rows, t.cols, CoopUse::Acc, t.scope);

        // The block's first row and first output. The last block along each side is moved back to end where the
        // product ends: it computes again what its neighbour did, rather than past the end.
        let (wx, wy) = (kb.workgroup_id(0), kb.workgroup_id(1));
        let (bm, bn) = (kb.cu(t.rows * t.tm), kb.cu(t.cols * t.tn));
        let (m_last, n_last) = (kb.cu(g.m - t.rows * t.tm), kb.cu(g.n - t.cols * t.tn));
        let m0 = kb.mul(wy, bm);
        let m0 = kb.umin(m0, m_last);
        let n0 = kb.mul(wx, bn);
        let n0 = kb.umin(n0, n_last);
        let (ck, cn) = (kb.cu(g.k), kb.cu(g.n));
        let a_base = kb.mul(m0, ck);
        let w_base = kb.mul(n0, ck);

        let zero = kb.coop_zero(tc);
        let mut sums = Vec::new();
        for _ in 0..t.tm * t.tn {
            let v = kb.var(tc);
            kb.set(v, zero);
            sums.push(v);
        }
        let (from, step) = (kb.cu(0), kb.cu(t.depth));
        kb.for_range(from, ck, step, |kb, q| {
            let mut rows = Vec::new();
            for i in 0..t.tm {
                let off = kb.cu(t.rows * i * g.k);
                let at = kb.add(a_base, off);
                let at = kb.add(at, q);
                rows.push(kb.coop_load(ta, a, at, ck, Layout::RowMajor));
            }
            let mut cols = Vec::new();
            for j in 0..t.tn {
                // (Inner number k of output n is at `n * k_size + k`: the tile's columns are the weights' rows.)
                let off = kb.cu(t.cols * j * g.k);
                let at = kb.add(w_base, off);
                let at = kb.add(at, q);
                cols.push(kb.coop_load(tb, w, at, ck, Layout::ColumnMajor));
            }
            for i in 0..t.tm {
                for j in 0..t.tn {
                    let v = sums[(i * t.tn + j) as usize];
                    let s = kb.get(v);
                    let s = kb.coop_mul_add(tc, rows[i as usize], cols[j as usize], s);
                    kb.set(v, s);
                }
            }
        });
        let c_base = kb.mul(m0, cn);
        let c_base = kb.add(c_base, n0);
        for i in 0..t.tm {
            for j in 0..t.tn {
                let mut s = kb.get(sums[(i * t.tn + j) as usize]);
                if g.out != g.acc {
                    s = kb.coop_convert(tout, s);
                }
                let off = kb.cu(t.rows * i * g.n + t.cols * j);
                let at = kb.add(c_base, off);
                kb.coop_store(s, c, at, cn, Layout::RowMajor);
            }
        }
        kb.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_product_assembles_to_a_module_with_its_header() {
        let g = Gemm { m: 256, n: 256, k: 64, a: Elem::F16, w: Elem::F16, acc: Elem::F32, out: Elem::F16, tiling: Tiling::subgroup(2, 2, 16) };
        let k = g.kernel();
        assert_eq!(k.words[0], 0x0723_0203);
        assert_eq!(k.buffers, 3);
        assert!(k.needs.coop && !k.needs.bf16 && !k.needs.f8 && !k.needs.coop2);
        assert_eq!(g.groups(), [8, 8, 1]);
    }

    #[test]
    fn a_workgroup_s_tile_asks_for_the_second_extension() {
        let g =
            Gemm { m: 256, n: 256, k: 64, a: Elem::Bf16, w: Elem::Bf16, acc: Elem::F32, out: Elem::F32, tiling: Tiling::workgroup(256, 128, 64, 32) };
        let k = g.kernel();
        assert!(k.needs.coop && k.needs.bf16 && k.needs.coop2);
        assert_eq!(g.groups(), [4, 2, 1]);
    }
}
