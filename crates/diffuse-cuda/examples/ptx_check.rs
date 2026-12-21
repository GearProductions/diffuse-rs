//! Compiles the engine's PTX modules on this card through CUDA and prints what the driver's compiler says of each,
//! with the registers and spills: `cargo run --release -p diffuse-cuda --example ptx_check`. Nothing runs.

use anyhow::Result;
use diffuse_cuda::Cuda;
use diffuse_cuda::gemm::Product;
use diffuse_cuda::pack::Pack;

fn main() -> Result<()> {
    let cuda = Cuda::open()?;
    println!("{} (sm_{})", cuda.name, cuda.sm);
    let eight = |p: Product| Product { f8: true, scales: true, row_scales: true, ..p };
    let modules: Vec<(&str, String, &str, u32)> = vec![
        ("pack 3072", Pack { rows: 4608, k: 3072, target: Pack::FULL, int8: false }.ptx(), "pack", 0),
        ("pack 12288", Pack { rows: 4608, k: 12288, target: 8.0, int8: false }.ptx(), "pack", 0),
        ("pack i8", Pack { rows: 4608, k: 3072, target: Pack::INT, int8: true }.ptx(), "pack", 0),
        ("f8 plain", eight(Product::new(4608, 9216, 3072)).ptx(), "product", 0),
        ("f8 pair", eight(Product { pair: 9216, w_at: 9216, out_stride: 12288, out_at: 3072, ..Product::new(4608, 9216, 3072) }).ptx(), "product", 0),
        ("f8 gated", eight(Product { gated: Some(6144), bn: 128, warps_n: 2, ..Product::new(4608, 3072, 12288) }).ptx(), "product", 0),
        (
            "f8 gated by level",
            eight(Product { gated: Some(0), levels: Some(1 << 20), bn: 128, warps_n: 2, ..Product::new(4608, 3072, 12288) }).ptx(),
            "product",
            0,
        ),
        ("i8 plain", Product { int8: true, ..eight(Product::new(4608, 9216, 3072)) }.ptx(), "product", 0),
        (
            "i8 gated",
            Product { int8: true, ..eight(Product { gated: Some(6144), bn: 128, warps_n: 2, ..Product::new(4608, 3072, 12288) }) }.ptx(),
            "product",
            0,
        ),
    ];
    for (name, ptx, entry, _) in modules {
        let shared = if entry == "pack" { 0 } else { Product::new(4608, 9216, 3072).shared() };
        match cuda.kernel(&ptx, entry, shared) {
            Ok(k) => {
                println!("{name}: {} registers, {} bytes spilled", k.registers, k.spilled);
                cuda.free_kernel(k);
            }
            Err(e) => println!("{name}: {e:#}"),
        }
    }
    Ok(())
}
