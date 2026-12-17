//! What the GPU of this machine offers the engine: `cargo run --release -p diffuse-vk --example probe`.
//! Opens the device and lists; computes nothing.

fn main() -> anyhow::Result<()> {
    let gpu = diffuse_vk::Gpu::open()?;
    let c = &gpu.caps;
    println!(
        "{} (driver {}), {:.1} GB of its own, {}",
        c.name,
        c.driver,
        c.vram as f64 / (1u64 << 30) as f64,
        if c.discrete { "discrete" } else { "not discrete" }
    );
    println!("subgroup {} threads; halves {}; 16-bit buffers {}; 8-bit buffers {}", c.subgroup, c.f16, c.storage16, c.storage8);
    println!("one binding covers up to {:.2} GB", c.max_binding as f64 / (1u64 << 30) as f64);
    println!("work goes to queue {}", c.queue);
    match gpu.on_card() {
        Some(bytes) => println!("this process holds {} MB of the card's memory with the device open and nothing loaded", bytes >> 20),
        None => println!("the driver does not say what a process holds of the card's memory"),
    }
    println!("matrix units: {}; bf16 {}; 8-bit floats {}", c.coop, c.coop_bf16, c.coop_f8);
    if c.coop_bf16 {
        let how = if c.bf16_nearest { "gives the nearest" } else { "does not give the nearest (the kernels round before it)" };
        println!("a float to bf16: the driver's conversion {how}");
    }
    for k in &c.coop_kinds {
        println!(
            "  {:>2} x {:>2} x {:>2}  {:?} * {:?} + {:?} -> {:?}{}",
            k.m,
            k.n,
            k.k,
            k.a,
            k.b,
            k.c,
            k.result,
            if k.subgroup { "" } else { "  (not by subgroup)" }
        );
    }
    println!("second extension: {:?}", c.coop2);
    println!(
        "  sides up to {}, workgroups up to {} threads, {} bytes of shared memory kept by the driver",
        c.coop_max_side, c.coop_max_threads, c.coop_reserved_shared
    );
    for k in &c.flex_kinds {
        println!(
            "  steps {:>2} x {:>2} x {:>2}  {:?} * {:?} + {:?} -> {:?}  {}",
            k.m_step,
            k.n_step,
            k.k_step,
            k.a,
            k.b,
            k.c,
            k.result,
            if k.subgroup { "by subgroup".to_string() } else { format!("by workgroup of {}", k.threads) }
        );
    }
    Ok(())
}
