# The reference block_bench is compared with. Not part of the engine: it needs PyTorch.
# PyTorch on the block of block_bench: FLUX.2 Klein's single-stream block with random weights, 4608 tokens, bf16.
# Written from the published model: norm, shift and scale, linear, QK norm, RoPE, attention, gated MLP, linear, sum.
import time, torch, torch.nn.functional as F
print(torch.__version__, torch.cuda.get_device_name(0))
T, W, H, D, reps = 4608, 3072, 24, 128, 20
dt, dev = torch.bfloat16, "cuda"
g = lambda *s, size=1.0: (torch.rand(*s, device=dev) * 2 - 1).mul_(size).to(dt)
x, shift, scale, gate = g(1, T, W, size=3.0), g(1, 1, W, size=0.5), g(1, 1, W, size=0.5), g(1, 1, W, size=0.5)
w1, w2 = g(9 * W, W, size=0.03), g(W, 4 * W, size=0.02)
qs, ks = g(D, size=1.5), g(D, size=1.5)
ang = (torch.rand(1, 1, T, D // 2, device=dev) * 2 - 1) * 3
pe = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], dim=-1).reshape(1, 1, T, D // 2, 2, 2)

def rms(v, s):
    r = torch.rsqrt(torch.mean(v.float() ** 2, dim=-1, keepdim=True) + 1e-6)
    return (v.float() * r).to(dt) * s

def rope(q, k):
    a, b = q.float().reshape(*q.shape[:-1], -1, 1, 2), k.float().reshape(*k.shape[:-1], -1, 1, 2)
    a = pe[..., 0] * a[..., 0] + pe[..., 1] * a[..., 1]
    b = pe[..., 0] * b[..., 0] + pe[..., 1] * b[..., 1]
    return a.reshape(*q.shape).type_as(q), b.reshape(*k.shape).type_as(k)

def block(x, times=None):
    def mark(i):
        if times is not None:
            torch.cuda.synchronize(); now = time.perf_counter(); times[i] += now - mark.t; mark.t = now
    mark.t = time.perf_counter()
    xm = (1 + scale) * F.layer_norm(x, (W,), eps=1e-6) + shift; mark(0)
    y1 = F.linear(xm, w1); mark(1)
    qkv, mlp = torch.split(y1, [3 * W, 6 * W], dim=-1)
    q, k, v = qkv.view(1, T, 3, H, D).permute(2, 0, 3, 1, 4)
    q, k = rope(rms(q, qs), rms(k, ks)); mark(2)
    a = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(1, T, W); mark(3)
    m1, m2 = mlp.chunk(2, dim=-1)
    j = torch.cat((a, F.silu(m1) * m2), 2); mark(4)
    y2 = F.linear(j, w2); mark(5)
    out = x + gate * y2; mark(6)
    return out

def run(n=reps, times=None):
    t = time.perf_counter()
    for _ in range(n): block(x, times)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3

with torch.no_grad():
    block(x); torch.cuda.synchronize()
    # Memory: what is held before a block (weights and input), and the most a block adds while it runs.
    held = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    block(x); torch.cuda.synchronize()
    print(f"memory: {held / 2**20:.0f} MB of weights and input, {(torch.cuda.max_memory_allocated() - held) / 2**20:.0f} MB more at the block's peak, {torch.cuda.memory_reserved() / 2**20:.0f} MB reserved from the card")
    fresh = run()
    start = time.perf_counter()
    while time.perf_counter() - start < 1.5: run()
    settled = sorted(run() for _ in range(5))[2]
    print(f"the block                          {settled:8.3f} ms settled, {fresh:.3f} ms fresh")
    times = [0.0] * 7
    start = time.perf_counter()
    while time.perf_counter() - start < 1.5: run()
    n = 100
    whole = run(n, times)
    names = ["norm, shift and scale", "first layer, 3072 to 27648", "queries and keys, norm and RoPE", "attention", "gated activation (and joining)", "second layer, 12288 to 3072", "gate and sum with the input"]
    for name, t in zip(names, times): print(f"  {name:32} {t / n * 1e3:8.3f} ms")
    print(f"  (the block timed kernel by kernel: {whole:.3f} ms)")
