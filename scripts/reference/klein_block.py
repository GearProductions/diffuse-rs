# A reference for one real block: single-stream block N of FLUX.2 Klein 4B from its weight file, on a seeded
# input, computed with PyTorch in bf16 as the published model does. Writes the input, the modulation, the angles
# and the result to a safetensors file for the klein_block example to compare with. Not part of the engine: it
# needs PyTorch and safetensors, and runs on the machine that holds the weights.
#   python klein_block.py <weights.safetensors> <out.safetensors> [block] [tokens]
import sys, torch, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
path, out_path = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
T = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
W, H, D, dt, dev = 3072, 24, 128, torch.bfloat16, "cuda"
with safe_open(path, framework="pt", device=dev) as f:
    w1 = f.get_tensor(f"single_blocks.{n}.linear1.weight")
    w2 = f.get_tensor(f"single_blocks.{n}.linear2.weight")
    qs = f.get_tensor(f"single_blocks.{n}.norm.query_norm.scale")
    ks = f.get_tensor(f"single_blocks.{n}.norm.key_norm.scale")
assert w1.dtype == dt and w1.shape == (9 * W, W) and w2.shape == (W, 4 * W)
gen = torch.Generator(device="cpu").manual_seed(1234 + n)
rnd = lambda *s: torch.rand(*s, generator=gen) * 2 - 1
x = rnd(1, T, W).mul(2.0).to(dt).to(dev)
shift, scale = rnd(1, 1, W).mul(0.3).to(dt).to(dev), rnd(1, 1, W).mul(0.3).to(dt).to(dev)
gate = rnd(1, 1, W).mul(0.5).to(dt).to(dev)
ang = rnd(1, 1, T, D // 2).mul(3.0).to(dev)
pe = torch.stack([ang.cos(), -ang.sin(), ang.sin(), ang.cos()], dim=-1).reshape(1, 1, T, D // 2, 2, 2)

def rms(v, s):
    r = torch.rsqrt(torch.mean(v.float() ** 2, dim=-1, keepdim=True) + 1e-6)
    return (v.float() * r).to(dt) * s

def rope(q, k):
    a, b = q.float().reshape(*q.shape[:-1], -1, 1, 2), k.float().reshape(*k.shape[:-1], -1, 1, 2)
    a = pe[..., 0] * a[..., 0] + pe[..., 1] * a[..., 1]
    b = pe[..., 0] * b[..., 0] + pe[..., 1] * b[..., 1]
    return a.reshape(*q.shape).type_as(q), b.reshape(*k.shape).type_as(k)

with torch.no_grad():
    xm = (1 + scale) * F.layer_norm(x, (W,), eps=1e-6) + shift
    y1 = F.linear(xm, w1)
    qkv, mlp = torch.split(y1, [3 * W, 6 * W], dim=-1)
    q, k, v = qkv.view(1, T, 3, H, D).permute(2, 0, 3, 1, 4)
    q, k = rope(rms(q, qs), rms(k, ks))
    a = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(1, T, W)
    m1, m2 = mlp.chunk(2, dim=-1)
    out = x + gate * F.linear(torch.cat((a, F.silu(m1) * m2), 2), w2)
    # The same block in doubles from the same bf16 inputs, rounded nowhere: what both engines approximate.
    d = torch.float64
    xm = (1 + scale.to(d)) * F.layer_norm(x.to(d), (W,), eps=1e-6) + shift.to(d)
    y1 = F.linear(xm, w1.to(d))
    qkv, mlp = torch.split(y1, [3 * W, 6 * W], dim=-1)
    q, k, v = qkv.view(1, T, 3, H, D).permute(2, 0, 3, 1, 4)
    nrm = lambda v, s: v * torch.rsqrt(torch.mean(v ** 2, dim=-1, keepdim=True) + 1e-6) * s.to(d)
    def turn(v):
        p = v.reshape(*v.shape[:-1], -1, 1, 2)
        return (pe.to(d)[..., 0] * p[..., 0] + pe.to(d)[..., 1] * p[..., 1]).reshape(*v.shape)
    q, k = turn(nrm(q, qs)), turn(nrm(k, ks))
    a = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(1, T, W)
    m1, m2 = mlp.chunk(2, dim=-1)
    exact = x.to(d) + gate.to(d) * F.linear(torch.cat((a, F.silu(m1) * m2), 2), w2.to(d))
err = (out.double() - exact).pow(2).mean().sqrt().item()
print(f"block {n}, {T} tokens: result rms {exact.pow(2).mean().sqrt().item():.4f}; PyTorch in bf16 against doubles: error {err:.5f}")
print(f"largest scales: queries {qs.abs().max().item():.3f}, keys {ks.abs().max().item():.3f}")
save_file({"x": x[0].cpu(), "shift": shift.reshape(W).cpu(), "scale": scale.reshape(W).cpu(), "gate": gate.reshape(W).cpu(), "angles": ang.reshape(T, D // 2).float().cpu(),
           "out": out[0].cpu(), "exact": exact[0].float().cpu()}, out_path)
