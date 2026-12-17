# A reference for one pass of FLUX 3 Image Klein's transformer: the published model's code
# (black-forest-labs/flux-3-image-klein, src/flux3/dit.py) on seeded inputs, in bf16 as the pipeline runs it, then
# the same pass in f32. Writes the inputs and both results to a safetensors file for the klein3_pass example to
# compare with, and times the bf16 pass. Not part of the engine: it needs PyTorch and safetensors.
#   python klein3_pass.py make <dit.py> <weights.safetensors> <base|flow>
#   python klein3_pass.py pass <dit.py> <weights.safetensors> <out.safetensors> [text tokens] [image side in tokens]
#   python klein3_pass.py sample <dit.py> <weights.safetensors> <out.safetensors> <sampling.py> [text tokens] [side] [steps]
# `sample` runs the published sampling loop (src/flux3/sampling.py: guided steps of two passes for a base model,
# jumps of one pass for a distilled one) from seeded noise, in bf16 as published and in f32, and times a second one.
# `make` writes a model of random weights in the published file's layout (bf16, the same tensors): the published
# weights sit behind a licence to accept, and the engine's layout can be checked without them. Its queries' and
# keys' scales and its modulations are made large enough for the attention and the gates to matter.
# `pass` runs two passes together where the weights are a base model's (a guided step's: two prompts' states, the
# same latents) and one where they are a model distilled to jump (it has `ref_time_in`).
# KLEIN3_PASS_TYPE=float16 times the pass in halves instead and writes nothing: on a card without bf16 matrix
# units PyTorch's bf16 is several times slower than its halves, and the halves are the fair time to beat.
import contextlib, importlib.util, os, sys, time, types, torch
from safetensors.torch import load_file, save_file

mode, dit_path, weights_path = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("flux3_dit", dit_path)
dit = importlib.util.module_from_spec(spec)
sys.modules["flux3_dit"] = dit
spec.loader.exec_module(dit)
bf16 = torch.bfloat16
kind = getattr(torch, os.environ.get("KLEIN3_PASS_TYPE", "bfloat16"))

if mode == "make":
    torch.manual_seed(3)
    model = dit.DiT(flow_map=sys.argv[4] == "flow")
    state = {}
    for name, p in model.state_dict().items():
        if name.endswith("_norm.scale"):
            p = 2.0 + 1.5 * torch.rand_like(p)
        elif "_modulations." in name or "adaLN_modulation" in name:
            p = 4.0 * p
        state[name] = p.to(bf16)
    save_file(state, weights_path)
    print(f"{len(state)} tensors, {sum(v.numel() for v in state.values())} numbers written to {weights_path}")
    sys.exit(0)

out_path, rest = sys.argv[4], sys.argv[5:]
sampling_path = rest.pop(0) if mode == "sample" else None
txt = int(rest[0]) if len(rest) > 0 else 240
side = int(rest[1]) if len(rest) > 1 else 64
steps = int(rest[2]) if len(rest) > 2 else 4
img, dev = side * side, "cuda"
state = load_file(weights_path)
flow = "ref_time_in.in_layer.weight" in state
with torch.device("meta"):
    model = dit.DiT(flow_map=flow)
model.load_state_dict(state, strict=True, assign=True)
model = model.to(dev, kind).eval()
passes = 1 if flow else 2
# Times a bf16 holds, and whose thousandfold a bf16 holds too (500 and 250): the pass in f32 then starts from the
# same sines and cosines as the pass in bf16, which rounds both.
timestep, lands = 0.5, 0.25

gen = torch.Generator().manual_seed(2026)
x = torch.randn(img, 128, generator=gen).to(bf16)
ctx = (4.0 * torch.randn(passes * txt, dit.IN_CHANNELS["text"], generator=gen)).to(bf16)
rows = torch.arange(side).repeat_interleave(side).float()
cols = torch.arange(side).repeat(side).float()
zeros = torch.zeros(img)
image_ids = torch.stack([zeros, 0.5 * rows, 0.5 * cols, zeros], dim=-1)
text_ids = torch.stack([torch.zeros(txt)] * 3 + [torch.arange(txt).float()], dim=-1)

def packed(device, kind):
    data = {"image": torch.cat([x.float()] * passes).to(device), "image_cond": torch.zeros((0, 128), dtype=kind, device=device),
            "text": ctx.to(device, kind)}
    ids = {"image": torch.cat([image_ids] * passes).to(device), "image_cond": torch.zeros((0, 4), device=device),
           "text": torch.cat([text_ids] * passes).to(device)}
    times = {m: torch.zeros(data[m].shape[0], device=device, dtype=kind) for m in dit.MODES}
    times["image"].fill_(timestep)
    indices = {"image": [(s * img, (s + 1) * img) for s in range(passes)], "image_cond": [(0, 0)] * passes,
               "text": [(s * txt, (s + 1) * txt) for s in range(passes)]}
    return dit.Packed(data=data, ids=ids, timesteps=times, mode_indices=indices)

def run(device, kind):
    ref = torch.full((passes,), lands, device=device) if flow else None
    return model(packed(device, kind), timesteps_ref=ref)

def exact_device():
    # The same in f32: on the card where it has the memory for the weights twice over, else on the CPU.
    return dev if torch.cuda.get_device_properties(0).total_memory > 40 << 30 else "cpu"

if mode == "sample":
    assert kind == bf16, "the published loop samples in bf16"
    # The published loop imports the model's file as flux3.dit: it is given the one already loaded.
    package = types.ModuleType("flux3"); package.__path__ = []
    sys.modules["flux3"], sys.modules["flux3.dit"] = package, dit
    spec = importlib.util.spec_from_file_location("flux3.sampling", sampling_path)
    sampling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampling)
    alpha, guidance = 16.0, 4.0
    schedule = sampling.timesteps(steps, alpha)
    def sample(device, kind):
        if flow:
            return sampling.denoise_flow_map(model, packed(device, kind), schedule)
        return sampling.denoise(model, packed(device, kind), schedule, guidance)
    try:
        out = sample(dev, bf16)
    except RuntimeError as refusal:
        if "No available kernel" not in str(refusal):
            raise
        print("cuDNN's attention is not available here: PyTorch's own choice of kernel is used")
        dit.sdpa_kernel = lambda backend: contextlib.nullcontext()
        out = sample(dev, bf16)
    torch.cuda.synchronize(); start = time.perf_counter()
    sample(dev, bf16)
    torch.cuda.synchronize(); took = time.perf_counter() - start
    print(f"a second sampling in bf16: {took:.2f} s, {took / steps * 1e3:.0f} ms a step ({steps} steps of {passes} passes, {txt} text + {img} "
          f"image tokens, torch {torch.__version__}); {torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
    exact_on = exact_device()
    if exact_on == "cpu":
        dit.sdpa_kernel = lambda backend: contextlib.nullcontext()
    model = model.to(exact_on).float()
    exact = sample(exact_on, torch.float32)
    size = exact.float().pow(2).mean().sqrt().item()
    print(f"the final latents, of rms {size:.4f}: bf16 against f32 {(out.float().cpu() - exact.float().cpu()).pow(2).mean().sqrt().item():.5f} (f32 on {exact_on})")
    save_file({"x": x.float(), "ctx": ctx, "out": out.float().cpu(), "exact": exact.float().cpu(), "schedule": schedule.double()},
              out_path, metadata={"side": str(side), "txt": str(txt), "passes": str(passes), "flow": str(int(flow)),
                                  "steps": str(steps), "guidance": str(guidance), "alpha": str(alpha)})
    print(f"written: {out_path}")
    sys.exit(0)

with torch.inference_mode():
    with torch.autocast("cuda", dtype=kind):
        try:
            out = run(dev, kind)
        except RuntimeError as refusal:
            # The published code asks for cuDNN's attention by name; where this PyTorch has none for the card, the
            # same attention runs through whichever kernel PyTorch picks.
            if "No available kernel" not in str(refusal):
                raise
            print("cuDNN's attention is not available here: PyTorch's own choice of kernel is used")
            dit.sdpa_kernel = lambda backend: contextlib.nullcontext()
            out = run(dev, kind)
        torch.cuda.synchronize(); start = time.perf_counter()
        for _ in range(3):
            run(dev, kind)
        torch.cuda.synchronize(); took = (time.perf_counter() - start) / 3
    print(f"a pass in {str(kind).split('.')[-1]}: {took * 1e3:.1f} ms ({passes} passes of {txt} text + {img} image tokens, torch {torch.__version__}); "
          f"{torch.cuda.max_memory_allocated() >> 20} MB at most in tensors")
    if kind != bf16:
        sys.exit(0)
    exact_on = exact_device()
    model = model.to(exact_on).float()
    exact = run(exact_on, torch.float32)
size = exact.float().pow(2).mean().sqrt().item()
print(f"the prediction, of rms {size:.4f}: bf16 against f32 {(out.float().cpu() - exact.float().cpu()).pow(2).mean().sqrt().item():.5f} (f32 on {exact_on})")
save_file({"x": x, "ctx": ctx, "out": out.to(bf16).cpu(), "exact": exact.float().cpu(),
           "timestep": torch.tensor([timestep]), "lands": torch.tensor([lands])},
          out_path, metadata={"side": str(side), "txt": str(txt), "passes": str(passes), "flow": str(int(flow))})
print(f"written: {out_path}")
