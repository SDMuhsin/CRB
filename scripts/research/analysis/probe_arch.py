"""Out-of-sample classifier probe for ONE held-out architecture (argv-driven).
Runs BOTH a-priori signals used by the paper's regime classifier:
  (1) per-group weight-tail kurtosis + max|w|/rms + frac>3sigma + clip-gain (CPU)
  (2) activation outlier ratio (max/geomean per norm group) from calib (GPU)
Usage: python probe_arch.py <HF_MODEL> <short>
Prints a compact signature line + the a-priori regime call.
"""
import sys
sys.path.insert(0, '/path/to/CRB')
import torch

HF = sys.argv[1]; SHORT = sys.argv[2]
G = 128
GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
LIN = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
DEV = 'cuda:0'


def group_view(w):
    out, inn = w.shape
    n = (inn // G) * G
    return w[:, :n].reshape(out, inn // G, G).reshape(-1, G)


def quant_mse(g, c):
    mn = g.min(dim=1, keepdim=True).values * c
    mx = g.max(dim=1, keepdim=True).values * c
    scale = (mx - mn).clamp_min(1e-12) / 3.0
    q = ((g.clamp(mn, mx) - mn) / scale).round().clamp(0, 3)
    return (q * scale + mn - g).pow(2).mean(dim=1)


from run import get_model
print(f"loading {HF} ...", flush=True)
model = get_model(HF)
layers = model.model.layers
kurts, maxrms, frac3, clipgain = [], [], [], []
for layer in layers:
    for attr in LIN:
        mod = layer.self_attn if attr in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else layer.mlp
        lin = getattr(mod, attr, None)
        if lin is None:
            continue
        g = group_view(lin.weight.data.to(torch.float32))
        mu = g.mean(dim=1, keepdim=True)
        sd = g.std(dim=1, keepdim=True).clamp_min(1e-12)
        z = (g - mu) / sd
        kurts.append(z.pow(4).mean(dim=1) - 3.0)
        rms = g.pow(2).mean(dim=1).sqrt().clamp_min(1e-12)
        maxrms.append(g.abs().max(dim=1).values / rms)
        frac3.append((z.abs() > 3).float().mean(dim=1))
        mses = torch.stack([quant_mse(g, c) for c in GRID], dim=0)
        bi = mses.argmin(dim=0)
        clipgain.append(mses.gather(0, bi.unsqueeze(0)).squeeze(0) / mses[0].clamp_min(1e-20))
kurts = torch.cat(kurts); maxrms = torch.cat(maxrms); frac3 = torch.cat(frac3); clipgain = torch.cat(clipgain)
kmed = kurts.median().item()

# --- activation outliers ---
qkv_med = mlp_med = float('nan')
try:
    from kernels.pack.awq_transform import collect_awq_scales
    from datautils import get_loaders
    model = model.to(DEV).eval()
    calib, _ = get_loaders('wikitext2', nsamples=32, seed=0, model=HF, seqlen=model.seqlen)
    with torch.no_grad():
        scales = collect_awq_scales(model, calib, alpha=1.0, device=DEV)
    qkv = torch.tensor([d['input_layernorm'].max().item() for d in scales])
    mlpr = torch.tensor([d['post_attention_layernorm'].max().item() for d in scales])
    qkv_med, mlp_med = qkv.median().item(), mlpr.median().item()
except Exception as e:
    print("ACT-PROBE-FAIL:", repr(e), flush=True)

print(f"\n==== SIGNATURE {SHORT} ({HF}) ====")
print(f"  weight kurtosis med : {kmed:.3f}   (normal band -0.11..0.00 -> qwen/llama-like; <-0.5 flat -> falcon-like)")
print(f"  max|w|/rms med      : {maxrms.median().item():.3f}")
print(f"  frac |z|>3 mean     : {frac3.mean().item():.5f}")
print(f"  clip-gain med       : {clipgain.median().item():.4f}")
print(f"  act outlier qkv med : {qkv_med:.2f}   mlp med : {mlp_med:.2f}   (qwen ~30-60x -> AWQ-monetizable; llama ~6-12x -> no)")
# a-priori regime call
if kmed < -0.5:
    call = "FALCON-like (flat weights) -> predict TQ wins; DOML NOT favorable"
elif qkv_med >= 20:
    call = "QWEN-like (normal kurtosis + strong outliers) -> predict DOML+AWQ wins (6/7 regime)"
else:
    call = "LLAMA-like (normal kurtosis, weak outliers) -> predict plain DOML competitive (wins PPL @ lower bpw)"
print(f"  >>> A-PRIORI REGIME CALL: {call}")
print("DONE", flush=True)
