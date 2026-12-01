"""P2 check: AQEngine._compute_mse objective (delta @ XTX . delta / out) and its gradient in fp32 vs the
upstream fp64, on a real Llama-2-7B layer-0 Hessian (relaxml, = E[xx^T]) and real W (q/up_proj) with a
2-bit-level perturbation. Reports relative error of loss and gradient."""
import sys, torch
from safetensors import safe_open
import glob
H = "/path/to/scratch/cache/downloads/models--relaxml--Hessians-Llama-2-7b-6144/snapshots/cafc59c036c6416ec2a9d5790752bec51297c197"
sys.path.insert(0, "/path/to/scratch/baselines2/temp/quip-sharp")
def sym(flat, n):
    M = torch.zeros(n, n, dtype=flat.dtype); idx = torch.tril_indices(n, n); M[idx[0], idx[1]] = flat; M = M + M.T - torch.diag(M.diag()); return M
st = glob.glob("/path/to/scratch/cache/hub/models--NousResearch--Llama-2-7b-hf/snapshots/*/*.safetensors") + \
     glob.glob("/path/to/scratch/cache/downloads/models--NousResearch--Llama-2-7b-hf/snapshots/*/*.safetensors")
W = {}
for f in st:
    with safe_open(f, "pt") as g:
        for k in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.5.mlp.down_proj.weight"):
            if k in g.keys(): W[k] = g.get_tensor(k)
dev = "cuda"
torch.manual_seed(0)
for k, hk in (("model.layers.0.self_attn.q_proj.weight", "0_qkv"), ("model.layers.0.mlp.up_proj.weight", "0_up"), ("model.layers.5.mlp.down_proj.weight", "5_down")):
    d = torch.load(f"{H}/{hk}.pt"); n = d["n"]
    XTX = (sym(d["flatH"], n) + d["mu"][:, None] * d["mu"][None, :]).double().to(dev)
    w = W[k].double().to(dev)
    for rel in (0.4, 0.05):
        q = (w + rel * w.std() * torch.randn_like(w)).float().requires_grad_(True)
        out = {}
        for dt in (torch.float64, torch.float32):
            q.grad = None
            delta = (q - w.to(q.dtype)).to(dt)
            X = XTX.to(dt)
            loss = (delta @ X).flatten() @ delta.flatten() / w.shape[0]
            loss.backward()
            out[dt] = (loss.item(), q.grad.double().clone())
        l64, g64 = out[torch.float64]; l32, g32 = out[torch.float32]
        print(f"{k} rel_pert={rel}: loss64={l64:.6e} rel_err_loss={abs(l32-l64)/l64:.2e} "
              f"rel_err_grad={((g32-g64).norm()/g64.norm()).item():.2e}", flush=True)
