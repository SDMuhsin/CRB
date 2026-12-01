"""Per-linear Hessian proxy error (upstream VPTQ.get_error metric: mean(dW^T dW * H)/mean(W^T W * H))
of (a) the authors' published checkpoint and (b) our upstream-run layers, against the same Hessian.
usage: proxy_compare.py LAYER AUTHORS_REPO HESS_DIR [OUR_WQ_DIR ...]"""
import json, os, sys, glob, torch
sys.path.insert(0, "/path/to/CRB/src")
import vptq_bridge as vb
from safetensors import safe_open
from huggingface_hub import snapshot_download
li, repo, hdir = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ours = sys.argv[4:]
up = vb.load_upstream(); VQ = up["VQuantLinear"]
from vptq.utils.hessian import load_hessian
cache = os.environ["BILLM_DOWNLOADS_DIR"]
base = snapshot_download("NousResearch/Llama-2-13b-hf", cache_dir=cache, allow_patterns=["*.json", "*.safetensors"])
idx = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
d = snapshot_download(repo, cache_dir=cache)
cfg = json.load(open(os.path.join(d, "config.json")))["quantization_config"]["config_for_layers"]
h = safe_open(glob.glob(os.path.join(d, "*.safetensors"))[0], "pt", device="cpu")
n2h = vb.NAME2HESSIAN["llama"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
def err(W, Q, H):
    W, Q, H = W.double().to(dev), Q.double().to(dev), H.double().to(dev)
    dW = Q - W
    return (torch.mean((dW.T @ dW) * H) / torch.mean((W.T @ W) * H)).item()
print(f"{'linear':22s} {'authors':>10s} " + " ".join(f"{os.path.basename(o.rstrip('/'))[:18]:>18s}" for o in ours))
for short, hk in n2h.items():
    n = f"model.layers.{li}.{short}"
    W = safe_open(os.path.join(base, idx[n + ".weight"]), "pt", device="cpu").get_tensor(n + ".weight")
    H, _ = load_hessian(os.path.join(hdir, f"{li}_{hk}.pt"))
    c = dict(cfg[n]); c["bias"] = bool(c.get("bias"))
    m = VQ(**c, dtype=torch.float16)
    sd = {k[len(n) + 1:]: h.get_tensor(k) for k in h.keys() if k.startswith(n + ".")}
    m.res_indices = None if "res_indices" not in sd else m.res_indices
    m.load_state_dict(sd, strict=False)
    Qa = m.dequant().float()
    row = [err(W, Qa, H)]
    for o in ours:
        p = os.path.join(o, f"{n}.wq.safetensors")
        row.append(err(W, safe_open(p, "pt", device="cpu").get_tensor("wq").float(), H) if os.path.exists(p) else float("nan"))
    print(f"{short:22s} " + " ".join(f"{x:10.5f}" if i == 0 else f"{x:18.5f}" for i, x in enumerate(row)), flush=True)
