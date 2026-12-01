"""Sanity-check PPL in the VPTQ-paper protocol: WikiText2 (same as CRB) + GPTQ/QuIP#-style
"old" C4 (random seqlen-long segments from C4-validation docs >= seqlen tokens, random.seed(0)),
built by the UPSTREAM loader vptq.utils.data.get_c4 (n val segments = its nsamples argument).
Model: FP base, or --vptq_ckpt DIR (our packed checkpoint), or --authors REPO.
usage: eval_ppl_c4old.py BASE --seqlen 4096 --c4_nsamples 256 128 [--vptq_ckpt DIR | --authors REPO]"""
import argparse, os, sys, json, torch
sys.path.insert(0, "/path/to/CRB"); sys.path.insert(0, "/path/to/CRB/src")
import vptq_bridge as vb
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("--seqlen", type=int, default=4096)
ap.add_argument("--c4_nsamples", type=int, nargs="+", default=[256, 128])
ap.add_argument("--vptq_ckpt"); ap.add_argument("--authors"); ap.add_argument("--out", required=True)
a = ap.parse_args()
up = vb.load_upstream()
from vptq.utils.data import get_c4
from eval_ppl_utils import llama_eval
from datautils import get_loaders
from run_tesseraq import get_model
dev = torch.device("cuda:0")
model = get_model(a.base)
if a.vptq_ckpt:
    vb.restore_packed(model, a.vptq_ckpt)
elif a.authors:
    import runpy  # reuse the authors-ckpt loader logic
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    d = snapshot_download(a.authors, cache_dir=os.environ.get("BILLM_DOWNLOADS_DIR"))
    cfg = json.load(open(os.path.join(d, "config.json")))["quantization_config"]["config_for_layers"]
    VQ = up["VQuantLinear"]; dtype = next(iter(model.parameters())).dtype
    hs = [safe_open(os.path.join(d, f), "pt", device="cpu") for f in os.listdir(d) if f.endswith(".safetensors")]
    where = {k: h for h in hs for k in h.keys()}
    for n, c in cfg.items():
        c = dict(c); c["bias"] = bool(c.get("bias")); m = VQ(**c, dtype=dtype)
        sd = {k[len(n) + 1:]: where[k].get_tensor(k) for k in where if k.startswith(n + ".")}
        if "res_indices" not in sd: m.res_indices = None
        m.load_state_dict(sd, strict=False); setattr(vb._get_module(model, n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1], m)
    msd = model.state_dict()
    for k, h in where.items():
        if k in msd and not any(k.startswith(n + ".") for n in cfg): msd[k].copy_(h.get_tensor(k).to(msd[k].dtype))
if a.vptq_ckpt or a.authors:
    vb.vptq_bpw_report(model); vb.densify(model, vb.dequant_all(model, dev))
model.eval(); model.seqlen = a.seqlen
import math
class _W:
    def __init__(self, ids): self.input_ids = ids
def chunked_eval(enc, name, chunk=32):
    """llama_eval over blocks of `chunk` segments; exact recombination of its
    exp(sum_i nll_i*seqlen / (n*seqlen)) since every segment has seqlen tokens."""
    ids = enc.input_ids; n = ids.numel() // a.seqlen; tot = 0.0
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        p = float(llama_eval(model, _W(ids[:, s * a.seqlen:e * a.seqlen]), dev, name, save=False))
        tot += math.log(p) * (e - s)
    return math.exp(tot / n)
res = {}
_, wt = get_loaders("wikitext2", seed=0, seqlen=a.seqlen, model=a.base)
res["wikitext2"] = chunked_eval(wt, "wikitext2")
print("PPL wikitext2", res["wikitext2"], flush=True)
for n in a.c4_nsamples:
    _, va = get_c4(n, 0, a.seqlen, a.base)
    res[f"c4old_n{n}"] = chunked_eval(va, "c4")
    print(f"PPL c4old_n{n} ({va.input_ids.numel()} tok)", res[f"c4old_n{n}"], flush=True)
_, cn = get_loaders("c4", seed=0, seqlen=a.seqlen, model=a.base)
res["c4new"] = chunked_eval(cn, "c4"); print("PPL c4new", res["c4new"], flush=True)
json.dump({"base": a.base, "ckpt": a.vptq_ckpt or a.authors or "fp16", "seqlen": a.seqlen, **res}, open(a.out, "w"), indent=1)
