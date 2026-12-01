"""Exactness test of vptq_bridge.collect_hessians (layer-by-layer replay of captured layer-0 kwargs)
against hooks on a plain full-model HF forward over the same samples.
usage: check_hessian_collector.py MODEL [nsamples] [seqlen]"""
import os, sys, tempfile, torch
sys.path.insert(0, "/path/to/CRB"); sys.path.insert(0, "/path/to/CRB/src")
import vptq_bridge as vb
from run_tesseraq import get_model, detect_model_type
from datautils import get_loaders
M = sys.argv[1]; ns = int(sys.argv[2]) if len(sys.argv) > 2 else 4; sl = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
only = set(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else None  # reference-hook subset (memory)
dev = torch.device("cuda:0")
tl, _ = get_loaders("wikitext2", nsamples=512, seed=0, seqlen=2048, model=M)   # the benchmark calib cache
tl = [(x[0][:, :sl], None) for x in tl[:ns]]
model = get_model(M); mt = detect_model_type(model)
tmp = tempfile.mkdtemp(dir="/path/to/scratch/cache/tmp")
vb.collect_hessians(model, tl, dev, tmp, mt)
del model; torch.cuda.empty_cache()
model = get_model(M).to(dev); model.config.use_cache = False
os.environ["CRB_VPTQ_HESS_FP64"] = "1"   # reference = verbatim upstream fp64 hook
reps = vb.HOOK_REP[mt]; dones = {}
for li, layer in enumerate(model.model.layers):
    if only is not None and li not in only: continue
    for k, n in reps.items():
        dones[(li, k)] = vb.register_H_hook(vb._get_module(layer, n), dev)
with torch.no_grad():
    for x, _ in tl:
        model(x.to(dev))
worst = 0.0
for (li, k), done in dones.items():
    H, mu, ct = done(); mu.div_(ct); H.div_(ct); H.addmm_(-mu.unsqueeze(-1), mu.unsqueeze(0))
    ref = vb.sym_to_flat(H.float())
    got = torch.load(os.path.join(tmp, f"{li}_{k}.pt"))
    assert got["n"] == H.shape[0] and got["ct"] == ct, (li, k)
    e = ((got["flatH"] - ref).norm() / ref.norm()).item()
    worst = max(worst, e)
    if only is not None or li in (0, 1, 5, len(model.model.layers) - 1): print(f"layer {li:2d} {k:4s} rel_fro_err {e:.2e}", flush=True)
print(f"HESSCHECK {M}: worst rel Frobenius error over {len(dones)} Hessians = {worst:.3e}", flush=True)
