"""Evaluate an authors-published VPTQ checkpoint (VPTQ-community/*) in the CRB eval pipeline.

Loads the FP base model, rebuilds every quantized Linear as an upstream VQuantLinear from the
checkpoint's config_for_layers + tensors, reports honest bpw with the same accounting function
as our integration (src/vptq_bridge.vptq_bpw_report), dequantizes (upstream VQuantLinear.dequant)
and runs evaluate_and_log_all.  Optional --dump_wq DIR writes dense dequantized weights.
usage: eval_authors_ckpt.py BASE_MODEL CKPT_REPO [--ppl_eval_seqlen N] [eval flags]
"""
import argparse, json, os, sys
import torch
REPO = "/path/to/CRB"
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "src"))
import vptq_bridge as vb
from eval_utils import add_eval_cli, resolve_eval_flags, evaluate_and_log_all

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("ckpt")
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--dump_wq", default=None)
add_eval_cli(ap)
a = ap.parse_args()
from huggingface_hub import snapshot_download
from safetensors import safe_open
d = snapshot_download(a.ckpt, cache_dir=os.environ.get("BILLM_DOWNLOADS_DIR"))
cfg = json.load(open(os.path.join(d, "config.json")))["quantization_config"]["config_for_layers"]
from run_tesseraq import get_model
model = get_model(a.base)
VQ = vb.load_upstream()["VQuantLinear"]
dtype = next(iter(model.parameters())).dtype
files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".safetensors")]
handles = [safe_open(f, "pt", device="cpu") for f in files]
where = {k: h for h in handles for k in h.keys()}
for n, c in cfg.items():
    c = dict(c); c["bias"] = bool(c.get("bias"))
    m = VQ(**c, dtype=dtype)
    sd = {k[len(n) + 1:]: where[k].get_tensor(k) for k in where if k.startswith(n + ".")}
    m.res_indices = None if "res_indices" not in sd else m.res_indices
    miss, unexp = m.load_state_dict(sd, strict=False)
    assert not miss and not unexp, (n, miss, unexp)
    parent = vb._get_module(model, n.rsplit(".", 1)[0]); setattr(parent, n.rsplit(".", 1)[1], m)
# non-linear tensors of the checkpoint (embeddings/norms/lm_head) must equal the base model's
sd = model.state_dict(); nd = 0
for k, h in where.items():
    if k in sd and not any(k.startswith(n + ".") for n in cfg):
        t = h.get_tensor(k)
        if not torch.equal(t.to(sd[k].dtype), sd[k]): nd += 1; sd[k].copy_(t.to(sd[k].dtype))
print(f"AUTHORS-CKPT: {len(cfg)} VQuantLinear; {nd} non-quantized tensors differed from base (copied)", flush=True)
rep = vb.vptq_bpw_report(model)
dev = torch.device(a.device)
dense = vb.dequant_all(model, dev)
if a.dump_wq:
    os.makedirs(a.dump_wq, exist_ok=True); vb.save_dense_wq(dense, a.dump_wq)
vb.densify(model, dense); model.eval()
fl = resolve_eval_flags(a, primary_dataset="wikitext2")
evaluate_and_log_all(model, a.base, dev, method="vptq-authors-" + a.ckpt.split("/")[-1], bpw=rep["bpw"],
    seed=0, blocksize=0, salient_metric="", extra_params={"ckpt": a.ckpt}, quantization_time_s=0,
    ppl_datasets=fl["ppl_datasets"], eval_mmlu=fl["eval_mmlu"], eval_hellaswag=fl["eval_hellaswag"],
    eval_arc=fl["eval_arc"], ppl_eval_seqlen=fl["ppl_eval_seqlen"],
    save_title_prefix="vptq_authors_" + a.ckpt.split("/")[-1], eval_tasks=fl["eval_tasks"])
