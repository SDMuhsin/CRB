"""P1 check: AQEngine XTX with fp32-GEMM/fp64-accumulate (P1) vs upstream native fp64, on real layer
inputs (Llama-2-7B layer 0+1 sublayers, first N calibration sequences of AQLM's own RedPajama file)."""
import glob, os, sys, torch
sys.path.insert(0, "/path/to/scratch/baselines2/temp/AQLM")
from aq_engine import AQEngine
from transformers import AutoModelForCausalLM
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
torch.backends.cuda.matmul.allow_tf32 = False
data = torch.load(glob.glob("/path/to/scratch/cache/downloads/datasets--Vahe1994--AQLM/snapshots/*/data/"
                            "red_pajama_n=4096_4096_context_length_llama.pth")[0])[:N]
m = AutoModelForCausalLM.from_pretrained("NousResearch/Llama-2-7b-hf", torch_dtype=torch.float16).cuda().eval()
caps = {}
def hook(name):
    def f(mod, inp):
        caps.setdefault(name, []).append(inp[0].detach())
    return f
names = {}
for li in (0, 1):
    for n, mod in m.model.layers[li].named_modules():
        if isinstance(mod, torch.nn.Linear):
            names[f"{li}.{n}"] = mod; mod.register_forward_pre_hook(hook(f"{li}.{n}"))
worst = 0
with torch.no_grad():
    for s in data:
        caps.clear()
        m.model(s.cuda()[:, :], use_cache=False) if False else m(s.cuda(), use_cache=False)
        for k, xs in caps.items():
            if k not in names: continue
            e = names[k].__dict__.setdefault("_engs", None)
            if e is None:
                os.environ["CRB_AQLM_XTX_FP32GEMM"] = "0"; a = AQEngine(names[k])
                b = AQEngine(names[k]); names[k]._engs = (a, b); e = names[k]._engs
            os.environ["CRB_AQLM_XTX_FP32GEMM"] = "0"; e[0].add_batch(xs[0])
            os.environ["CRB_AQLM_XTX_FP32GEMM"] = "1"; e[1].add_batch(xs[0])
for k, mod in names.items():
    a, b = mod._engs
    rel = ((a.XTX - b.XTX).norm() / a.XTX.norm()).item()
    worst = max(worst, rel); print(f"{k:28s} rel_fro_err={rel:.3e}")
print(f"WORST rel Frobenius err (P1 vs fp64) over {len(names)} sublayers, N={N}: {worst:.3e}")
