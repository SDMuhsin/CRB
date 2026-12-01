"""FP16 round-trip check for the Gemma-3 port: wt2 PPL on the first N test segments via
(a) full-model forward, (b) the CRB layer-wise Catcher replay (eval_ppl_utils.qwen_eval) with
the layer-type fix, (c) the same replay with the fix hooks removed."""
import os, sys, torch, torch.nn as nn
REPO = "/path/to/CRB"; sys.path[:0] = [REPO, REPO + "/src"]; os.chdir(REPO)
from gemma3_compat import load_gemma3_text
from datautils import get_loaders
from eval_ppl_utils import qwen_eval
M = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
dl = os.environ.get("BILLM_DOWNLOADS_DIR", "./downloads")
model = load_gemma3_text(M, dl).eval()
_, testenc = get_loaders("wikitext2", seed=0, seqlen=model.seqlen, model=M)
ids = testenc.input_ids[:, : N * model.seqlen]
class E: pass
te = E(); te.input_ids = ids
dev = "cuda:0"
with torch.no_grad():
    model.to(dev); nll = 0.0
    for i in range(N):
        b = ids[:, i * 2048:(i + 1) * 2048].to(dev)
        lg = model(b).logits[:, :-1].float()
        nll += nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), b[:, 1:].reshape(-1)).item() * 2048
    model.cpu()
ppl_full = float(torch.exp(torch.tensor(nll / (N * 2048))))
print(f"(a) full forward     PPL = {ppl_full:.5f}  fixes={model._gemma3_fix_state['n_fix']}", flush=True)
with torch.no_grad():
    p_fix = qwen_eval(model, te, dev, "wikitext2", save=False)
print(f"(b) replay + fix     PPL = {p_fix:.5f}  fixes={model._gemma3_fix_state['n_fix']}", flush=True)
for l in model.model.layers:
    l.self_attn._forward_pre_hooks.clear()
with torch.no_grad():
    p_nofix = qwen_eval(model, te, dev, "wikitext2", save=False)
print(f"(c) replay, NO fix   PPL = {p_nofix:.5f}", flush=True)
print(f"RESULT full={ppl_full:.5f} replay_fix={p_fix:.5f} replay_nofix={p_nofix:.5f}")
