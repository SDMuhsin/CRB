"""Per-layer bitwise check: Catcher-replayed layer-0 kwargs (+ Gemma-3 fix) vs the model's own
forward (output_hidden_states), one wt2 test segment."""
import os, sys, torch
REPO = "/path/to/CRB"; sys.path[:0] = [REPO, REPO + "/src"]; os.chdir(REPO)
from gemma3_compat import load_gemma3_text
from datautils import get_loaders
M = sys.argv[1]
model = load_gemma3_text(M, os.environ.get("BILLM_DOWNLOADS_DIR")).eval().to("cuda:0")
_, te = get_loaders("wikitext2", seed=0, seqlen=2048, model=M)
b = te.input_ids[:, 2048:4096].cuda()
cap = {}
def pre(mod, args, kwargs):
    cap["x"] = args[0] if args else kwargs["hidden_states"]; cap["kw"] = dict(kwargs); raise ValueError
h = model.model.layers[0].register_forward_pre_hook(pre, with_kwargs=True)
try:
    with torch.no_grad(): model(b)
except ValueError: pass
h.remove()
with torch.no_grad():
    ref = model.model(b, output_hidden_states=True).hidden_states
    x = cap["x"]; kw = cap["kw"]
    print("kw keys", sorted(kw), "mask", None if kw.get("attention_mask") is None else (kw["attention_mask"].dtype, tuple(kw["attention_mask"].shape)))
    bad = []
    for i, l in enumerate(model.model.layers):
        x = l(x, **kw); x = x[0] if isinstance(x, tuple) else x
        if i + 1 < len(model.model.layers):
            eq = torch.equal(x, ref[i + 1]); d = (x.float() - ref[i + 1].float()).abs().max().item()
            if not eq: bad.append((i, l.self_attn.layer_type, d))
print("non-bitwise layers:", bad[:8], "n=", len(bad), "fixes", model._gemma3_fix_state["n_fix"])
