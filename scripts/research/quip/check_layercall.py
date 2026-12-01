"""Check quip_bridge.LayerCall (per-layer captured kwargs) reproduces the full-model forward: run the decoder
layers one by one through LayerCall on real text and compare to model.model(...) hidden states."""
import sys, torch
sys.path.insert(0, "/path/to/CRB/src")
import quip_bridge as qb
from transformers import AutoModelForCausalLM, AutoTokenizer
M = sys.argv[1]; ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
tok = AutoTokenizer.from_pretrained(M)
m = AutoModelForCausalLM.from_pretrained(M, torch_dtype="auto", attn_implementation="sdpa").cuda().eval()
from datasets import load_dataset
txt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"][:400])
ids = tok(txt, return_tensors="pt").input_ids[:, :ctx].cuda()
assert ids.shape[1] == ctx
with torch.no_grad():
    ref = m.model(ids, output_hidden_states=True).hidden_states
    kw = qb.capture_layer_kwargs(m, ctx, "cuda")
    h = m.model.embed_tokens(ids)
    worst = 0
    for i, L in enumerate(m.model.layers):
        h = qb.LayerCall(L, kw[i])(h)[0]
        if i < len(m.model.layers) - 1:
            e = ((h.float() - ref[i + 1].float()).norm() / ref[i + 1].float().norm()).item(); worst = max(worst, e)
    print(f"{M} ctx={ctx}: max rel err per-layer hidden vs full forward = {worst:.2e} "
          f"(types: {sorted(set(getattr(L, 'attention_type', 'full') for L in m.model.layers))})")
