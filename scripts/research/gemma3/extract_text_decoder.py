"""Extract the text decoder of google/gemma-3-4b-pt (ungated byte-identical mirror
unsloth/gemma-3-4b-pt: model-0000{1,2}-of-00002.safetensors LFS pointers equal the google
repo's) into a stand-alone Gemma3ForCausalLM checkpoint, so every CRB loader sees the usual
model.model.layers / model.lm_head layout. The SigLIP vision tower + projector are not part
of the text path (text-only evals never touch them) and are left out unquantized.
Verifies logits(ConditionalGeneration, text-only) == logits(extracted CausalLM) bitwise."""
import os, shutil, sys, torch
from transformers import Gemma3ForConditionalGeneration, Gemma3ForCausalLM, AutoTokenizer

SRC = sys.argv[1]
OUT = sys.argv[2]
mm = Gemma3ForConditionalGeneration.from_pretrained(SRC, torch_dtype=torch.bfloat16,
                                                    attn_implementation="eager")
tcfg = mm.config.text_config
tcfg.architectures = ["Gemma3ForCausalLM"]
tcfg.torch_dtype = torch.bfloat16
lm = Gemma3ForCausalLM(tcfg).to(torch.bfloat16)
sd = {k: v for k, v in mm.model.language_model.state_dict().items()}
missing, unexpected = lm.model.load_state_dict(sd, strict=True), None
lm.lm_head.weight = lm.model.embed_tokens.weight          # tied, as in the checkpoint
# .to(bf16) also cast the (non-persistent) fp32 RoPE inv_freq buffers; take the source's
# fp32 rotary module (from_pretrained on the saved dir recomputes them in fp32 anyway).
lm.model.rotary_emb = mm.model.language_model.rotary_emb
assert torch.equal(mm.lm_head.weight, lm.lm_head.weight)
lm.eval(); mm.eval()
tok = AutoTokenizer.from_pretrained(SRC)
ids = tok("The capital of France is Paris. The quick brown fox jumps over the lazy dog, "
          "and quantization of large language models", return_tensors="pt").input_ids
print("ids", ids.shape, ids[0, :4].tolist())
with torch.no_grad():
    a = mm(input_ids=ids).logits
    b = lm(input_ids=ids).logits
print("max|dlogit| =", (a.float() - b.float()).abs().max().item(), "equal:", torch.equal(a, b))
assert torch.equal(a, b)
os.makedirs(OUT, exist_ok=True)
lm.save_pretrained(OUT, safe_serialization=True)
for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json",
          "special_tokens_map.json", "added_tokens.json", "generation_config.json"):
    p = os.path.join(SRC, f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, f))
print("saved", OUT, sorted(os.listdir(OUT)))
del lm
re = Gemma3ForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16, attn_implementation="eager").eval()
with torch.no_grad():
    c = re(input_ids=ids).logits
print("reloaded: equal:", torch.equal(a, c), "tied:", re.lm_head.weight.data_ptr() == re.model.embed_tokens.weight.data_ptr())
assert torch.equal(a, c)
