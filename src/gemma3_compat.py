"""Gemma-3 port helper (held-out arch, 2026-11-06). Imported ONLY from the gemma branches of
the model loaders (run.get_model / run_tesseraq.get_model); no other architecture touches it.

Problem: every CRB layer-wise path (run.py quant_sequential, eval_ppl_utils.*_eval, the K31
block/assign tuners, TesseraQ, k36) captures the decoder-layer kwargs ONCE at layer 0 (the
Catcher pattern) and replays them into every block. Gemma-3 interleaves 5 sliding-window
(local RoPE base 1e4, window 1024) layers with 1 global layer (RoPE base 1e6, linear x8,
full causal mask). Layer 0 is a sliding layer, so a naive replay would feed the local RoPE and
the 1024-window mask to the global layers.

Fix: a forward-pre-hook on every *global* Gemma3Attention. If the incoming position_embeddings
are the LOCAL RoPE (i.e. the layer-0 kwargs are being replayed), it substitutes the global RoPE
for the same position_ids and widens the sliding mask to the plain causal mask. In a normal
full-model forward the global layers already receive the global RoPE, so the hook is a no-op
(passthrough) and padding masks etc. are untouched.
"""
import copy

import torch


def _full_from_sliding(mask):
    """Plain causal mask with the same dtype/shape/device as a sliding-window mask."""
    if mask is None:
        return None
    q, kv = mask.shape[-2], mask.shape[-1]
    i = torch.arange(q, device=mask.device).view(q, 1)
    j = torch.arange(kv, device=mask.device).view(1, kv)
    allowed = j <= i + (kv - q)
    if mask.dtype == torch.bool:            # sdpa-style: True = attend
        return mask | allowed
    return mask.masked_fill(allowed, 0)     # eager additive: 0 = attend, min = blocked


def install_layer_type_fix(model):
    text = model.model
    cfg = model.config
    types = list(cfg.layer_types)
    assert types[0] == "sliding_attention", types[:6]
    rot_src = text.rotary_emb
    cache = {}

    def _rope(x, position_ids, layer_type):
        dev = x.device
        r = cache.get(dev)
        if r is None:
            r = copy.deepcopy(rot_src).to(dev)       # fp32 inv_freq buffers kept
            cache[dev] = r
        return r(x, position_ids, layer_type)

    state = {"n_fix": 0}

    def _hook(mod, args, kwargs):
        pe = kwargs.get("position_embeddings")
        in_args = pe is None and len(args) > 1
        if in_args:
            pe = args[1]
        if pe is None:
            return None
        hs = kwargs.get("hidden_states", args[0] if args else None)
        cos = pe[0]
        S = cos.shape[-2]
        pos = kwargs.get("position_ids")
        if pos is None:
            pos = torch.arange(S, device=cos.device).unsqueeze(0)
        pos = pos[:1].to(cos.device)
        lc, _ = _rope(cos, pos, "sliding_attention")
        if lc.shape[-2:] != cos.shape[-2:] or not torch.allclose(
                cos[:1].float(), lc.float(), atol=1e-3, rtol=0):
            return None                              # already global RoPE -> untouched
        gc, gs = _rope(hs if hs is not None else cos, pos, "full_attention")
        gc = gc.to(cos.dtype)
        gs = gs.to(cos.dtype)
        if cos.shape[0] != gc.shape[0]:
            gc = gc.expand(cos.shape[0], *gc.shape[1:])
            gs = gs.expand(cos.shape[0], *gs.shape[1:])
        new_pe = (gc, gs)
        state["n_fix"] += 1
        if in_args:
            args = (args[0], new_pe) + tuple(args[2:])
            if len(args) > 2:
                args = args[:2] + (_full_from_sliding(args[2]),) + tuple(args[3:])
            else:
                kwargs["attention_mask"] = _full_from_sliding(kwargs.get("attention_mask"))
        else:
            kwargs["position_embeddings"] = new_pe
            kwargs["attention_mask"] = _full_from_sliding(kwargs.get("attention_mask"))
        return args, kwargs

    n = 0
    for li, layer in enumerate(text.layers):
        attn = layer.self_attn
        assert attn.layer_type == types[li]
        if attn.layer_type == "full_attention":
            attn.register_forward_pre_hook(_hook, with_kwargs=True)
            n += 1
    model._gemma3_fix_state = state
    print(f"GEMMA3: layer-type replay fix on {n}/{len(types)} global attention layers "
          f"(sliding_window={cfg.sliding_window})", flush=True)
    return model


def load_gemma3_text(model_name, downloads_dir):
    """Gemma3ForCausalLM (text decoder) in bf16/eager, with the replay fix installed."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, cache_dir=downloads_dir,
        use_safetensors=True, attn_implementation="eager")
    assert model.__class__.__name__ == "Gemma3ForCausalLM", model.__class__.__name__
    model.seqlen = min(model.config.max_position_embeddings, 2048)
    install_layer_type_fix(model)
    return model
