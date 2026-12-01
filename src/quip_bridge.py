"""QuIP# (Tseng et al., ICML 2024) bridge: drives the UPSTREAM algorithm on arbitrary HF decoders.

Upstream: https://github.com/Cornell-RelaxML/quip-sharp @ 1d8f873 (clone /path/to/scratch/baselines2/
temp/quip-sharp, symlinked temp/quip-sharp) + patch scripts/research/quip/quip_upstream_H76_hadamard76.patch
(adds a Paley-II Hadamard matrix of order 76 to get_hadK; Qwen3-4B's MLP width 9728 = 76*128).
CUDA kernels (quiptools_cuda, fast_hadamard_transform) built for sm_120 with CUDA 12.8 into an
overlay dir (never into the main env).

Upstream functions called as-is:
  lib.utils.sample_rp1t                 devsets (RedPajama-1T-Sample; load_dataset -> verified mirror)
  lib.algo.finetune.quantize_finetune_decoder_layer
                                        per-block: quip.quantize_linear (RHT incoherence + BlockLDLQ
                                        with E8P12, scale_override) on each linear group in QuIP#'s
                                        fused order (qkv, o, up/gate, down) interleaved with the
                                        within-block fine-tuning (finetune_decoder_layer)
  lib.linear.{QuantizedLinear,FusedQuantizedLinear}, lib.utils.unpack_quip   restore / e2e model
  e2e loop: finetune.finetune_susv_e2e body (see e2e_finetune for the one change)

Architecture adapters (no algorithm change):
  * FusedProxy: QuIP# quantizes q/k/v as ONE fused matrix (shared Hessian) and up/gate as one.
    HF attention/MLP call q_proj(x), k_proj(x), v_proj(x) separately, so q/k/v_proj become thin
    _Slice modules that read the fused module (looked up by attribute at call time, so upstream's
    setattr(...) replacement FusedLinear -> FusedQuantizedLinear is seen) and return their split.
    Phi-3/4 (already-fused qkv_proj / gate_up_proj) use _Cat (torch.cat of the fused splits).
  * LayerCall: upstream fine-tuning calls layer(x, position_ids=...)[0]; modern HF decoder layers
    need the model-level RoPE (and Gemma-3 per-layer-type masks).  LayerCall feeds each layer the
    kwargs captured for THAT layer index from a real full-model forward (no layer-0 replay).
  * Hessians: QuIP# hessian_offline_llama.py math (register_H_hook + accumulate: sum x, sum x x^T,
    count; H = E[xx^T] - mu mu^T, flatH fp32) on 6144 RedPajama seqs; the full devset embedding
    tensor (129-155 GB) does not fit host RAM, so layers are processed in groups with a full-model
    forward per group (identical sums), and the per-sequence Gram is an fp32 GEMM accumulated in
    fp64 (upstream README: "change the accumulator to fp32" on slow-fp64 devices; same adaptation
    as the VPTQ collector, max rel err 3e-5).
"""
import copy
import glob
import json
import os
import sys
import time
from operator import attrgetter

import torch
import torch.nn as nn

QUIP_SRC = os.environ.get("CRB_QUIP_SRC", "/path/to/scratch/baselines2/temp/quip-sharp")
QUIP_OVERLAY = os.environ.get("CRB_QUIP_OVERLAY", "/path/to/scratch/baselines2/quip_overlay")
RP_MIRROR = "/path/to/scratch/cache/downloads/datasets--liang2kl--RedPajama-Data-1T-Sample-Backup"

_UP = {}


def load_upstream():
    if _UP:
        return _UP
    for p in (QUIP_OVERLAY, QUIP_SRC):
        if p not in sys.path:
            sys.path.insert(0, p)
    if "lm_eval.base" not in sys.modules:
        # lib/utils/__init__ imports the upstream LM-Eval-0.3 adaptor (used only by upstream's own
        # zero-shot script, never here); a stub BaseLM avoids pulling lm_eval==0.3.0 + deps.
        import types
        stub, base = types.ModuleType("lm_eval"), types.ModuleType("lm_eval.base")
        base.BaseLM = object
        stub.base = base
        sys.modules.setdefault("lm_eval", stub)
        sys.modules["lm_eval.base"] = base
    import lib.utils as qutils
    import lib.utils.data_utils as qdata
    from lib import codebook
    from lib.algo import finetune as qft
    from lib.algo import quip as qquip
    from lib.linear import FusedLinear, FusedQuantizedLinear, QuantizedLinear
    assert os.path.realpath(qutils.__file__).startswith(os.path.realpath(QUIP_SRC))
    import datasets

    def _mirror(name, *a, **k):
        assert name == "togethercomputer/RedPajama-Data-1T-Sample", name
        files = sorted(glob.glob(f"{RP_MIRROR}/snapshots/*/data/*.parquet"))
        return datasets.load_dataset("parquet", data_files=files, split="train")
    qdata.load_dataset = _mirror          # data SOURCE only (official HF repo is gone)
    _UP.update(utils=qutils, data=qdata, codebook=codebook, ft=qft, quip=qquip,
               FusedLinear=FusedLinear, FusedQuantizedLinear=FusedQuantizedLinear,
               QuantizedLinear=QuantizedLinear)
    return _UP


# ----------------------------------------------------------------------------------------------
# architecture description: fused groups in QuIP#'s order (name, member linears, mode)
# ----------------------------------------------------------------------------------------------
def arch_groups(model):
    mt = model.config.model_type
    if mt == "phi3":
        return [("qkv", "self_attn", "qkv_proj", None),
                ("o", "self_attn", "o_proj", None),
                ("up", "mlp", "gate_up_proj", None),
                ("down", "mlp", "down_proj", None)]
    assert mt in ("llama", "qwen3", "gemma3_text", "mistral", "qwen2"), mt
    return [("qkv", "self_attn", "qkv_proj", ["q_proj", "k_proj", "v_proj"]),
            ("o", "self_attn", "o_proj", None),
            ("up", "mlp", "upgate_proj", ["up_proj", "gate_proj"]),    # QuIP# order: up, gate
            ("down", "mlp", "down_proj", None)]


def phi3_split_sizes(model, which):
    c = model.config
    hd = c.hidden_size // c.num_attention_heads
    if which == "qkv_proj":
        return [c.num_attention_heads * hd, c.num_key_value_heads * hd, c.num_key_value_heads * hd]
    return [c.intermediate_size, c.intermediate_size]                 # gate_up_proj: [gate; up]


class _Slice(nn.Module):
    """q_proj / k_proj / v_proj (or up/gate) stand-in: i-th output of the parent's fused module."""

    def __init__(self, parent, fused_attr, i, n):
        super().__init__()
        object.__setattr__(self, "_parent", parent)   # not a submodule (no cycle)
        self.fused_attr, self.i, self.n = fused_attr, i, n

    def forward(self, x):
        fused = getattr(self._parent, self.fused_attr)
        cache = self._parent.__dict__.setdefault("_crb_fused_cache", {})
        hit = cache.get(self.fused_attr)
        if hit is None or hit[0] is not x:
            hit = (x, fused(x), set())
            cache[self.fused_attr] = hit
        hit[2].add(self.i)
        out = hit[1][self.i]
        if len(hit[2]) == self.n:
            cache.pop(self.fused_attr, None)
        return out


class _Cat(nn.Module):
    """Phi-3 qkv_proj / gate_up_proj stand-in: cat of the fused module's (scaled) splits."""

    def __init__(self, parent, fused_attr):
        super().__init__()
        object.__setattr__(self, "_parent", parent)
        self.fused_attr = fused_attr

    def forward(self, x):
        return torch.cat(getattr(self._parent, self.fused_attr)(x), dim=-1)


def fuse_layer_(model, layer):
    """Replace member linears of `layer` by an upstream FusedLinear (+ proxies). In place."""
    up = load_upstream()
    FusedLinear = up["FusedLinear"]
    for key, sub, fattr, members in arch_groups(model):
        parent = getattr(layer, sub)
        if members is None and model.config.model_type == "phi3" and fattr in ("qkv_proj",
                                                                              "gate_up_proj"):
            lin = getattr(parent, fattr)
            sizes = phi3_split_sizes(model, fattr)
            fl = FusedLinear(-1, sizes, lin.in_features, lin.out_features, bias=False,
                             device=lin.weight.device, dtype=lin.weight.dtype)
            assert lin.bias is None
            with torch.no_grad():
                fl.weight.copy_(lin.weight)
            fused_name = "crb_fused_" + fattr
            setattr(parent, fused_name, fl)
            setattr(parent, fattr, _Cat(parent, fused_name))
        elif members is not None:
            ws = [getattr(parent, m).weight for m in members]
            assert all(getattr(parent, m).bias is None for m in members)
            fl = FusedLinear(-1, [w.shape[0] for w in ws], ws[0].shape[1],
                             sum(w.shape[0] for w in ws), bias=False,
                             device=ws[0].device, dtype=ws[0].dtype)
            with torch.no_grad():
                cur = 0
                for w in ws:
                    fl.weight[cur:cur + w.shape[0]].copy_(w)
                    cur += w.shape[0]
            setattr(parent, fattr, fl)
            for i, m in enumerate(members):
                setattr(parent, m, _Slice(parent, fattr, i, len(members)))
    return layer


def quant_order(model):
    out = []
    for key, sub, fattr, members in arch_groups(model):
        attr = fattr
        if members is None and model.config.model_type == "phi3" and fattr in ("qkv_proj",
                                                                              "gate_up_proj"):
            attr = "crb_fused_" + fattr
        out.append((f"layer.{sub}.{attr}", key))
    return out


# ----------------------------------------------------------------------------------------------
# per-layer kwargs from a real forward (fixes the Gemma-3 sliding/global replay bug by design)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def capture_layer_kwargs(model, ctx, dev):
    layers = model.model.layers
    store = {}
    hooks = []

    def mk(i):
        def pre(mod, args, kwargs):
            kw = {}
            for k, v in kwargs.items():
                if k in ("past_key_values", "past_key_value", "use_cache", "output_attentions",
                         "cache_position"):
                    continue
                if isinstance(v, torch.Tensor):
                    v = v.detach().to("cpu")
                elif isinstance(v, tuple):
                    v = tuple(t.detach().to("cpu") if isinstance(t, torch.Tensor) else t for t in v)
                kw[k] = v
            store[i] = kw
        return pre
    for i, L in enumerate(layers):
        hooks.append(L.register_forward_pre_hook(mk(i), with_kwargs=True))
    ids = torch.zeros(1, ctx, dtype=torch.long, device=dev)
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    assert len(store) == len(layers)
    return store


class LayerCall(nn.Module):
    """layer(x, position_ids=None) -> (out,) with this layer's captured kwargs (upstream API)."""

    def __init__(self, layer, kwargs):
        super().__init__()
        self.layer = layer
        object.__setattr__(self, "_kw", kwargs)
        object.__setattr__(self, "_kw_dev", {})

    def _kwargs(self, dev, dtype):
        key = (str(dev), dtype)
        if key not in self._kw_dev:
            kw = {}
            for k, v in self._kw.items():
                if k == "position_ids":
                    v = v.to(dev)
                elif k == "position_embeddings":
                    v = tuple(t.to(dev) for t in v)
                elif isinstance(v, torch.Tensor):
                    v = v.to(dev)
                kw[k] = v
            self._kw_dev[key] = kw
        return self._kw_dev[key]

    def forward(self, x, position_ids=None, **_ignored):
        # upstream feeds fp16 inputs to an fp32 (.float()) layer and relies on Llama's RMSNorm returning
        # fp32; Gemma-3's RMSNorm returns the input dtype, so cast inputs to the layer's float dtype
        # (same arithmetic as upstream on Llama: the fp16/bf16 input is exactly representable in fp32).
        pd = self.layer.input_layernorm.weight.dtype
        if x.dtype != pd:
            x = x.to(pd)
        # micro-batch over the batch dim (decoder blocks are per-sequence independent -> identical outputs
        # and gradients); keeps fp32 attention within a 24 GB slice for upstream's ft_bs=4 batches
        mb = int(os.environ.get("CRB_QUIP_MICROBATCH", "1"))
        kw = self._kwargs(x.device, x.dtype)
        outs = []
        for j in range(0, x.shape[0], mb):
            o = self.layer(x[j:j + mb], **kw)
            outs.append(o[0] if isinstance(o, (tuple, list)) else o)
        return (torch.cat(outs, 0) if len(outs) > 1 else outs[0],)


# ----------------------------------------------------------------------------------------------
# Hessians (QuIP# format), grouped full-model forwards
# ----------------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


@torch.no_grad()
def collect_hessians(model, devset, dev, out_dir, group_layers=9, bs=1):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from vptq_bridge import HOOK_REP, _get_module
    from run_tesseraq import detect_model_type
    up = load_upstream()
    reps = HOOK_REP[detect_model_type(model)]
    os.makedirs(out_dir, exist_ok=True)
    layers = model.model.layers
    nL = len(layers)
    t0 = time.time()
    for g0 in range(0, nL, group_layers):
        grp = list(range(g0, min(g0 + group_layers, nL)))
        if all(os.path.exists(os.path.join(out_dir, f"{li}_down.pt")) for li in grp):
            continue
        acc, hooks = {}, []
        for li in grp:
            for key, path in reps.items():
                mod = _get_module(layers[li], path)
                n = mod.in_features
                st = {"H": torch.zeros(n, n, dtype=torch.float64, device=dev),
                      "mu": torch.zeros(n, dtype=torch.float64, device=dev), "ct": 0, "n": n}
                acc[(li, key)] = st

                def hook(m, x, st=st):
                    x = x[0].reshape(-1, st["n"])
                    st["mu"].add_(x.to(torch.float64).sum(dim=0))
                    xf = x.float()
                    st["H"].add_((xf.T @ xf).to(torch.float64))
                    st["ct"] += len(x)
                hooks.append(mod.register_forward_pre_hook(hook))

        def stop(m, a, o):
            raise _Stop()
        hooks.append(layers[grp[-1]].register_forward_hook(stop))
        for j in range(0, len(devset), bs):
            try:
                model.model(input_ids=devset[j:j + bs].to(dev), use_cache=False)
            except _Stop:
                pass
        for h in hooks:
            h.remove()
        for (li, key), st in acc.items():   # == hessian_offline_llama.accumulate (single process)
            mu, H, ct = st["mu"], st["H"], st["ct"]
            mu.div_(ct)
            H.div_(ct)
            H.addmm_(-mu.unsqueeze(-1), mu.unsqueeze(0))
            torch.save({"flatH": up["utils"].sym_to_flat(H.to(torch.float32)).cpu(),
                        "mu": mu.to(torch.float32).cpu(), "n": H.shape[0], "ct": ct},
                       os.path.join(out_dir, f"{li}_{key}.pt"))
        del acc
        torch.cuda.empty_cache()
        print(f"HESSIAN layers {grp[0]}-{grp[-1]} done ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(out_dir, "hessian_manifest.json"), "w") as f:
        json.dump({"nsamples": int(devset.shape[0]), "ctx": int(devset.shape[1]), "n_layers": nL,
                   "source": "RedPajama-1T-Sample mirror via upstream sample_rp1t",
                   "accum": "per-seq fp32 GEMM, fp64 accumulate",
                   "format": "QuIP# flatH,mu,n,ct (covariance; quantize_linear adds mu mu^T)"}, f)


# ----------------------------------------------------------------------------------------------
# quantize + within-block fine-tuning (upstream quantize_finetune_llama.main, generic layers)
# ----------------------------------------------------------------------------------------------
def quantize_model(model, devset, layer_kw, args, dev, save_path, resident=False):
    """Mirrors quantize_finetune_llama.main(): FP layer outputs on the devset give the (input,
    target) pair of every block (FP inputs, not quantized-propagated, as upstream), then upstream
    quantize_finetune_decoder_layer on a float copy of the block with fused groups."""
    up = load_upstream()
    cb = up["codebook"].get_codebook(args.codebook)
    os.makedirs(save_path, exist_ok=True)
    layers = model.model.layers
    # FP block inputs/targets for the devset live in two file-backed (mmap) buffers under save_path
    # (page cache, reclaimable) instead of anonymous RAM -- host RAM is shared with pinned AQLM jobs.
    dt = model.model.embed_tokens.weight.dtype
    shape = (devset.shape[0], devset.shape[1], model.config.hidden_size)
    numel = shape[0] * shape[1] * shape[2]
    bufs = []
    for nm in ("act_a.bin", "act_b.bin"):
        fn = os.path.join(save_path, nm)
        bufs.append(torch.from_file(fn, shared=True, size=numel, dtype=dt).view(shape))
    with torch.no_grad():
        for j in range(0, len(devset), 16):
            ed = model.model.embed_tokens.weight.device
            bufs[0][j:j + 16] = model.model.embed_tokens(devset[j:j + 16].to(ed)).cpu()
    cur = bufs[0]
    t0 = time.time()
    for i in range(len(layers)):
        done = all(os.path.exists(f"{save_path}/{i}_{k}.pt") for _, k in quant_order(model)) and \
            os.path.exists(f"{save_path}/{i}_layer_state.pt")
        L = layers[i]
        call = LayerCall(L, layer_kw[i])
        nxt = bufs[1] if cur.data_ptr() == bufs[0].data_ptr() else bufs[0]
        L.to(dev)
        with torch.no_grad():
            for j in range(0, len(cur), args.batch_size):
                nxt[j:j + args.batch_size] = call(cur[j:j + args.batch_size].to(dev))[0].cpu()
        if not resident:
            L.cpu()
        if not done:
            mixed = copy.deepcopy(L).cpu()   # upstream quantizes a CPU copy (resident mode: L stays on GPU)
            fuse_layer_(model, mixed)
            wrapped = LayerCall(mixed, layer_kw[i])
            torch.set_grad_enabled(True)   # upstream main disables grad globally; ft enables below
            up["ft"].quantize_finetune_decoder_layer(
                wrapped, quant_order(model), i, cb, args, dev, cur, nxt)
            torch.set_grad_enabled(False)
            # all non-quantized tensors of the block (norms; q_norm/k_norm; Gemma pre/post-FF norms)
            sd = {k: v.detach().to(torch.float32).cpu() for k, v in mixed.state_dict().items()
                  if not _is_quant_key(k)}
            torch.save(sd, f"{save_path}/{i}_layer_state.pt")
            del mixed, wrapped
        cur = nxt
        torch.cuda.empty_cache()
        print(f"QUIP layer {i} done ({time.time() - t0:.0f}s)", flush=True)
    del bufs, cur, nxt
    for nm in ("act_a.bin", "act_b.bin"):
        os.remove(os.path.join(save_path, nm))


_QKEYS = ("codebook_class", "Qidxs", "SU", "SV", "Wscale", "codebook_id", "fuse_scales", "had_left", "had_right",
          "scaleWH", ".A", ".B")


def _is_quant_key(k):
    return any(s in k for s in _QKEYS) or k.endswith("_proj.weight") or ".crb_fused_" in k


# ----------------------------------------------------------------------------------------------
# restore: HF model with upstream (Fused)QuantizedLinear modules; dense export for eval
# ----------------------------------------------------------------------------------------------
def build_quant_model(model, ckpt, train_mode=False, grad_ckpt=False, lmhead=True):
    up = load_upstream()
    cfg = torch.load(os.path.join(ckpt, "config.pt"), weights_only=False)
    qp = cfg["quip_params"]
    cbid = up["codebook"].get_id(qp["codebook"])
    shared_args = (qp["codesz"], qp["packsz"], qp["pack_out"], qp["idx_dtype"], qp["codebook_version"])
    shared_kw = dict(rank=0, rescale_WH=False, resid_scale_override=qp["resid_scale_override"],
                     bias=False, train_mode=train_mode, grad_ckpt=grad_ckpt)
    layers = model.model.layers
    for i, L in enumerate(layers):
        fuse_layer_(model, L)
        for attr, key in quant_order(model):
            saved = torch.load(f"{ckpt}/{i}_{key}.pt", map_location="cpu", weights_only=False)
            shapes = saved["shapes"]
            if saved["fused"]:
                ql = up["FusedQuantizedLinear"](-1, [s[0] for s in shapes], shapes[0][1],
                                                sum(s[0] for s in shapes), *shared_args, **shared_kw)
                for j in range(len(saved["scales"])):
                    ql.fuse_scales[j].copy_(torch.as_tensor(saved["scales"][j]))
            else:
                ql = up["QuantizedLinear"](shapes[0][1], shapes[0][0], *shared_args, **shared_kw)
            up["utils"].unpack_quip(ql, saved, cbid, qp["codesz"])
            path = attr.split(".")[1:]
            setattr(attrgetter(".".join(path[:-1]))(L), path[-1], ql)
        st = torch.load(f"{ckpt}/{i}_layer_state.pt", map_location="cpu", weights_only=False)
        sd = L.state_dict()
        for k, v in st.items():
            if _is_quant_key(k):
                continue
            sd[k].copy_(v.to(sd[k].dtype))
    if lmhead and os.path.exists(os.path.join(ckpt, "lmhead.pt")):
        d = torch.load(os.path.join(ckpt, "lmhead.pt"), map_location="cpu", weights_only=False)
        with torch.no_grad():
            model.lm_head.weight.copy_(d["lm_head"].to(model.lm_head.weight.dtype))
            model.model.norm.weight.copy_(d["norm"].to(model.model.norm.weight.dtype))
    return model


def quip_modules(model):
    up = load_upstream()
    return {n: m for n, m in model.named_modules()
            if isinstance(m, (up["QuantizedLinear"], up["FusedQuantizedLinear"]))}


@torch.no_grad()
def dense_weight(ql, dev):
    """Exact fp32 effective weight [out, in] of an upstream (Fused)QuantizedLinear (non-train-mode):
    the cache_WH composition (decompress E8P / scale, left Hadamard, right Hadamard) in fp32 without
    its final fp16 cast, then SU (input signs), SV*scale (output scale, Wscale fused) and the fused
    per-part scales -- i.e. W such that forward(x) == x @ W.T up to the forward's fp16 matmul."""
    import quiptools_cuda
    from lib.utils.matmul_had import matmul_hadU_cuda
    ql = ql.to(dev)
    if not ql.built_codebook_class:
        assert not ql.train_mode
        ql(torch.zeros(1, ql.in_features, device=dev, dtype=torch.float16))
    cc = ql.codebook_class
    m, n = len(ql.SV), len(ql.SU)
    dec = quiptools_cuda.decompress_packed_e8p(ql.Qidxs_list[0].view(m // 16, n // 64, 8, 4),
                                               cc.codebook.grid_packed_abs).float() / cc.scale
    had_left = ql.had_left_T.T.contiguous() if ql.had_left_T is not None else None
    W = matmul_hadU_cuda(matmul_hadU_cuda(dec, had_left, ql.K_left).T, ql.had_right, ql.K_right)
    Weff = (W * ql.SU.float()[:, None] * (ql.SV.float() * cc.scale)[None, :]).T.contiguous()
    if hasattr(ql, "fuse_scales"):
        cur = 0
        for s, sc in zip(ql.fuse_sizes, ql.fuse_scales):
            Weff[cur:cur + s] *= sc.float()
            cur += s
    return Weff


@torch.no_grad()
def densify(model, dev):
    """Replace every upstream quantized module by plain nn.Linear(s) holding its dense weight."""
    qms = quip_modules(model)
    for name, ql in qms.items():
        W = dense_weight(ql, dev).cpu()
        parent = attrgetter(".".join(name.split(".")[:-1]))(model)
        attr = name.split(".")[-1]
        dtype = model.model.embed_tokens.weight.dtype
        if attr.startswith("crb_fused_"):                      # phi3: back to one Linear
            lin = nn.Linear(W.shape[1], W.shape[0], bias=False, dtype=dtype)
            lin.weight.copy_(W)
            setattr(parent, attr[len("crb_fused_"):], lin)
            delattr(parent, attr)
            continue
        sizes = getattr(ql, "fuse_sizes", None)
        members = None
        for key, sub, fattr, mem in arch_groups(model):
            if fattr == attr:
                members = mem
        if members is None:
            lin = nn.Linear(W.shape[1], W.shape[0], bias=False, dtype=dtype)
            lin.weight.copy_(W)
            setattr(parent, attr, lin)
        else:
            cur = 0
            for m, s in zip(members, sizes):
                lin = nn.Linear(W.shape[1], s, bias=False, dtype=dtype)
                lin.weight.copy_(W[cur:cur + s])
                cur += s
                setattr(parent, m, lin)
            delattr(parent, attr)
        ql.cpu()
    return len(qms)


def quip_bpw_report(model):
    """Stored bits / replaced weights: packed E8P indices at their int container width (= 16 bits
    per 8 weights), SU/SV fp16, per-fused-part scales (fp32), + the 1 KiB E8P table (shared, once)."""
    qms = quip_modules(model)
    bits = {"Qidxs": 0, "SU_SV": 0, "fuse_scales": 0}
    nw = 0
    for n, m in qms.items():
        nw += m.in_features * m.out_features
        q = m.Qidxs if hasattr(m, "Qidxs") else None
        if q is None:
            q = torch.cat([getattr(m, f"Qidxs_{i}").flatten() for i in range(len(m.Qidxs_list))])
        bits["Qidxs"] += q.numel() * q.element_size() * 8
        bits["SU_SV"] += (m.SU.numel() + m.SV.numel()) * 16
        if hasattr(m, "fuse_scales"):
            bits["fuse_scales"] += m.fuse_scales.numel() * 32
    bits["E8P_table_1KiB"] = 1024 * 8
    tot = sum(bits.values())
    rep = {"n_weights": nw, "n_modules": len(qms), "streams_bpw": {k: v / nw for k, v in bits.items()},
           "bpw": tot / nw}
    print(f"QUIP-BPW: {len(qms)} quantized modules, {nw} weights", flush=True)
    for k, v in rep["streams_bpw"].items():
        print(f"QUIP-BPW   {k:16s} {v:.5f}", flush=True)
    print(f"QUIP-BPW   TOTAL            {rep['bpw']:.5f}", flush=True)
    return rep
