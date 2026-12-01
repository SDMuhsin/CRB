"""VPTQ (Microsoft, EMNLP 2024) bridge: wraps the UNMODIFIED upstream algorithm.

Upstream: https://github.com/microsoft/VPTQ  branch `algorithm` @ 5a8dfb9, cloned to
/path/to/scratch/temp/VPTQ (symlinked as /path/to/CRB/temp/VPTQ).  Nothing here
re-implements VPTQ.  What this module does:

  * load_upstream()        puts the upstream `vptq` package (+ cuml/cupy, which live in an
                           isolated overlay venv so the pinned torch/numpy/transformers stack
                           is never touched) on sys.path *after* the main env.
  * collect_hessians()     writes QuIP#/VPTQ-format Hessian files ({layer}_{qkv,o,up,down}.pt
                           with flatH/mu/n/ct).  The hook + accumulate math is copied verbatim
                           from VPTQ's own collector (github.com/VPTQ/hessian_collector,
                           hessian_collector.py: register_H_hook / accumulate / sym_to_flat);
                           only the data source (our datautils loader) and the per-block
                           replay (run_tesseraq.get_blocks_and_kwargs, incl. the Gemma-3 fix)
                           are ours.  Inputs are FP-model activations, as in upstream.
  * make_inv_hessians()    runs the upstream inverse-Hessian script (gist ec98a86c, linked by
                           the VPTQ authors in issues #79/#180/#191) as-is via runpy.
  * quantize_model()       calls upstream vptq.layer_quantizer.layer_quantizer() per decoder
                           layer (Hessian-weighted k-means init, channel-independent
                           second-order VQ, optional residual / outlier codebooks, norm, perm).
  * pack/save/restore      upstream vptq.utils.pack.convert_idx_dtype() produces the packed
                           deployable layout; restore rebuilds upstream VQuantLinear modules
                           from that layout and dequantizes with VQuantLinear.dequant().
  * vptq_bpw_report()      honest bpw from the *stored packed tensors* (every stream).

Upstream patches (applied at import time only if CRB_VPTQ_PATCHES contains the patch name,
documented in temp/vptq_patches.md): see PATCHES below.  Default = no patches.
"""
import json
import logging
import math
import os
import runpy
import site
import sys
import time

import torch
import torch.nn as nn

VPTQ_SRC = os.environ.get("CRB_VPTQ_SRC", "/path/to/scratch/temp/VPTQ")
VPTQ_OVERLAY = os.environ.get(
    "CRB_VPTQ_OVERLAY",
    "/path/to/scratch/env_vptq_cuml/lib/python3.10/site-packages")
VPTQ_INVH_SCRIPT = os.environ.get(
    "CRB_VPTQ_INVH_SCRIPT", "/path/to/scratch/temp/vptq_aux/invhessian.py")

_UP = {}


def load_upstream():
    """Import the upstream algorithm-branch modules (cuml overlay appended last)."""
    if _UP:
        return _UP
    if VPTQ_OVERLAY not in sys.path:
        site.addsitedir(VPTQ_OVERLAY)       # appends overlay + processes its .pth (-> VPTQ_SRC)
    if VPTQ_SRC not in sys.path:
        sys.path.append(VPTQ_SRC)
    import vptq
    import vptq.layer_quantizer as lq
    import vptq.quantizer as qz
    import vptq.utils.pack as pk
    from vptq.layers.vqlinear import VQuantLinear
    assert os.path.realpath(vptq.__file__).startswith(os.path.realpath(VPTQ_SRC)), vptq.__file__
    _UP.update(vptq=vptq, layer_quantizer=lq.layer_quantizer,
               QuantizationArguments=qz.QuantizationArguments,
               convert_idx_dtype=pk.convert_idx_dtype, VQuantLinear=VQuantLinear,
               quantizer_mod=qz, vptq_mod=sys.modules["vptq.vptq"])
    _apply_patches()
    return _UP


# ---------------------------------------------------------------------------
# Optional upstream patches (OFF by default).  Each is a small, documented
# monkeypatch; the upstream files on disk are never edited.
# ---------------------------------------------------------------------------
def _patch_norm_l2mean(up):
    """P1 norm_l2mean: NPVectorQuantizer.init_norm -> the authors' commented-out variant.

    Released init_norm (quantizer.py L159-163) uses per-column min/(max-min).  The commented
    block in vptq.py fast_vector_quant (L131-134) reads
        weight_scale = torch.linalg.norm(weight, dim=norm_dim)
        weight_bias  = torch.mean(weight, dim=norm_dim)
    and the authors' published checkpoints (VPTQ-community/Llama-2-13b-hf-v6-k4096-0-woft)
    carry weight_scale == ||W_:,j||_2 (<=1.8% rel) and weight_bias ~= column mean, not
    min/max-min.  This patch re-enables exactly those two commented lines."""
    NPV = up["quantizer_mod"].NPVectorQuantizer

    def init_norm(self, weight):
        self.weight_scale = torch.linalg.norm(weight, dim=self.norm_dim)
        self.weight_bias = torch.mean(weight, dim=self.norm_dim)
        if self.debug:
            self.logger.info(f'enabling norm dim {self.norm_dim} (P1 l2/mean), '
                             f'layer_name:{self.layer_name}, scale:{self.weight_scale.shape}')
    NPV.init_norm = init_norm


PATCHES = {"norm_l2mean": _patch_norm_l2mean}


def _apply_patches():
    names = [p for p in os.environ.get("CRB_VPTQ_PATCHES", "").split(",") if p]
    for n in names:
        if n not in PATCHES:
            raise SystemExit(f"unknown CRB_VPTQ_PATCHES entry {n!r}; known: {sorted(PATCHES)}")
        PATCHES[n](_UP)
        print(f"VPTQ PATCH applied: {n}", flush=True)


# ---------------------------------------------------------------------------
# Architecture maps: which Linear's input Hessian each upstream file name uses.
# Upstream llama/qwen/mistral use q,k,v->qkv o->o gate,up->up down->down;
# upstream phi.py uses qkv_proj->qkv, gate_up_proj->up.
# ---------------------------------------------------------------------------
NAME2HESSIAN = {
    "llama": {"self_attn.q_proj": "qkv", "self_attn.k_proj": "qkv", "self_attn.v_proj": "qkv",
              "self_attn.o_proj": "o", "mlp.gate_proj": "up", "mlp.up_proj": "up",
              "mlp.down_proj": "down"},
    "phi3": {"self_attn.qkv_proj": "qkv", "self_attn.o_proj": "o",
             "mlp.gate_up_proj": "up", "mlp.down_proj": "down"},
}
NAME2HESSIAN["qwen"] = NAME2HESSIAN["llama"]
NAME2HESSIAN["gemma3"] = NAME2HESSIAN["llama"]
HOOK_REP = {  # representative Linear whose input == the shared Hessian input
    "llama": {"qkv": "self_attn.q_proj", "o": "self_attn.o_proj",
              "up": "mlp.up_proj", "down": "mlp.down_proj"},
    "phi3": {"qkv": "self_attn.qkv_proj", "o": "self_attn.o_proj",
             "up": "mlp.gate_up_proj", "down": "mlp.down_proj"},
}
HOOK_REP["qwen"] = HOOK_REP["llama"]
HOOK_REP["gemma3"] = HOOK_REP["llama"]


# --- from VPTQ/hessian_collector/hessian_collector.py (H_hook verbatim; H_hook_fp32gemm added) --
def register_H_hook(module, device):
    n = module.in_features
    H = torch.zeros(n, n, dtype=torch.float64, device=device)
    mu = torch.zeros(n, dtype=torch.float64, device=device)
    ct = 0

    def H_hook(module, x):
        nonlocal H, mu, ct, n
        x = x[0].reshape(-1, n).to(torch.float64)
        mu.add_(x.sum(dim=0))
        H.addmm_(x.T, x)
        ct += len(x)

    def H_hook_fp32gemm(module, x):
        # CRB adaptation (default): per-forward x^T x in fp32 (TF32 off), accumulated in fp64.
        # Same Hessian up to fp32 GEMM rounding (verified rel. Frobenius err ~1e-7..1e-6 vs the
        # fp64 path, see check_hessian_collector.py --fp64ref); the fp64 GEMM runs at 1/64 rate on
        # the RTX PRO 6000 (Blackwell) and made collection ~600 s/layer.  CRB_VPTQ_HESS_FP64=1
        # restores the verbatim upstream fp64 hook.
        nonlocal H, mu, ct, n
        assert not torch.backends.cuda.matmul.allow_tf32
        x = x[0].reshape(-1, n).to(torch.float32)
        mu.add_(x.sum(dim=0, dtype=torch.float64))
        H.add_((x.T @ x).to(torch.float64))
        ct += len(x)

    use_fp64 = os.environ.get("CRB_VPTQ_HESS_FP64") == "1"
    hook = module.register_forward_pre_hook(H_hook if use_fp64 else H_hook_fp32gemm)

    def done():
        nonlocal H, mu, ct, hook
        hook.remove()
        return H.cpu(), mu.cpu(), ct

    return done


def sym_to_flat(A):
    N = A.shape[-1]
    idxs = torch.tril_indices(N, N, device=A.device)
    return A[idxs.unbind()]
# ---------------------------------------------------------------------------


def _get_module(root, dotted):
    m = root
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


@torch.no_grad()
def collect_hessians(model, trainloader, dev, out_dir, model_type):
    """FP-model input Hessians per block, QuIP#/VPTQ file format (one pass, block by block)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_tesseraq import get_blocks_and_kwargs
    os.makedirs(out_dir, exist_ok=True)
    nsamples, seqlen = len(trainloader), trainloader[0][0].shape[1]
    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers, inps, kw = get_blocks_and_kwargs(model, dev, trainloader, nsamples, seqlen)
    reps = HOOK_REP[model_type]
    t0 = time.time()
    for li in range(len(layers)):
        layer = layers[li].to(dev)
        dones = {k: register_H_hook(_get_module(layer, n), dev) for k, n in reps.items()}
        for j in range(nsamples):
            out = layer(inps[j:j + 1], **kw)
            inps[j:j + 1] = out[0] if isinstance(out, (tuple, list)) else out
        for key, done in dones.items():
            H, mu, ct = done()
            # accumulate() from hessian_collector.py (single-process form)
            mu.div_(ct)
            H.div_(ct)
            H.addmm_(-mu.unsqueeze(-1), mu.unsqueeze(0))
            torch.save({"flatH": sym_to_flat(H.to(torch.float32)), "mu": mu.to(torch.float32),
                        "n": H.shape[0], "ct": ct}, os.path.join(out_dir, f"{li}_{key}.pt"))
        layers[li] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        print(f"HESSIAN layer {li} done ({time.time() - t0:.0f}s)", flush=True)
    model.config.use_cache = use_cache
    with open(os.path.join(out_dir, "hessian_manifest.json"), "w") as f:
        json.dump({"nsamples": nsamples, "seqlen": seqlen, "n_layers": len(layers),
                   "model_type": model_type, "source": "crb datautils trainloader",
                   "format": "QuIP#/VPTQ flatH,mu,n,ct (covariance; load_hessian adds mu mu^T)"},
                  f, indent=2)
    del inps
    torch.cuda.empty_cache()


def make_inv_hessians(hess_dir, inv_dir):
    """Run the upstream inverse-Hessian script unmodified (argv-driven, via runpy)."""
    load_upstream()
    os.makedirs(inv_dir, exist_ok=True)
    argv = sys.argv
    sys.argv = [VPTQ_INVH_SCRIPT, "--load_hessian_dir", hess_dir, "--store_inv_hessian_dir", inv_dir]
    try:
        runpy.run_path(VPTQ_INVH_SCRIPT, run_name="__main__")
    finally:
        sys.argv = argv


def _setup_logger(log_path):
    logger = logging.getLogger("vptq_upstream")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger


class _Args:  # the two VPTQArguments fields layer_quantizer reads
    def __init__(self, hessian_path, inv_hessian_path):
        self.hessian_path = hessian_path
        self.inv_hessian_path = inv_hessian_path


def make_quant_args(cfg):
    QA = load_upstream()["QuantizationArguments"]
    return QA(vector_lens=list(cfg["vector_lens"]), num_centroids=list(cfg["num_centroids"]),
              num_res_centroids=list(cfg["num_res_centroids"]), npercent=cfg["npercent"],
              group_num=cfg["group_num"], group_size=-1, kiter=cfg.get("kiter", 100),
              ktol=cfg.get("ktol", 1e-5), kmeans_mode="hessian",
              enable_norm=cfg.get("enable_norm", True), norm_dim=0,
              enable_perm=cfg.get("enable_perm", True))


def quantize_model(model, model_type, hess_dir, inv_dir, cfg, dev, log_path, layer_ids=None):
    """Upstream layer_quantizer on every decoder layer (layers are independent in VPTQ)."""
    up = load_upstream()
    qa = make_quant_args(cfg)
    logger = _setup_logger(log_path)
    logger.info(f"quant_args: {qa}")
    args = _Args(hess_dir, inv_dir)
    layers = model.model.layers
    dtype = next(iter(model.parameters())).dtype
    qargs_all = {}
    t0 = time.time()
    for li in (layer_ids if layer_ids is not None else range(len(layers))):
        layer, qargs = up["layer_quantizer"](args, qa, layers[li], li, logger, dev, dtype,
                                             name2hessian=NAME2HESSIAN[model_type])
        # Upstream get_quantized_{llama,qwen,phi}() rebuild the model from the layer state
        # dicts and cast every non-integer tensor to the model dtype (cuml returns fp32
        # centroids; norm scale/bias are fp32).  Mirror that cast here.
        for m in layer.modules():
            if isinstance(m, up["VQuantLinear"]):
                for pn, prm in m.named_parameters():
                    if prm.dtype.is_floating_point and prm.dtype != dtype:
                        prm.data = prm.data.to(dtype)
        layers[li] = layer.cpu()
        qargs_all[li] = qargs
        torch.cuda.empty_cache()
        print(f"VPTQ layer {li} quantized ({time.time() - t0:.0f}s)", flush=True)
    return qargs_all


def vq_modules(model):
    VQ = load_upstream()["VQuantLinear"]
    return {n: m for n, m in model.named_modules() if isinstance(m, VQ)}


@torch.no_grad()
def pack(model, dev):
    """Upstream packing (convert_idx_dtype): bit-packed int32 indices, int16 perm."""
    up = load_upstream()
    up["convert_idx_dtype"](model, torch.uint16, torch.uint16, torch.int16)
    for m in vq_modules(model).values():
        m.cpu()
    return model


@torch.no_grad()
def dequant_all(model, dev):
    """{name: dense weight (model dtype)} via upstream VQuantLinear.dequant()."""
    out = {}
    for n, m in vq_modules(model).items():
        m.to(dev)
        out[n] = m.dequant().detach().cpu().contiguous()
        m.cpu()
    return out


def densify(model, dense):
    """Replace each VQuantLinear by an nn.Linear holding its dequantized weight.

    VQuantLinear.forward == F.linear(x, dequant(), bias) (the fused CUDA kernels are not
    built), so this is forward-identical and lets every CRB eval path run unchanged."""
    VQ = load_upstream()["VQuantLinear"]
    for name, w in dense.items():
        parent = _get_module(model, name.rsplit(".", 1)[0])
        child = name.rsplit(".", 1)[1]
        vq = getattr(parent, child)
        assert isinstance(vq, VQ), name
        lin = nn.Linear(vq.in_features, vq.out_features, bias=vq.bias is not None,
                        device="meta")
        assert w.dtype == vq.centroids.weight.dtype, (name, w.dtype)
        lin.weight = nn.Parameter(w, requires_grad=False)
        if vq.bias is not None:
            lin.bias = nn.Parameter(vq.bias.data.clone(), requires_grad=False)
        setattr(parent, child, lin)


def save_packed(model, out_dir, manifest):
    """Packed VQ checkpoint: per-layer state of every VQuantLinear + init args."""
    os.makedirs(out_dir, exist_ok=True)
    from safetensors.torch import save_file
    vqs = vq_modules(model)
    tensors, cfgs = {}, {}
    for n, m in vqs.items():
        cfgs[n] = {k: v for k, v in m.init_args.items()}
        cfgs[n]["is_indice_packed"] = bool(m.is_indice_packed)
        for pn, p in m.state_dict().items():
            tensors[f"{n}.{pn}"] = p.detach().cpu().contiguous()
    save_file(tensors, os.path.join(out_dir, "vptq_packed.safetensors"))
    with open(os.path.join(out_dir, "vptq_layer_configs.json"), "w") as f:
        json.dump(cfgs, f)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def save_dense_wq(dense, out_dir):
    """Per-sublayer dense dequantized weights (<layer>.wq.safetensors, doml_dumps layout)."""
    from safetensors.torch import save_file
    for n, w in dense.items():
        save_file({"wq": w}, os.path.join(out_dir, f"{n}.wq.safetensors"))


@torch.no_grad()
def restore_packed(model, ckpt_dir):
    """Rebuild upstream VQuantLinear modules from a packed checkpoint (in place)."""
    VQ = load_upstream()["VQuantLinear"]
    from safetensors import safe_open
    with open(os.path.join(ckpt_dir, "vptq_layer_configs.json")) as f:
        cfgs = json.load(f)
    dtype = next(iter(model.parameters())).dtype
    with safe_open(os.path.join(ckpt_dir, "vptq_packed.safetensors"), "pt", device="cpu") as f:
        keys = list(f.keys())
        for n, c in cfgs.items():
            parent = _get_module(model, n.rsplit(".", 1)[0])
            child = n.rsplit(".", 1)[1]
            old = getattr(parent, child)
            assert isinstance(old, nn.Linear) and old.in_features == c["in_features"], n
            m = VQ(**c, dtype=dtype)
            sd = {k[len(n) + 1:]: f.get_tensor(k) for k in keys if k.startswith(n + ".")}
            if "res_indices" not in sd:
                m.res_indices = None          # packed: residual indices live inside .indices
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not missing and not unexpected, (n, missing, unexpected)
            setattr(parent, child, m)
    return len(cfgs)


# ---------------------------------------------------------------------------
# Honest bpw accounting
# ---------------------------------------------------------------------------
STREAMS = ("indices(main+res, packed)", "outlier_indices", "centroids", "res_centroids",
           "outlier_centroids", "weight_scale", "weight_bias", "perm", "bias")


def vptq_bpw_report(model, verbose=True):
    """bpw = (all bits stored by the packed VQuantLinear modules) / (#weights they replace).

    Every stored tensor counts at its stored dtype (packed int32 index words incl. their
    pad bits, fp16/bf16 codebooks incl. residual + outlier codebooks, fp16/bf16 per-column
    norm scale & bias, int16 column permutation, Linear bias).  Codebooks are amortized over
    the layer's own weights because they are stored per layer.  Unquantized tensors
    (embeddings, lm_head, norms) are excluded, as for DOML/TQ.
    """
    vqs = vq_modules(model)
    assert vqs, "no VQuantLinear modules"
    bits = {s: 0 for s in STREAMS}
    nw = 0
    seen = set()
    for n, m in vqs.items():
        assert m.is_indice_packed, f"{n}: report must be taken on the packed model"
        nw += m.in_features * m.out_features
        for pn, p in list(m.named_parameters(recurse=True)) + list(m.named_buffers(recurse=True)):
            key = f"{n}.{pn}"
            if key in seen:
                continue
            seen.add(key)
            b = p.numel() * p.element_size() * 8
            if pn == "indices":
                bits["indices(main+res, packed)"] += b
            elif pn == "outlier_indices":
                bits["outlier_indices"] += b
            elif pn == "centroids.weight":
                bits["centroids"] += b
            elif pn == "res_centroids.weight":
                bits["res_centroids"] += b
            elif pn == "outlier_centroids.weight":
                bits["outlier_centroids"] += b
            elif pn in ("weight_scale", "weight_bias", "perm", "bias"):
                bits[pn] += b
            else:
                raise RuntimeError(f"unaccounted stored tensor {key} {tuple(p.shape)}")
    total = sum(bits.values())
    rep = {"n_weights": nw, "n_linears": len(vqs),
           "streams_bpw": {k: v / nw for k, v in bits.items()},
           "bpw": total / nw}
    if verbose:
        print(f"VPTQ-BPW: {len(vqs)} quantized linears, {nw} weights", flush=True)
        for k in STREAMS:
            print(f"VPTQ-BPW   {k:28s} {bits[k] / nw:.5f}", flush=True)
        print(f"VPTQ-BPW   {'TOTAL':28s} {total / nw:.5f}", flush=True)
    return rep


def analytic_bpw(shapes, cfg, dtype_bits=16):
    """Same accounting from shapes only (no model) - used to pick a config by bpw alone.

    shapes: list of (out_features, in_features).  Mirrors the packed layout produced by
    upstream VQuantLinear/convert_idx_dtype (see vptq_bpw_report)."""
    v0, v = cfg["vector_lens"]
    k0, k1 = cfg["num_centroids"]
    _, k2 = cfg["num_res_centroids"]
    G = cfg["group_num"]
    npct = cfg["npercent"]
    tot, nw = 0, 0
    for out_f, in_f in shapes:
        nw += out_f * in_f
        o = int(math.ceil(npct / 100 * in_f))
        rem = in_f - o
        pad = rem % G
        o = o + pad if pad else o
        gs = (in_f - o) // G
        n_idx = (out_f + (-out_f) % v) // v
        ib = int(math.log2(k1)) + (int(math.log2(k2)) if k2 > 0 else 0)
        tot += G * n_idx * math.ceil(gs * ib / 32) * 32
        tot += G * k1 * v * dtype_bits + (G * k2 * v * dtype_bits if k2 > 0 else 0)
        if v0 > 1 and k0 > 0:
            tot += k0 * v0 * dtype_bits
            tot += ((out_f + (-out_f) % v0) // v0) * o * 16          # int16 outlier indices
        if cfg.get("enable_norm", True):
            tot += 2 * in_f * dtype_bits
        if cfg.get("enable_perm", True):
            tot += in_f * 16
    return tot / nw
