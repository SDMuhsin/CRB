"""
TesseraQ: Ultra Low-Bit LLM Post-Training Quantization with Block Reconstruction
ICLR 2025 - Standalone implementation for apples-to-apples comparison with DOML

Based on: https://github.com/Intelligent-Computing-Lab-Panda/TesseraQ
Paper: https://arxiv.org/abs/2410.19103
Reference impl: /tmp/tesseraq_source/llmc/compression/quantization/{tesseraq,awq}.py

Core algorithm (matches paper's `load_transform: True` W2g128 config):
  1. AWQ per-channel activation-weighted scale init (20-point grid search per
     subset, v2 transform: scales = x_max.pow(ratio)).
  2. Asymmetric uniform 2-bit quantization with per-group scales (group_size=128).
  3. Auto weight clipping for improved quantization ranges.
  4. Progressive adaptive rounding via block reconstruction optimization
     (20 thresholds × 250 iterations; optimizer: Adam + grad-norm clipping;
     forward pass under bfloat16 autocast).
  5. Dequantization scale optimization.

Switches:
  --use_awq_init (default: True)   AWQ pre-scaling before TesseraQ (paper-faithful).
  --no_awq_init                    Run PAR-only (legacy behaviour, for ablation).

Usage:
    source env/bin/activate
    python3 -u src/run_tesseraq.py Qwen/Qwen3-0.6B wikitext2 --device cuda:0 --seed 0
    python3 -u src/run_tesseraq.py meta-llama/Llama-3.2-1B wikitext2 --device cuda:0 --seed 0
    python3 -u src/run_tesseraq.py facebook/opt-1.3b wikitext2 --device cuda:0 --seed 0
"""

import argparse
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datautils import get_tokenizer, set_seed


# =====================================================================
# Quantization Primitives (from LLMC IntegerQuantizer)
# =====================================================================

class UniformQuantizer:
    """Asymmetric uniform integer quantizer with per-group granularity.

    Matches LLMC's IntegerQuantizer: bit=2, symmetric=False,
    granularity=per_group, group_size=128, calib_algo=minmax.
    """

    def __init__(self, bit=2, group_size=128, symmetric=False):
        self.bit = bit
        self.group_size = group_size
        self.symmetric = symmetric
        if symmetric:
            self.qmin = -(2 ** (bit - 1))
            self.qmax = 2 ** (bit - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** bit - 1

    def reshape_to_groups(self, tensor):
        """Reshape (out, in) → (out * in/gs, gs) for per-group quantization."""
        if self.group_size <= 0 or tensor.shape[-1] <= self.group_size:
            return tensor
        if tensor.shape[-1] % self.group_size != 0:
            raise ValueError(
                f"Dimension {tensor.shape[-1]} not divisible by "
                f"group_size {self.group_size}"
            )
        return tensor.reshape(-1, self.group_size)

    def restore_shape(self, tensor, orig_shape):
        if tensor.shape == orig_shape:
            return tensor
        return tensor.reshape(orig_shape)

    def compute_qparams(self, weight):
        """Compute scales and zero-points using minmax calibration."""
        w = self.reshape_to_groups(weight)
        if self.symmetric:
            abs_max = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
            scales = abs_max / self.qmax
            zeros = torch.zeros(1, device=w.device, dtype=w.dtype)
        else:
            max_val = w.amax(dim=-1, keepdim=True)
            min_val = w.amin(dim=-1, keepdim=True)
            scales = (max_val - min_val).clamp(min=1e-5) / (self.qmax - self.qmin)
            zeros = torch.round(
                self.qmin - min_val / scales
            ).clamp(self.qmin, self.qmax)
        return scales, zeros

    def fake_quant(self, weight, scales, zeros):
        """Standard round-to-nearest fake quantization."""
        orig_shape = weight.shape
        w = self.reshape_to_groups(weight)
        q = torch.clamp(torch.round(w / scales) + zeros, self.qmin, self.qmax)
        dq = (q - zeros) * scales
        return self.restore_shape(dq, orig_shape)

    def fake_quant_with_rounding(self, weight, scales, zeros, rounding,
                                  output_scale_factor=None):
        """Fake quantize with learned rounding directions.

        Args:
            weight: float32 weight tensor (plain, not tracked by autograd)
            scales: per-group scales (detached)
            zeros: per-group zeros (detached)
            rounding: continuous values in (0, 1) from RectifiedSigmoid
                      (HAS requires_grad=True during optimization)
            output_scale_factor: multiplicative correction for dequant scales
                                 (HAS requires_grad=True during optimization)
        """
        orig_shape = weight.shape
        w = self.reshape_to_groups(weight)

        # floor + learned_rounding replaces round
        q = torch.clamp(
            torch.floor(w / scales) + rounding + zeros,
            self.qmin, self.qmax
        )

        if output_scale_factor is not None:
            dq = (q - zeros) * (scales * output_scale_factor)
        else:
            dq = (q - zeros) * scales

        return self.restore_shape(dq, orig_shape)


# =====================================================================
# Rectified Sigmoid (from LLMC module_utils)
# =====================================================================

class RectifiedSigmoid(nn.Module):
    """Maps R → (0, 1) with slight overshoot for progressive rounding."""

    def __init__(self, gamma=-0.1, zeta=1.1):
        super().__init__()
        self.gamma = gamma
        self.zeta = zeta

    def forward(self, x):
        return torch.clamp(
            torch.sigmoid(x) * (self.zeta - self.gamma) + self.gamma, 0, 1
        )

    def inverse(self, y):
        """Inverse: given y in (0,1), return x such that forward(x) ≈ y.
        Note: gamma=-0.1, zeta=1.1 ensure the log argument is well-behaved
        for y in [0, 1], so no extra clamping needed (matches LLMC)."""
        return -torch.log((self.zeta - self.gamma) / (y - self.gamma) - 1)


# =====================================================================
# Auto Weight Clipping (simplified from LLMC auto_clip_layer)
# =====================================================================

@torch.no_grad()
def auto_clip_layer(weight, quantizer, n_grid=20, max_shrink=0.5):
    """Find optimal per-group clipping range to minimize quantization MSE.

    NOTE: This is a weight-only simplification of LLMC's auto_clip_layer.
    The LLMC version minimizes ||X @ (W_clip_quant - W)||^2 (activation-weighted),
    which requires captured activation features and distributed reduce.
    This version minimizes ||W_clip_quant - W||^2 (weight-only), which is simpler
    but may produce slightly worse clipping ranges. For a pure method comparison
    this is acceptable since DOML also doesn't use activation-weighted preprocessing.
    """
    gs = quantizer.group_size
    if gs <= 0 or weight.shape[1] <= gs:
        gs = weight.shape[1]

    w = weight.reshape(weight.shape[0], 1, -1, gs)  # (oc, 1, n_groups, gs)
    oc_batch = 256 if weight.shape[0] % 256 == 0 else 64
    if weight.shape[0] % oc_batch != 0:
        oc_batch = weight.shape[0]  # process all at once for odd sizes

    best_max_all = []
    best_min_all = []

    for i_b in range(w.shape[0] // oc_batch):
        wb = w[i_b * oc_batch:(i_b + 1) * oc_batch]
        org_max = wb.amax(dim=-1, keepdim=True)
        org_min = wb.amin(dim=-1, keepdim=True)

        best_max = org_max.clone()
        best_min = org_min.clone()
        min_errs = torch.ones_like(org_max) * 1e9

        for i_s in range(int(max_shrink * n_grid)):
            p = 1 - i_s / n_grid
            cur_max = p * org_max
            cur_min = p * org_min

            clipped = wb.clamp(cur_min, cur_max)
            clipped_flat = clipped.reshape(-1, gs)

            scales = (cur_max - cur_min).clamp(min=1e-5).reshape(-1, 1) / (
                quantizer.qmax - quantizer.qmin
            )
            zeros = torch.round(
                quantizer.qmin - cur_min.reshape(-1, 1) / scales
            ).clamp(quantizer.qmin, quantizer.qmax)

            q = torch.clamp(
                torch.round(clipped_flat / scales) + zeros,
                quantizer.qmin, quantizer.qmax,
            )
            dq = ((q - zeros) * scales).reshape(wb.shape)
            err = (dq - wb).pow(2).sum(dim=-1, keepdim=True)

            better = err < min_errs
            if better.any():
                min_errs[better] = err[better]
                best_max[better] = cur_max.expand_as(best_max)[better]
                best_min[better] = cur_min.expand_as(best_min)[better]

        best_max_all.append(best_max)
        best_min_all.append(best_min)

    best_max = torch.cat(best_max_all, dim=0)
    best_min = torch.cat(best_min_all, dim=0)
    return best_max, best_min


@torch.no_grad()
def apply_auto_clip(block, quantizer, skip_qk=True):
    """Apply auto-clip to all linear layers in a block (weight-only version)."""
    for name, module in block.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if skip_qk and any(k in name for k in ['q_proj', 'k_proj', 'query', 'key']):
            continue
        if skip_qk and name.endswith('qkv_proj'):
            # Phi-3 fused q|k|v: llama-equivalent = clip only the v rows.
            _apply_auto_clip_phi3_qkv(block, name, module, quantizer)
            continue
        gs = quantizer.group_size
        if module.weight.shape[1] % gs != 0:
            print(f"  Skip auto-clip for {name}: dim {module.weight.shape[1]} "
                  f"not divisible by group_size {gs}")
            continue
        best_max, best_min = auto_clip_layer(module.weight.data, quantizer)
        org_shape = module.weight.shape
        if gs <= 0 or module.weight.shape[1] <= gs:
            gs_eff = module.weight.shape[1]
        else:
            gs_eff = gs
        w = module.weight.data.reshape(org_shape[0], 1, -1, gs_eff)
        w.clamp_(best_min, best_max)
        module.weight.data = w.reshape(org_shape)
        print(f"  Auto-clip: {name}")


@torch.no_grad()
def _apply_auto_clip_phi3_qkv(block, name, module, quantizer):
    """Phi-3 fused qkv_proj: auto-clip only the v rows (rows after the
    q and k heads), which is exactly what the llama path does with separate
    q/k/v_proj (q_proj/k_proj skipped). auto_clip_layer is independent per
    (row, group), so the row slice is exact."""
    attn = block.self_attn
    cfg = attn.config
    hd = attn.head_dim
    v_lo = (cfg.num_attention_heads + cfg.num_key_value_heads) * hd
    gs = quantizer.group_size
    W = module.weight.data
    if W.shape[1] % gs != 0:
        print(f"  Skip auto-clip for {name}: dim {W.shape[1]} "
              f"not divisible by group_size {gs}")
        return
    wv = W[v_lo:].contiguous()
    best_max, best_min = auto_clip_layer(wv, quantizer)
    gs_eff = wv.shape[1] if (gs <= 0 or wv.shape[1] <= gs) else gs
    wr = wv.reshape(wv.shape[0], 1, -1, gs_eff)
    wr.clamp_(best_min, best_max)
    W[v_lo:] = wr.reshape(wv.shape)
    print(f"  Auto-clip: {name} (v rows {v_lo}:{W.shape[0]} only)")


# =====================================================================
# AWQ Initialization (activation-aware scaling, v2 transform)
# Ports: /tmp/tesseraq_source/llmc/compression/quantization/awq.py
#        /tmp/tesseraq_source/llmc/compression/quantization/base_blockwise_quantization.py
# =====================================================================


def get_awq_subsets(block, model_type):
    """Return AWQ-style subset partitions for a single transformer block.

    Each subset is a list of sibling linears fed by a single `prev_op`
    (either a LayerNorm/RMSNorm or a previous Linear). `inspect_module` is
    forwarded during grid search to compute reconstruction loss.
    """
    if model_type in ('llama', 'qwen'):
        subsets = [
            {
                'layers': {
                    'self_attn.q_proj': block.self_attn.q_proj,
                    'self_attn.k_proj': block.self_attn.k_proj,
                    'self_attn.v_proj': block.self_attn.v_proj,
                },
                'prev_op': block.input_layernorm,
                'input_layer': 'self_attn.q_proj',
                'inspect_module': block.self_attn,
                'has_kwargs': True,
            },
            {
                'layers': {'self_attn.o_proj': block.self_attn.o_proj},
                'prev_op': block.self_attn.v_proj,
                'input_layer': 'self_attn.o_proj',
                'inspect_module': block.self_attn.o_proj,
                'has_kwargs': False,
            },
            {
                'layers': {
                    'mlp.gate_proj': block.mlp.gate_proj,
                    'mlp.up_proj': block.mlp.up_proj,
                },
                'prev_op': block.post_attention_layernorm,
                'input_layer': 'mlp.gate_proj',
                'inspect_module': block.mlp,
                'has_kwargs': False,
            },
            {
                'layers': {'mlp.down_proj': block.mlp.down_proj},
                'prev_op': block.mlp.up_proj,
                'input_layer': 'mlp.down_proj',
                'inspect_module': block.mlp.down_proj,
                'has_kwargs': False,
            },
        ]
        return subsets

    if model_type == 'phi3':
        # Phi-3 / Phi-4-mini: fused qkv_proj and gate_up_proj, quantized as
        # single linears. Same four subsets as llama: (norm -> qkv),
        # (v -> o: GQA width mismatch, skipped exactly as llama's v_proj ->
        # o_proj), (norm -> gate_up), (up rows of gate_up -> down).
        inter = block.mlp.down_proj.in_features
        subsets = [
            {
                'layers': {'self_attn.qkv_proj': block.self_attn.qkv_proj},
                'prev_op': block.input_layernorm,
                'input_layer': 'self_attn.qkv_proj',
                'inspect_module': block.self_attn,
                'has_kwargs': True,
            },
            {
                'layers': {'self_attn.o_proj': block.self_attn.o_proj},
                'prev_op': block.self_attn.qkv_proj,
                'input_layer': 'self_attn.o_proj',
                'inspect_module': block.self_attn.o_proj,
                'has_kwargs': False,
            },
            {
                'layers': {'mlp.gate_up_proj': block.mlp.gate_up_proj},
                'prev_op': block.post_attention_layernorm,
                'input_layer': 'mlp.gate_up_proj',
                'inspect_module': block.mlp,
                'has_kwargs': False,
            },
            {
                'layers': {'mlp.down_proj': block.mlp.down_proj},
                'prev_op': _RowSlice(block.mlp.gate_up_proj, inter, 2 * inter),
                'input_layer': 'mlp.down_proj',
                'inspect_module': block.mlp.down_proj,
                'has_kwargs': False,
            },
        ]
        return subsets

    if model_type == 'gemma3':
        # Gemma-3 sandwich norm: input_layernorm -> q/k/v and pre_feedforward_layernorm
        # -> gate/up are the norm-fed subsets (post_attention_layernorm /
        # post_feedforward_layernorm act on sublayer OUTPUTS and feed nothing). v -> o is
        # skipped by the GQA width check exactly as llama; up -> down (GeGLU) is exact.
        # The norm fold is Gemma-specific ((1+w) parameterization), see _awq_apply_scale.
        subsets = [
            {
                'layers': {
                    'self_attn.q_proj': block.self_attn.q_proj,
                    'self_attn.k_proj': block.self_attn.k_proj,
                    'self_attn.v_proj': block.self_attn.v_proj,
                },
                'prev_op': block.input_layernorm,
                'input_layer': 'self_attn.q_proj',
                'inspect_module': block.self_attn,
                'has_kwargs': True,
            },
            {
                'layers': {'self_attn.o_proj': block.self_attn.o_proj},
                'prev_op': block.self_attn.v_proj,
                'input_layer': 'self_attn.o_proj',
                'inspect_module': block.self_attn.o_proj,
                'has_kwargs': False,
            },
            {
                'layers': {
                    'mlp.gate_proj': block.mlp.gate_proj,
                    'mlp.up_proj': block.mlp.up_proj,
                },
                'prev_op': block.pre_feedforward_layernorm,
                'input_layer': 'mlp.gate_proj',
                'inspect_module': block.mlp,
                'has_kwargs': False,
            },
            {
                'layers': {'mlp.down_proj': block.mlp.down_proj},
                'prev_op': block.mlp.up_proj,
                'input_layer': 'mlp.down_proj',
                'inspect_module': block.mlp.down_proj,
                'has_kwargs': False,
            },
        ]
        return subsets

    if model_type == 'olmo2':
        # METHODOLOGICAL DEVIATION from the llama recipe, documented:
        # Olmo2 is a norm-AFTER architecture - post_attention_layernorm /
        # post_feedforward_layernorm are applied to sublayer OUTPUTS, so no
        # LayerNorm/RMSNorm feeds q/k/v_proj or gate/up_proj (those linears
        # read the raw residual stream, which AWQ cannot scale without
        # changing the model function). We therefore keep ONLY the two
        # Linear->Linear subsets (v_proj->o_proj and up_proj->down_proj)
        # and skip the norm-fed qkv and gate/up subsets entirely.
        subsets = [
            {
                'layers': {'self_attn.o_proj': block.self_attn.o_proj},
                'prev_op': block.self_attn.v_proj,
                'input_layer': 'self_attn.o_proj',
                'inspect_module': block.self_attn.o_proj,
                'has_kwargs': False,
            },
            {
                'layers': {'mlp.down_proj': block.mlp.down_proj},
                'prev_op': block.mlp.up_proj,
                'input_layer': 'mlp.down_proj',
                'inspect_module': block.mlp.down_proj,
                'has_kwargs': False,
            },
        ]
        return subsets

    if model_type == 'opt':
        subsets = [
            {
                'layers': {
                    'self_attn.q_proj': block.self_attn.q_proj,
                    'self_attn.k_proj': block.self_attn.k_proj,
                    'self_attn.v_proj': block.self_attn.v_proj,
                },
                'prev_op': block.self_attn_layer_norm,
                'input_layer': 'self_attn.q_proj',
                'inspect_module': block.self_attn,
                'has_kwargs': True,
            },
            {
                'layers': {'self_attn.out_proj': block.self_attn.out_proj},
                'prev_op': block.self_attn.v_proj,
                'input_layer': 'self_attn.out_proj',
                'inspect_module': block.self_attn.out_proj,
                'has_kwargs': False,
            },
            {
                'layers': {'fc1': block.fc1},
                'prev_op': block.final_layer_norm,
                'input_layer': 'fc1',
                'inspect_module': block.fc1,
                'has_kwargs': False,
            },
            {
                'layers': {'fc2': block.fc2},
                'prev_op': block.fc1,
                'input_layer': 'fc2',
                'inspect_module': block.fc2,
                'has_kwargs': False,
            },
        ]
        return subsets

    raise ValueError(f"AWQ subsets not defined for model_type={model_type}")


class _RowSlice:
    """AWQ prev_op = rows [lo, hi) of a fused Linear (Phi-3 gate_up_proj:
    the up half feeds down_proj via up * act(gate), so dividing those rows
    by s and multiplying down_proj's input columns by s is exact - the
    fused analogue of llama's up_proj -> down_proj fold). `weight`/`bias`
    expose the whole Linear so awq_search_and_apply's save/restore works."""
    def __init__(self, lin, lo, hi):
        self.lin, self.lo, self.hi = lin, lo, hi

    @property
    def weight(self):
        return self.lin.weight

    @property
    def bias(self):
        return self.lin.bias


@torch.no_grad()
def _awq_capture_input_feats(block, inps, layer_kwargs, dev, n_calib, layer_names):
    """Run the block forward and capture inputs at every Linear named in
    `layer_names`. Returns {name: list[Tensor(seq, hidden)]}."""
    input_feat = {n: [] for n in layer_names}
    hooks = []
    name_to_module = {n: m for n, m in block.named_modules()
                      if n in layer_names and isinstance(m, nn.Linear)}
    for name, module in name_to_module.items():
        def _make_hook(n):
            def _hook(m, x, y):
                inp = x[0].detach()
                # Store without batch dim for memory; paper caps at 128 samples.
                input_feat[n].append(inp.cpu())
            return _hook
        hooks.append(module.register_forward_hook(_make_hook(name)))

    # AWQ-paper practice caps its calibration at 128 samples; capping the
    # CAPTURE (not TesseraQ training) at 128 bounds host RAM: with 512
    # samples the stored feats for one Qwen3-4B block are ~31 GB and OOM-kill
    # the run (observed 2026-07-23). The 20-point scalar grid search per
    # subset is insensitive to 128-vs-512 calib; the end-to-end repro gate
    # (PPL/ARC vs the April numbers) checks this empirically.
    n_capture = min(n_calib, 128)
    for j in range(n_capture):
        with torch.cuda.amp.autocast():
            _ = block(inps[j].unsqueeze(0).to(dev), **layer_kwargs)

    for h in hooks:
        h.remove()
    return input_feat


@torch.no_grad()
def _awq_weight_scale(layers):
    """Per-input-channel weight-scale aggregate across sibling layers.
    Returns Tensor(in_features,)."""
    weights = torch.cat([m.weight.detach() for m in layers], dim=0)  # (sum_out, in)
    abs_w = weights.abs()
    # Normalize each row (output channel) by its row-max, then average over rows.
    row_max = abs_w.amax(dim=1, keepdim=True).clamp(min=1e-8)
    return (abs_w / row_max).mean(dim=0)


@torch.no_grad()
def _awq_apply_scale(scales, prev_op, layers):
    """Apply AWQ scale: divide prev_op outputs, multiply layer input channels.
    Paper-faithful for two prev_op kinds:
      - LayerNorm / RMSNorm (weight and optional bias divided by s)
      - nn.Linear with out_features == layers[0].in_features (row-wise fc/fc)

    Skips (and returns False) if the fc/fc assertion fails (common for GQA
    where v_proj.out_features != o_proj.in_features due to KV head sharing).
    """
    scales_1d = scales.detach().view(-1).to(prev_op.weight.device).to(prev_op.weight.dtype)
    if isinstance(prev_op, _RowSlice):
        fc2 = layers[0]
        if prev_op.hi - prev_op.lo != fc2.in_features:
            return False
        prev_op.lin.weight.data[prev_op.lo:prev_op.hi].div_(scales_1d.view(-1, 1))
        if prev_op.lin.bias is not None:
            prev_op.lin.bias.data[prev_op.lo:prev_op.hi].div_(scales_1d)
        fc2.weight.data.mul_(scales_1d.view(1, -1).to(fc2.weight.device).to(fc2.weight.dtype))
        return True
    if prev_op.__class__.__name__ == 'Gemma3RMSNorm':
        # Gemma RMSNorm computes norm(x) * (1 + w): dividing the output by s means
        # (1 + w') = (1 + w) / s  ->  w' = (1 + w) / s - 1 (fp32, then cast back).
        w32 = prev_op.weight.data.float()
        prev_op.weight.data.copy_(((1.0 + w32) / scales_1d.float() - 1.0)
                                  .to(prev_op.weight.dtype))
        for fc in layers:
            fc.weight.data.mul_(scales_1d.view(1, -1).to(fc.weight.device).to(fc.weight.dtype))
        return True
    is_ln = isinstance(prev_op, (nn.LayerNorm,)) or prev_op.__class__.__name__.endswith(('RMSNorm', 'LayerNorm'))

    if is_ln:
        prev_op.weight.data.div_(scales_1d)
        if hasattr(prev_op, 'bias') and prev_op.bias is not None:
            prev_op.bias.data.div_(scales_1d)
        for fc in layers:
            fc.weight.data.mul_(scales_1d.view(1, -1).to(fc.weight.device).to(fc.weight.dtype))
        return True

    if isinstance(prev_op, nn.Linear):
        fc2 = layers[0]
        if prev_op.out_features != fc2.in_features:
            # GQA v_proj→o_proj or similar; cannot apply a single scale.
            return False
        prev_op.weight.data.div_(scales_1d.view(-1, 1).to(prev_op.weight.device).to(prev_op.weight.dtype))
        if hasattr(prev_op, 'bias') and prev_op.bias is not None:
            prev_op.bias.data.div_(scales_1d)
        fc2.weight.data.mul_(scales_1d.view(1, -1).to(fc2.weight.device).to(fc2.weight.dtype))
        return True

    # Unknown prev_op kind: skip rather than crash.
    return False


@torch.no_grad()
def awq_search_and_apply(block, subsets, input_feat, quantizer, layer_kwargs,
                         dev, n_grid=20):
    """For each subset, grid-search per-channel scale and apply it in place.

    Scale = x_max.pow(ratio) with ratio in [0, 1]; v2 transform (matches paper).
    Selection: scale minimising ||inspect_module(x_orig) - inspect_module_q(x/s)||^2,
    where `inspect_module_q` uses fake-quantized layer weights.

    Samples are processed one at a time through `inspect_module` (like LLMC's
    search_scale_subset). Forwarding the full (n_calib, seqlen, hidden) batch
    through self_attn blows the O(bsz * heads * seqlen^2) attention memory for
    bsz=128 seqlen=2048 (~68 GB), so we iterate and accumulate loss.
    """
    def _fwd(mod, xt):
        with torch.cuda.amp.autocast():
            out = mod(xt, **layer_kwargs) if has_kwargs else mod(xt)
        if isinstance(out, tuple):
            out = out[0]
        return out.float()

    for idx, subset in enumerate(subsets):
        layers_dict = subset['layers']
        layers = list(layers_dict.values())
        prev_op = subset['prev_op']
        input_name = subset['input_layer']
        inspect_module = subset['inspect_module']
        has_kwargs = subset['has_kwargs']

        input_chunks = input_feat[input_name]
        if len(input_chunks) == 0:
            print(f"    AWQ subset {idx}: no captured input, skipping")
            continue

        # Per-channel activation scale (mean |x| across all tokens of all samples).
        n_tokens_total = 0
        x_abs_sum = None
        for chunk in input_chunks:
            c = chunk.to(dev)
            if c.dim() == 3:
                c_flat = c.view(-1, c.shape[-1])
            elif c.dim() == 2:
                c_flat = c
            else:
                c_flat = c.reshape(-1, c.shape[-1])
            abs_sum = c_flat.abs().float().sum(dim=0)
            x_abs_sum = abs_sum if x_abs_sum is None else x_abs_sum + abs_sum
            n_tokens_total += c_flat.shape[0]
            del c, c_flat
        x_max = (x_abs_sum / max(n_tokens_total, 1)).clamp(min=1e-4)

        # Save originals so we can restore after each grid point.
        saved_prev_w = prev_op.weight.data.clone()
        saved_prev_b = prev_op.bias.data.clone() if (hasattr(prev_op, 'bias') and prev_op.bias is not None) else None
        saved_layer_w = [m.weight.data.clone() for m in layers]

        # Original output per-sample (compute once, store on CPU to save VRAM).
        org_outs_cpu = []
        for chunk in input_chunks:
            c = chunk.to(dev)
            c_in = c if c.dim() == 3 else c.unsqueeze(0)
            out = _fwd(inspect_module, c_in)
            org_outs_cpu.append(out.detach().cpu())
            del c, c_in, out
        torch.cuda.empty_cache()

        best_err = float('inf')
        best_scales = None
        grid_broken = False
        for n in range(n_grid):
            ratio = n / n_grid
            scales = x_max.pow(ratio).clamp(min=1e-4)
            scales = scales / (scales.max() * scales.min()).sqrt()
            scales_t = scales.to(prev_op.weight.dtype)

            applied = _awq_apply_scale(scales_t, prev_op, layers)
            if not applied:
                grid_broken = True
                break

            # Fake-quantize layers' weights (trial).
            qweights_before = [m.weight.data.clone() for m in layers]
            for fc in layers:
                fc_scales, fc_zeros = quantizer.compute_qparams(fc.weight.data.float())
                q = quantizer.fake_quant(fc.weight.data.float(), fc_scales, fc_zeros)
                fc.weight.data.copy_(q.to(fc.weight.dtype))

            # Per-sample forward with scaled input; accumulate MSE.
            err_sum = 0.0
            err_count = 0
            scale_dev = scales.to(dev).float()
            for i, chunk in enumerate(input_chunks):
                c = chunk.to(dev)
                c_in = c if c.dim() == 3 else c.unsqueeze(0)
                c_scaled = (c_in.float() / scale_dev.view(1, 1, -1)).to(c_in.dtype)
                new_out = _fwd(inspect_module, c_scaled)
                tgt = org_outs_cpu[i].to(dev)
                err_sum += (new_out - tgt).pow(2).mean().item() * new_out.numel()
                err_count += new_out.numel()
                del c, c_in, c_scaled, new_out, tgt
            err = err_sum / max(err_count, 1)

            # Restore.
            for m, saved_w in zip(layers, qweights_before):
                m.weight.data.copy_(saved_w)
            prev_op.weight.data.copy_(saved_prev_w)
            if saved_prev_b is not None:
                prev_op.bias.data.copy_(saved_prev_b)
            for m, saved_w in zip(layers, saved_layer_w):
                m.weight.data.copy_(saved_w)

            if err < best_err:
                best_err = err
                best_scales = scales.clone()

        del org_outs_cpu
        torch.cuda.empty_cache()

        if grid_broken or best_scales is None:
            continue

        # Apply best scale permanently; divide captured inputs for downstream use.
        _awq_apply_scale(best_scales.to(prev_op.weight.dtype), prev_op, layers)
        for name in layers_dict:
            if name in input_feat:
                divisor_shape = (1, 1, -1)
                divisor_cpu = best_scales.view(*divisor_shape).cpu()
                input_feat[name] = [(inp.float() / divisor_cpu).to(inp.dtype)
                                    for inp in input_feat[name]]

        del saved_prev_w, saved_layer_w
        if saved_prev_b is not None:
            del saved_prev_b
        torch.cuda.empty_cache()


# =====================================================================
# Model Architecture Helpers
# =====================================================================

def detect_model_type(model):
    class_name = model.__class__.__name__.lower()
    if 'opt' in class_name:
        return 'opt'
    elif 'llama' in class_name:
        return 'llama'
    elif 'olmo2' in class_name:
        return 'olmo2'
    elif 'qwen' in class_name:
        return 'qwen'
    elif 'phi3' in class_name:
        return 'phi3'
    elif 'gemma3' in class_name:
        return 'gemma3'
    elif 'granite' in class_name:
        # Granite blocks expose the same module layout as llama
        # (input_layernorm -> q/k/v, post_attention_layernorm -> gate/up);
        # the granite-specific scalar multipliers live inside forward.
        return 'llama'
    raise ValueError(f"Unknown model class: {model.__class__.__name__}")


def get_blocks_and_kwargs(model, dev, trainloader, nsamples, seqlen):
    """Capture first-block inputs using the Catcher pattern from our eval code."""
    model_type = detect_model_type(model)

    if model_type == 'opt':
        layers = model.model.decoder.layers
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
        if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
    elif model_type in ('llama', 'qwen', 'olmo2', 'phi3', 'gemma3'):
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        if hasattr(model.model, 'rotary_emb'):
            model.model.rotary_emb = model.model.rotary_emb.to(dev)

    layers[0] = layers[0].to(dev)
    dtype = next(iter(model.parameters())).dtype
    hidden_size = model.config.hidden_size
    inps = torch.zeros((nsamples, seqlen, hidden_size), dtype=dtype, device=dev)
    cache = {"i": 0, "layer_kwargs": {}}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def __getattr__(self, name):
            if name == "module":
                return super().__getattr__(name)
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.module, name)

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["layer_kwargs"] = kwargs
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = trainloader[i][0].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()

    if model_type == 'opt':
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
        if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    elif model_type in ('llama', 'qwen', 'olmo2', 'phi3', 'gemma3'):
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        if hasattr(model.model, 'rotary_emb'):
            model.model.rotary_emb = model.model.rotary_emb.cpu()

    torch.cuda.empty_cache()

    # Clean up layer_kwargs for standalone block forward:
    # 1. Remove KV cache (TesseraQ doesn't use caching)
    # 2. Detach all tensors to avoid grad graph contamination from model forward
    kw = cache["layer_kwargs"]
    if 'past_key_values' in kw:
        kw['past_key_values'] = None
    if 'use_cache' in kw:
        kw['use_cache'] = False

    def detach_kwarg(v):
        if isinstance(v, torch.Tensor):
            return v.detach()
        elif isinstance(v, tuple):
            return tuple(detach_kwarg(x) for x in v)
        elif isinstance(v, list):
            return [detach_kwarg(x) for x in v]
        return v

    kw = {k: detach_kwarg(v) for k, v in kw.items()}

    return layers, inps, kw


def get_linear_layers(block):
    """Get all nn.Linear modules in a block as {name: module} dict."""
    linears = {}
    for name, module in block.named_modules():
        if isinstance(module, nn.Linear):
            linears[name] = module
    return linears


def set_module_by_name(block, name, new_module):
    """Set a submodule in block by dotted name (e.g., 'self_attn.q_proj')."""
    parts = name.split('.')
    parent = block
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


# =====================================================================
# FakeQuantLinear - replaces nn.Linear during optimization
# =====================================================================

class FakeQuantLinear(nn.Module):
    """Drop-in replacement for nn.Linear that applies fake quantization
    with learnable rounding. Used during TesseraQ optimization."""

    def __init__(self, original_linear, quantizer, scales, zeros, sigmoid,
                 optimize_scale=True):
        super().__init__()
        # Store original weight as buffer (not parameter - not optimized)
        self.register_buffer('weight', original_linear.weight.data.clone())
        if original_linear.bias is not None:
            self.register_buffer('bias', original_linear.bias.data.clone())
        else:
            self.bias = None

        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        self.quantizer = quantizer
        self.register_buffer('scales', scales)
        self.register_buffer('zeros', zeros)
        self.sigmoid = sigmoid

        # Initialize rounding from fractional parts
        w_grouped = quantizer.reshape_to_groups(self.weight)
        frac = w_grouped / scales - torch.floor(w_grouped / scales)
        # buf_rounding: the learnable parameter (requires_grad set externally)
        self.register_buffer('buf_rounding', sigmoid.inverse(frac))

        # Optional dequantization scale optimization
        self.optimize_scale = optimize_scale
        if optimize_scale:
            self.register_buffer('buf_scale_factor', torch.zeros_like(scales))

        self.rounding_opt = True  # when True, use learned rounding; when False, round-to-nearest

    def forward(self, x):
        # Quantization math in float32 for precision, output cast to input dtype
        if self.rounding_opt:
            r = self.sigmoid(self.buf_rounding)
            osf = None
            if self.optimize_scale:
                osf = 2 * self.sigmoid(self.buf_scale_factor)
            w_q = self.quantizer.fake_quant_with_rounding(
                self.weight, self.scales, self.zeros, r, osf
            )
        else:
            w_q = self.quantizer.fake_quant(self.weight, self.scales, self.zeros)
        return F.linear(x, w_q.to(x.dtype), self.bias)


# =====================================================================
# TesseraQ Block Optimizer
# =====================================================================

class TesseraQOptimizer:
    """Progressive adaptive rounding with block reconstruction.

    Hyperparameters match the official TesseraQ W2g128 config:
      lr=0.001, iterations=250, batch_size=4, 20 progressive steps,
      optimize_scale=True, scale_lr=0.001.
    """

    THRESHOLDS = [
        0.8, 0.65, 0.5, 0.43, 0.38, 0.34, 0.3, 0.27, 0.24, 0.21,
        0.18, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02, 0.01, 0.005
    ]

    def __init__(self, quantizer, lr=0.001, scale_lr=0.001, iterations=250,
                 batch_size=4, optimize_scale=True, use_awq_init=True,
                 model_type='llama', grad_clip=1.0):
        self.quantizer = quantizer
        self.lr = lr
        self.scale_lr = scale_lr
        self.iterations = iterations
        self.batch_size = batch_size
        self.optimize_scale = optimize_scale
        self.use_awq_init = use_awq_init
        self.model_type = model_type
        self.grad_clip = grad_clip
        self.sigmoid = RectifiedSigmoid().cuda()

    def optimize_block(self, block, inps, layer_kwargs, dev, n_calib):
        """Run TesseraQ on one transformer block.

        Returns:
            outs: (n_calib, seqlen, hidden) quantized block outputs for next block
        """
        model_dtype = next(block.parameters()).dtype
        block = block.to(dev)
        # Paper promotes block to FP32 during training; inputs are bfloat16
        # and forward runs under bfloat16 autocast. FP32 weights reduce
        # quantization precision loss during progressive rounding.
        with torch.no_grad():
            block.float()

        # Freeze all block parameters
        for p in block.parameters():
            p.requires_grad_(False)

        # 1. Collect FP targets (in autocast to match training dtype).
        print("    Collecting FP targets...")
        fp_outs = []
        with torch.no_grad():
            for j in range(n_calib):
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = block(inps[j].unsqueeze(0).to(dev), **layer_kwargs)
                out = out[0] if isinstance(out, tuple) else out
                fp_outs.append(out.squeeze(0).float().cpu())
        fp_outs = torch.stack(fp_outs, dim=0)  # (n_calib, seqlen, hidden)

        # 1b. AWQ initialization (paper-faithful `load_transform: True`).
        # Applies per-subset scale = x_max.pow(ratio) chosen by 20-point grid
        # search to minimize inspect-module reconstruction loss under fake-
        # quant. Modifies block weights in-place; block still computes the
        # same function up to quantization.
        if self.use_awq_init:
            print("    AWQ init (grid-search per-subset scales)...")
            subsets = get_awq_subsets(block, self.model_type)
            layer_names_of_interest = []
            for s in subsets:
                layer_names_of_interest.extend(list(s['layers'].keys()))
            input_feat = _awq_capture_input_feats(
                block, inps, layer_kwargs, dev, n_calib, layer_names_of_interest,
            )
            awq_search_and_apply(
                block, subsets, input_feat, self.quantizer, layer_kwargs, dev,
                n_grid=20,
            )
            del input_feat
            torch.cuda.empty_cache()

        # 1c. Optional wref snapshot for cell-level error analysis: the block's
        # Linear weights AFTER AWQ scale folding but BEFORE auto-clip. This is
        # the correct per-cell reference in the folded coordinate system -
        # (final wq − wref) is TesseraQ's total cell-level quantization error
        # (clipping included). Saved fp32 (block is .float() here).
        if getattr(self, 'wref_dir', None):
            from safetensors.torch import save_file as _sf_wref
            os.makedirs(self.wref_dir, exist_ok=True)
            pref = getattr(self, 'wref_prefix', '')
            with torch.no_grad():
                for _name, _lin in get_linear_layers(block).items():
                    _sf_wref(
                        {"wref": _lin.weight.data.detach().cpu().contiguous()},
                        os.path.join(self.wref_dir,
                                     f"{pref}{_name}.wref.safetensors"))

        # 2. Auto-clip weights (weight is already FP32 after block.float())
        print("    Auto-clipping weights...")
        linears = get_linear_layers(block)
        apply_auto_clip(block, self.quantizer)

        # 3. Replace nn.Linear modules with FakeQuantLinear
        print("    Replacing linear layers with FakeQuantLinear...")
        original_linears = {}
        fq_linears = {}

        for name, linear in linears.items():
            # Compute qparams in float32
            scales, zeros = self.quantizer.compute_qparams(linear.weight.data)
            fql = FakeQuantLinear(
                linear, self.quantizer, scales, zeros, self.sigmoid,
                optimize_scale=self.optimize_scale,
            )
            original_linears[name] = linear
            fq_linears[name] = fql
            set_module_by_name(block, name, fql)

        # 4. Evaluate loss before optimization
        with torch.no_grad():
            loss_before = self._compute_loss_batched(
                block, inps[:4].to(dev), fp_outs[:4].to(dev), layer_kwargs
            )
            print(f"    Loss before TesseraQ: {loss_before.item():.6f}")

        # 5. Progressive adaptive rounding optimization
        # Clone+detach to break any lingering autograd graph references from
        # Catcher / earlier block forward passes.
        all_inps = inps.to(dev).detach().clone()
        all_targets = fp_outs.to(dev).detach().clone()

        for t_idx, threshold in enumerate(self.THRESHOLDS):
            # Enable rounding optimization mode
            for fql in fq_linears.values():
                fql.rounding_opt = True

            # Freeze confident rounding decisions
            self._update_masks(fq_linears, threshold)

            # Collect learnable parameters
            params_r = []
            params_s = []
            for fql in fq_linears.values():
                fql.buf_rounding.requires_grad_(True)
                params_r.append(fql.buf_rounding)
                if self.optimize_scale:
                    fql.buf_scale_factor.requires_grad_(True)
                    params_s.append(fql.buf_scale_factor)

            # Setup optimizer
            opt_groups = [{'params': params_r, 'lr': self.lr}]
            if self.optimize_scale:
                opt_groups.append({
                    'params': params_s,
                    'lr': self.scale_lr,
                    'weight_decay': 1e-4,
                })
            optimizer = torch.optim.Adam(opt_groups, lr=self.lr)

            # Paper forward uses bfloat16 autocast (`deactive_amp: False`) and
            # grad-norm clipping (`NativeScalerWithGradNormCount` → clip_grad_norm_).
            all_params = params_r + params_s
            with torch.enable_grad():
                for it in range(self.iterations):
                    indices = torch.randperm(n_calib)[:self.batch_size]
                    inp_batch = all_inps[indices].detach()
                    tgt_batch = all_targets[indices].detach()

                    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        loss = self._compute_loss_batched(
                            block, inp_batch, tgt_batch, layer_kwargs,
                        )

                    if not math.isfinite(loss.item()):
                        print(f"    WARNING: NaN loss at step {t_idx}, iter {it}")
                        break

                    optimizer.zero_grad()
                    loss.backward()
                    if self.grad_clip is not None and self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(all_params, self.grad_clip)
                    optimizer.step()

            # Detach gradients
            for fql in fq_linears.values():
                fql.buf_rounding.requires_grad_(False)
                if self.optimize_scale:
                    fql.buf_scale_factor.requires_grad_(False)

            del optimizer
            progress = (1 - threshold) * 100
            print(f"    Step {t_idx+1}/{len(self.THRESHOLDS)}: "
                  f"loss={loss.item():.6f}, hard-rounded={progress:.1f}%")

        # 6. Hard-round all remaining decisions
        for fql in fq_linears.values():
            fql.buf_rounding.data = 100 * fql.buf_rounding.data.sign()

        # 7. Evaluate loss after optimization
        with torch.no_grad():
            loss_after = self._compute_loss_batched(
                block, all_inps[:4], all_targets[:4], layer_kwargs
            )
            print(f"    Loss after TesseraQ: {loss_after.item():.6f}")

        # 8. Merge rounding into weights and restore original nn.Linear modules.
        #    Also demote block back to model_dtype to free FP32 memory.
        with torch.no_grad():
            for name, fql in fq_linears.items():
                r = self.sigmoid(fql.buf_rounding)
                osf = None
                if self.optimize_scale:
                    osf = 2 * self.sigmoid(fql.buf_scale_factor)
                w_q = self.quantizer.fake_quant_with_rounding(
                    fql.weight, fql.scales, fql.zeros, r, osf
                )
                # Write quantized weights back to original linear (cast to model_dtype).
                orig_linear = original_linears[name]
                orig_linear.weight.data = w_q.to(model_dtype)
                set_module_by_name(block, name, orig_linear)
            # Demote other FP32 params (LayerNorms) back to model_dtype.
            for p in block.parameters():
                if p.dtype != model_dtype:
                    p.data = p.data.to(model_dtype)

        # 9. Compute quantized outputs for next block (using merged weights)
        print("    Computing quantized outputs...")
        outs = torch.zeros_like(inps)
        with torch.no_grad():
            for j in range(n_calib):
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    out = block(
                        inps[j].unsqueeze(0).to(dev), **layer_kwargs
                    )
                out = out[0] if isinstance(out, tuple) else out
                outs[j] = out.squeeze(0).to(inps.dtype).cpu()

        # Cleanup
        block.cpu()
        del all_inps, all_targets, fp_outs, fq_linears, original_linears
        gc.collect()
        torch.cuda.empty_cache()

        return outs

    def _compute_loss_batched(self, block, inps, targets, layer_kwargs):
        """L2 reconstruction loss with true batched forward.

        Paper (`NativeScalerWithGradNormCount`, `batch_size=4`) forwards the
        full batch in a single call. Broadcasts the (1,1,S,S) attention mask
        to the batch dim when present to avoid shape mismatch.

        transformers 5.x LlamaDecoderLayer returns a bare Tensor; older
        versions return (hidden_states, ...). Handle both.
        """
        bsz = inps.shape[0]
        kwargs = dict(layer_kwargs)
        am = kwargs.get('attention_mask', None)
        if am is not None and isinstance(am, torch.Tensor) and am.dim() == 4 and am.shape[0] == 1 and bsz > 1:
            kwargs['attention_mask'] = am.expand(bsz, *am.shape[1:])
        out = block(inps, **kwargs)
        out = out[0] if isinstance(out, tuple) else out
        out = out.float()
        return (targets - out).pow(2).sum(-1).mean()

    def _update_masks(self, fq_linears, quantile_threshold):
        """Freeze confident rounding decisions (progressive hardening)."""
        for fql in fq_linears.values():
            score = (self.sigmoid(fql.buf_rounding) - 0.5).abs()
            value = float(np.quantile(
                score.detach().cpu().numpy(), q=quantile_threshold
            ))
            mask_up = self.sigmoid(fql.buf_rounding.data) > (value + 0.5)
            mask_down = self.sigmoid(fql.buf_rounding.data) < (0.5 - value)
            fql.buf_rounding.data[mask_up] = float('inf')
            fql.buf_rounding.data[mask_down] = float('-inf')


# =====================================================================
# Main Pipeline
# =====================================================================

def get_model(model_name):
    """Load model using our standard infrastructure."""
    def skip(*args, **kwargs):
        pass

    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip

    downloads_dir = os.environ.get("BILLM_DOWNLOADS_DIR", "./downloads")

    if "opt" in model_name.lower():
        from transformers import OPTForCausalLM
        model = OPTForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", cache_dir=downloads_dir,
            use_safetensors=True, attn_implementation="eager",
        )
        model.seqlen = model.config.max_position_embeddings
    elif "llama" in model_name.lower() or "falcon" in model_name.lower() or "helium" in model_name.lower() or "smollm" in model_name.lower():
        # Falcon3 / Helium-1 / SmolLM2 are LlamaForCausalLM checkpoints.
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", cache_dir=downloads_dir,
            use_safetensors=True, attn_implementation="eager",
        )
        model.seqlen = 2048
    elif "olmo" in model_name.lower():
        # Olmo2ForCausalLM (e.g. allenai/OLMo-2-0425-1B).
        # OLMo-2 checkpoints are stored fp32; load in bf16 to match every
        # other model family processed by this runner.
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, cache_dir=downloads_dir,
            use_safetensors=True, attn_implementation="eager",
        )
        model.seqlen = min(model.config.max_position_embeddings, 2048)
    elif "qwen" in model_name.lower():
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", cache_dir=downloads_dir,
            attn_implementation="eager",
        )
        model.seqlen = min(model.config.max_position_embeddings, 2048)
    elif "phi-4" in model_name.lower() or "phi-3" in model_name.lower():
        # Phi3ForCausalLM (microsoft/Phi-4-mini-instruct): native HF class,
        # fused qkv_proj / gate_up_proj, partial RoPE, tied embeddings.
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", cache_dir=downloads_dir,
            use_safetensors=True, attn_implementation="eager",
        )
        model.seqlen = min(model.config.max_position_embeddings, 2048)
    elif "granite" in model_name.lower():
        # GraniteForCausalLM (ibm-granite/granite-3.3-2b-base): llama-style
        # pre-norm blocks plus scalar multipliers applied inside forward.
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", cache_dir=downloads_dir,
            use_safetensors=True, attn_implementation="eager",
        )
        model.seqlen = min(model.config.max_position_embeddings, 2048)
    elif "gemma" in model_name.lower():
        # Gemma-3 text decoder (Gemma3ForCausalLM extracted from gemma-3-4b-pt) +
        # sliding/global layer-type replay fix (src/gemma3_compat.py).
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from gemma3_compat import load_gemma3_text
        model = load_gemma3_text(model_name, downloads_dir)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model.eval()
    return model


def get_calibration_data(model_name, nsamples, seed, seqlen, dataset='wikitext2'):
    """Load calibration data from specified dataset."""
    from datautils import get_loaders
    trainloader, testenc = get_loaders(dataset, nsamples=nsamples, seed=seed,
                                        seqlen=seqlen, model=model_name)
    return trainloader, testenc


def tesseraq_quantize(model, trainloader, args):
    """Main TesseraQ quantization loop: process blocks sequentially."""
    dev = torch.device(args.device)
    nsamples = len(trainloader)
    seqlen = model.seqlen

    print(f"\n{'='*60}")
    print(f"TesseraQ W{args.bit}g{args.group_size} Quantization")
    print(f"Model: {args.model}")
    print(f"Calibration: {nsamples} samples, seqlen={seqlen}")
    print(f"Iterations: {args.iterations} per step × "
          f"{len(TesseraQOptimizer.THRESHOLDS)} steps = "
          f"{args.iterations * len(TesseraQOptimizer.THRESHOLDS)} total/block")
    print(f"Batch size: {args.batch_size}")
    print(f"Scale optimization: {args.optimize_scale}")
    bpw = args.bit + (32 / args.group_size)
    print(f"Effective bpw: ~{bpw:.2f}")
    print(f"{'='*60}\n")

    # Capture first-block inputs
    print("Capturing block inputs...")
    layers, inps, layer_kwargs = get_blocks_and_kwargs(
        model, dev, trainloader, nsamples, seqlen
    )

    quantizer = UniformQuantizer(
        bit=args.bit, group_size=args.group_size, symmetric=False
    )
    model_type = detect_model_type(model)
    print(f"AWQ init: {args.use_awq_init}  Model type: {model_type}")
    optimizer = TesseraQOptimizer(
        quantizer,
        lr=args.lr,
        scale_lr=args.scale_lr,
        iterations=args.iterations,
        batch_size=args.batch_size,
        optimize_scale=args.optimize_scale,
        use_awq_init=args.use_awq_init,
        model_type=model_type,
        grad_clip=args.grad_clip,
    )

    # Route the wref snapshots (post-AWQ-fold pre-clip references) into the
    # --save_quantized dir so the analysis artifacts live together.
    if getattr(args, 'save_quantized', None):
        optimizer.wref_dir = os.path.abspath(args.save_quantized)

    total_start = time.time()
    for i in range(len(layers)):
        print(f"\n--- Block {i}/{len(layers)} ---")
        block_start = time.time()

        optimizer.wref_prefix = f"model.layers.{i}."
        outs = optimizer.optimize_block(layers[i], inps, layer_kwargs, dev, nsamples)
        inps = outs  # propagate quantized outputs to next block

        block_time = time.time() - block_start
        print(f"    Block {i} done in {block_time:.1f}s")

        gc.collect()
        torch.cuda.empty_cache()

    total_time = time.time() - total_start
    print(f"\nTotal quantization time: {total_time:.1f}s")
    return model


def _load_quantized(model, args):
    """Restore a --save_quantized checkpoint in place (wq + AWQ-folded norms).

    Refuses on any mismatch: model id, bit/group, sublayer count, missing
    norms. Returns the original quantization_time_s from the manifest.
    """
    import glob
    from safetensors import safe_open
    d = os.path.abspath(args.load_quantized)
    with open(os.path.join(d, "manifest.json")) as f:
        man = json.load(f)
    if man["model"] != args.model or man["bit"] != args.bit or \
            man["group_size"] != args.group_size:
        raise SystemExit(f"TQ restore REFUSED: manifest {man['model']} "
                         f"W{man['bit']}g{man['group_size']} != args")
    norms_path = os.path.join(d, "norms.safetensors")
    if not os.path.exists(norms_path):
        raise SystemExit(f"TQ restore REFUSED: {norms_path} missing (AWQ "
                         f"scales live in the RMSNorm weights)")
    sd = model.state_dict()
    n_wq = 0
    for p in sorted(glob.glob(os.path.join(d, "*.wq.safetensors"))):
        key = os.path.basename(p)[:-len(".wq.safetensors")] + ".weight"
        with safe_open(p, framework="pt", device="cpu") as f:
            wq = f.get_tensor("wq")
        assert tuple(wq.shape) == tuple(sd[key].shape), key
        sd[key].copy_(wq.to(sd[key].dtype))
        n_wq += 1
    n_norm = 0
    with safe_open(norms_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            assert tuple(t.shape) == tuple(sd[key].shape), key
            sd[key].copy_(t.to(sd[key].dtype))
            n_norm += 1
    if n_wq != man["n_sublayers"]:
        raise SystemExit(f"TQ restore REFUSED: {n_wq} wq files != manifest "
                         f"n_sublayers {man['n_sublayers']}")
    print(f"TQRESTORE: loaded {n_wq} wq + {n_norm} norm tensors from {d}",
          flush=True)
    return float(man.get("quantization_time_s", 0.0))


def main():
    parser = argparse.ArgumentParser(
        description="TesseraQ (ICLR 2025) W2 quantization benchmark"
    )
    parser.add_argument('model', type=str, help='HuggingFace model name')
    parser.add_argument('dataset', type=str, choices=['wikitext2', 'c4'])
    parser.add_argument('--bit', type=int, default=2)
    parser.add_argument('--group_size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--nsamples', type=int, default=128,
                        help='Calibration samples (paper uses 512)')
    parser.add_argument('--seqlen', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--scale_lr', type=float, default=0.001)
    parser.add_argument('--iterations', type=int, default=250,
                        help='Iterations per progressive step')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--optimize_scale', action='store_true', default=True)
    parser.add_argument('--no_optimize_scale', dest='optimize_scale',
                        action='store_false')
    parser.add_argument('--use_awq_init', action='store_true', default=True,
                        help='AWQ per-subset scale init (paper-faithful, default on).')
    parser.add_argument('--no_awq_init', dest='use_awq_init', action='store_false',
                        help='Disable AWQ init (PAR-only legacy mode).')
    parser.add_argument('--save_quantized', type=str, default=None,
                        help='Directory to dump per-sublayer quantized weights '
                             '(<layer>.wq.safetensors + manifest.json, doml_dumps '
                             'layout) right after quantization, before eval.')
    parser.add_argument('--load_quantized', type=str, default=None,
                        help='Skip quantization: restore a --save_quantized '
                             'checkpoint dir (every <layer>.wq.safetensors '
                             'AND norms.safetensors) and go straight to eval.')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Max grad norm for NativeScalerWithGradNormCount-equivalent clipping.')
    from csv_utils import append_result as csv_append
    from eval_utils import add_eval_cli, resolve_eval_flags, evaluate_and_log_all
    add_eval_cli(parser)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    print(f"Loading model: {args.model}")
    model = get_model(args.model)

    if args.load_quantized:
        quant_time = _load_quantized(model, args)
    else:
        print(f"Loading calibration data: {args.nsamples} samples")
        trainloader, testenc = get_calibration_data(
            args.model, args.nsamples, args.seed, model.seqlen, dataset=args.dataset
        )

        tick = time.time()
        model = tesseraq_quantize(model, trainloader, args)
        quant_time = time.time() - tick

    # Save quantized per-sublayer weights immediately after quantization (before
    # eval) so a multi-hour training run can never be lost to an eval crash.
    # Layout mirrors doml_dumps: one <layer_name>.wq.safetensors per Linear.
    if args.save_quantized:
        from safetensors.torch import save_file as _save_file
        out_dir = os.path.abspath(args.save_quantized)
        os.makedirs(out_dir, exist_ok=True)
        n_saved = 0
        norm_params = {}
        for li, block in enumerate(model.model.layers):
            linear_weight_keys = set()
            for name, mod in block.named_modules():
                if isinstance(mod, nn.Linear):
                    fname = f"model.layers.{li}.{name}.wq.safetensors"
                    _save_file({"wq": mod.weight.data.contiguous().cpu()},
                               os.path.join(out_dir, fname))
                    linear_weight_keys.add(f"{name}.weight")
                    if mod.bias is not None:
                        linear_weight_keys.add(f"{name}.bias")
                    n_saved += 1
            # AWQ init mutates non-Linear params (RMSNorm weights via scale
            # folding). A restore that skipped them would be silently wrong -
            # capture every remaining block parameter.
            for pname, p in block.named_parameters():
                if pname not in linear_weight_keys:
                    norm_params[f"model.layers.{li}.{pname}"] = \
                        p.data.contiguous().cpu()
        if norm_params:
            _save_file(norm_params, os.path.join(out_dir, "norms.safetensors"))
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump({"model": args.model, "method": "tesseraq",
                       "bit": args.bit, "group_size": args.group_size,
                       "iterations": args.iterations, "seed": args.seed,
                       "nsamples": args.nsamples,
                       "awq_init": args.use_awq_init,
                       "grad_clip": args.grad_clip,
                       "quantization_time_s": quant_time,
                       "n_sublayers": n_saved,
                       "has_norms": bool(norm_params),
                       "has_wref": True,
                       "wref_note": "wref = post-AWQ-fold pre-clip fp32 "
                                    "reference; wq/norms = eval-exact bf16"},
                      f, indent=2)
        print(f"Saved {n_saved} quantized sublayer weight files to {out_dir}",
              flush=True)

    bpw = args.bit + (32 / args.group_size)
    extra = {"bit": args.bit, "group_size": args.group_size, "iterations": args.iterations,
             "awq_init": args.use_awq_init, "grad_clip": args.grad_clip}
    eval_flags = resolve_eval_flags(args, primary_dataset=args.dataset)

    model_short = args.model.split('/')[-1]
    print(f"\n{'='*60}")
    print(f"RESULT: TesseraQ W{args.bit}g{args.group_size} on {model_short}")
    print(f"  Seed: {args.seed}")
    print(f"  Calibration: {args.nsamples} samples")
    print(f"  Effective bpw: ~{bpw:.2f}")
    print(f"  Quantization time: {quant_time:.1f}s")
    print(f"  PPL eval datasets: {eval_flags['ppl_datasets']}")
    print(f"{'='*60}")

    # Self-describing CSV tag: append "-3bit" / "-4bit" suffix when bit-width
    # differs from the paper-default 2-bit (preserves byte-identical "tesseraq"
    # tag for legacy 2-bit rows).
    csv_method = "tesseraq" if args.bit == 2 else f"tesseraq-{args.bit}bit"
    evaluate_and_log_all(
        model, args.model, torch.device(args.device),
        method=csv_method,
        bpw=bpw, seed=args.seed, blocksize=args.group_size,
        salient_metric="",
        extra_params=extra,
        quantization_time_s=quant_time,
        ppl_datasets=eval_flags["ppl_datasets"],
        eval_mmlu=eval_flags["eval_mmlu"],
        eval_hellaswag=eval_flags["eval_hellaswag"],
        eval_arc=eval_flags["eval_arc"],
        ppl_eval_seqlen=eval_flags["ppl_eval_seqlen"],
        save_title_prefix=f"tesseraq_W{args.bit}g{args.group_size}_{model_short}_seed{args.seed}",
        eval_tasks=eval_flags["eval_tasks"],
    )


if __name__ == '__main__':
    main()
