"""AQLM / AQLM+PV-tuning baseline runner (eval side) - restores checkpoints written by the UPSTREAM code.

Quantization itself is done by upstream AQLM main.py via src/aqlm_main_crb.py (AQLM column) and by
upstream finetune.py via src/pv_finetune_crb.py (PV column); see scripts/research/aqlm/README.md.
This runner (mirrors src/run_vptq.py / run_tesseraq.py --load_quantized):
  load FP model with the CRB loader (run_tesseraq.get_model, incl. the Gemma-3 fix)
  -> restore the upstream checkpoint:
       --aqlm_dir D : upstream main.py --save dir: D/<i>.pth (pickled decoder layer with upstream
                      QuantizedLinear modules, block-finetuned norms) + D/not_quantized_weights.pt
       --pv_dir P   : upstream finetune.py --save dir: P/best_model/<name>.pth (QuantizedWeight per
                      linear) + P/best_model/non_quantized_state_dict.pth (all other tuned params)
  -> every quantized linear gets W = upstream QuantizedWeight() (codes x codebooks x scales, as
     upstream inference computes it), cast to the model dtype; all non-quantized tensors the
     upstream procedure trained (norms, and for PV embeddings/lm_head) are copied in
  -> honest bpw from the stored QuantizedWeight tensors -> evaluate_and_log_all (--full_eval,
     --eval_tasks, per-item recorder via CRB_PER_ITEM_OUT) exactly as the TQ/VPTQ runners.
"""
import argparse
import glob
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AQLM_SRC = os.environ.get("CRB_AQLM_SRC", "/path/to/scratch/baselines2/temp/AQLM")
sys.path.insert(0, AQLM_SRC)

from datautils import set_seed  # noqa: E402


def _qw_class():
    from src.aq import QuantizedWeight, QuantizedLinear  # upstream
    return QuantizedWeight, QuantizedLinear


def qw_bits(qw):
    """Stored bits of one upstream QuantizedWeight: codes at nbits_per_codebook each (bit-packed;
    the in-memory container is int16/int32), codebooks + scales at their stored dtype width."""
    codes = qw.get_codes()
    code_bits = codes.numel() * qw.nbits_per_codebook
    code_container_bits = codes.numel() * codes.element_size() * 8
    cb = qw.get_codebooks()
    assert qw.codebook_value_nbits >= 16, "quantized codebooks not used in the paper 2-bit config"
    cb_bits = cb.numel() * cb.element_size() * 8
    sc = qw.get_scales()
    assert qw.scale_nbits == 0
    sc_bits = sc.numel() * sc.element_size() * 8
    return dict(codes=code_bits, codebooks=cb_bits, scales=sc_bits,
                codes_container=code_container_bits, n=qw.out_features * qw.in_features)


def bpw_report(per_linear):
    tot = {k: sum(d[k] for d in per_linear.values()) for k in ("codes", "codebooks", "scales",
                                                              "codes_container", "n")}
    n = tot["n"]
    rep = {"n_weights": n, "n_linears": len(per_linear),
           "streams_bpw": {k: tot[k] / n for k in ("codes", "codebooks", "scales")},
           "bpw": (tot["codes"] + tot["codebooks"] + tot["scales"]) / n,
           "bpw_int_container": (tot["codes_container"] + tot["codebooks"] + tot["scales"]) / n}
    print(f"AQLM-BPW: {len(per_linear)} quantized linears, {n} weights", flush=True)
    for k, v in rep["streams_bpw"].items():
        print(f"AQLM-BPW   {k:12s} {v:.5f}", flush=True)
    print(f"AQLM-BPW   TOTAL        {rep['bpw']:.5f}   (codes in int container: "
          f"{rep['bpw_int_container']:.5f})", flush=True)
    return rep


@torch.no_grad()
def restore_aqlm(model, d, dev):
    QuantizedWeight, QuantizedLinear = _qw_class()
    layers = model.model.layers
    per_linear, n_other = {}, 0
    for i in range(len(layers)):
        L = torch.load(os.path.join(d, f"{i}.pth"), map_location="cpu", weights_only=False)
        tgt = layers[i]
        tmods = dict(tgt.named_modules())
        for name, m in L.named_modules():
            if isinstance(m, QuantizedLinear):
                qw = m.quantized_weight.to(dev)
                W = qw()
                lin = tmods[name]
                assert isinstance(lin, nn.Linear) and lin.weight.shape == W.shape, (i, name)
                lin.weight.data.copy_(W.to(lin.weight.dtype))
                assert (m.bias is None) == (lin.bias is None)
                if m.bias is not None:
                    lin.bias.data.copy_(m.bias.data)
                per_linear[f"model.layers.{i}.{name}"] = qw_bits(qw)
                m.quantized_weight = qw.cpu()
        # non-quantized tensors of the block (norms incl. q_norm/k_norm, tuned by block finetuning)
        tsd = tgt.state_dict()
        for k, v in L.state_dict().items():
            if ".quantized_weight." in k:
                continue
            assert k in tsd, (i, k)
            if not k.endswith(".bias") or "proj" not in k:
                tsd[k].copy_(v)
                n_other += 1
        del L
    nq = torch.load(os.path.join(d, "not_quantized_weights.pt"), map_location="cpu", weights_only=False)
    sd = model.state_dict()
    for k, v in nq.items():
        assert k in sd, k
        sd[k].copy_(v)
    print(f"AQLMRESTORE: {len(per_linear)} quantized linears, {n_other} block tensors, "
          f"{len(nq)} not-quantized tensors from {d}", flush=True)
    return per_linear


@torch.no_grad()
def restore_pv(model, p, dev):
    QuantizedWeight, _ = _qw_class()
    bm = os.path.join(p, "best_model")
    files = sorted(glob.glob(os.path.join(bm, "*.pth")))
    sd = model.state_dict()
    per_linear = {}
    nq = torch.load(os.path.join(bm, "non_quantized_state_dict.pth"), map_location="cpu",
                    weights_only=False)
    for f in files:
        name = os.path.basename(f)[:-4]
        if name == "non_quantized_state_dict":
            continue
        qw = torch.load(f, map_location=dev, weights_only=False)
        assert isinstance(qw, QuantizedWeight), f
        W = qw()
        key = name if name in sd else name + ".weight"
        assert key in sd and sd[key].shape == W.shape, (name, key)
        sd[key].copy_(W.to(sd[key].dtype))
        per_linear[key] = qw_bits(qw)
    for k, v in nq.items():
        kk = k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        assert kk in sd, k
        sd[kk].copy_(v.to(sd[kk].dtype))
    print(f"PVRESTORE: {len(per_linear)} quantized linears, {len(nq)} non-quantized tensors from {bm}",
          flush=True)
    return per_linear


@torch.no_grad()
def restore_hf_release(model, repo, dev):
    """Authors' released AQLM/PV checkpoint in the transformers 'aqlm' format (per linear: codes packed as
    signed ints, codebooks [C, 2^b, og, ig], scales [out_groups,1,1,1]); dequantized with the upstream
    inference_lib formula (_dequantize_weight); every other tensor in the release (norms, embeddings, lm_head
    as tuned by the authors) is copied in too."""
    import json as _json
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    sys.path.insert(0, os.path.join(AQLM_SRC, "inference_lib", "src"))
    from aqlm.utils import _dequantize_weight, unpack_int_data
    d = snapshot_download(repo)
    qc = _json.load(open(os.path.join(d, "config.json")))["quantization_config"]
    nbits = qc["nbits_per_codebook"]
    tensors = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as g:
            for k in g.keys():
                tensors[k] = g.get_tensor(k)
    sd = model.state_dict()
    per_linear, n_other = {}, 0
    for k in [k for k in tensors if k.endswith(".codes")]:
        base = k[:-len(".codes")]
        codes = unpack_int_data(tensors[k], nbits).to(dev)
        cb = tensors[base + ".codebooks"].to(dev)
        sc = tensors[base + ".scales"].to(dev)
        W = _dequantize_weight(codes, cb.float(), sc.float())
        key = base + ".weight"
        assert key in sd and sd[key].shape == W.shape, (key, W.shape)
        sd[key].copy_(W.to(sd[key].dtype))
        if base + ".bias" in tensors:
            sd[base + ".bias"].copy_(tensors[base + ".bias"])
        per_linear[key] = dict(codes=codes.numel() * nbits, codebooks=cb.numel() * cb.element_size() * 8,
                               scales=sc.numel() * sc.element_size() * 8,
                               codes_container=tensors[k].numel() * tensors[k].element_size() * 8,
                               n=W.numel())
    for k, v in tensors.items():
        if k.endswith((".codes", ".codebooks", ".scales")):
            continue
        if k in sd:
            sd[k].copy_(v.to(sd[k].dtype))
            n_other += 1
        else:
            print(f"HFRELEASE: ignoring {k}", flush=True)
    print(f"HFRELEASE: {repo} ({qc}) -> {len(per_linear)} dequantized linears, {n_other} other tensors",
          flush=True)
    return per_linear


def main():
    p = argparse.ArgumentParser(description="AQLM / PV-tuning baseline eval (upstream checkpoints)")
    p.add_argument("model", type=str)
    p.add_argument("--aqlm_dir", type=str, default=None)
    p.add_argument("--pv_dir", type=str, default=None)
    p.add_argument("--hf_release", type=str, default=None, help="authors' released aqlm-format HF repo")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--bpw_only", action="store_true")
    from eval_utils import add_eval_cli, resolve_eval_flags, evaluate_and_log_all
    add_eval_cli(p)
    args = p.parse_args()
    assert sum(map(bool, (args.aqlm_dir, args.pv_dir, args.hf_release))) == 1
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    from run_tesseraq import get_model

    model = get_model(args.model)
    tick = time.time()
    if args.aqlm_dir:
        per_linear = restore_aqlm(model, args.aqlm_dir, dev)
        src = args.aqlm_dir
    elif args.pv_dir:
        per_linear = restore_pv(model, args.pv_dir, dev)
        src = args.pv_dir
    else:
        per_linear = restore_hf_release(model, args.hf_release, dev)
        src = os.path.join("/path/to/scratch/baselines2/ckpt/hf_release", args.hf_release.replace("/", "__"))
        os.makedirs(src, exist_ok=True)
    n_lin = sum(1 for n, m in model.model.layers.named_modules() if isinstance(m, nn.Linear))
    assert len(per_linear) == n_lin, f"restored {len(per_linear)} of {n_lin} decoder linears"
    rep = bpw_report(per_linear)
    with open(os.path.join(src, f"crb_bpw_{args.tag}.json"), "w") as f:
        json.dump(rep, f, indent=1)
    if args.bpw_only:
        return
    if getattr(model, "_gemma3_fix_state", None) is not None:
        pass  # hook stays installed on the CRB-loaded model (we only copied tensors in)
    model.eval()
    eval_flags = resolve_eval_flags(args, primary_dataset="wikitext2")
    short = args.model.rstrip("/").split("/")[-1]
    print(f"\n{'=' * 60}\nRESULT: {args.tag} on {short}\n  measured bpw: {rep['bpw']:.4f}\n"
          f"  checkpoint: {src}\n  restore time: {time.time() - tick:.1f}s\n{'=' * 60}", flush=True)
    evaluate_and_log_all(
        model, args.model, dev, method=args.tag, bpw=rep["bpw"], seed=args.seed,
        blocksize=0, salient_metric="", extra_params={"ckpt": src},
        quantization_time_s=0.0, ppl_datasets=eval_flags["ppl_datasets"],
        eval_mmlu=eval_flags["eval_mmlu"], eval_hellaswag=eval_flags["eval_hellaswag"],
        eval_arc=eval_flags["eval_arc"], ppl_eval_seqlen=eval_flags["ppl_eval_seqlen"],
        save_title_prefix=f"{args.tag}_{short}_seed{args.seed}",
        eval_tasks=eval_flags["eval_tasks"])


if __name__ == "__main__":
    main()
