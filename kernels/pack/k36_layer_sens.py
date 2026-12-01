"""K36 - per-linear-layer output sensitivity for the loss-comparable RD rule.

One forward+backward pass of the FULL-PRECISION model over the standard DOML
calibration set (wikitext2, 128 sequences x model.seqlen, seed 0 - the same
`get_loaders` cache run.py uses) with the causal-LM loss L (mean next-token
NLL per sequence). For every nn.Linear inside the transformer blocks it
records

    s_l      = E_tokens ||dL/dy_l||^2 / R_l      (output-gradient energy per
                                                   output feature; Fisher /
                                                   OBS second-order sensitivity)
    mean_x2  = E_tokens mean_j x_j^2             (input activation energy,
                                                   recorded for lambda
                                                   re-simulation only)

Used by doml_group_refit.py --rd-sens <json>: the RD distortion of a block
becomes  s_l * sum_ij h_j^raw (w_ij - q_ij)^2  with h^raw the un-normalized
damped Gram diagonal, i.e. a second-order estimate of the LOSS increase, so
one global lambda equalizes marginal loss per bit across layers. No
parameter gradients are formed (params frozen; the embedding output is made
to require grad so activation gradients flow).

usage: python kernels/pack/k36_layer_sens.py --model Qwen/Qwen3-4B --out <json>
"""
import argparse
import json
import os
import sys
import time

REPO = os.environ.get("CRB_REPO") or os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.environ.setdefault("BILLM_BENCH_CSV", "/dev/null")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default="wikitext2")
    args = ap.parse_args()
    os.chdir(REPO)
    import run as runmod
    from datautils import get_loaders

    dev = torch.device("cuda:0")
    model = runmod.get_model(args.model)
    model.eval()
    model.to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    # activation checkpointing: eager attention on 2048 tokens x 36 layers
    # does not fit a shared slice otherwise. HF applies it only in train
    # mode; Qwen3/Llama have no dropout, so train() is numerically eval().
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    phase = {"p": "fwd"}
    seqlen = model.seqlen
    dataloader, _ = get_loaders(args.dataset, nsamples=args.nsamples,
                                seed=args.seed, model=args.model, seqlen=seqlen)
    print(f"K36: model={args.model} seqlen={seqlen} nsamples={len(dataloader)}",
          flush=True)

    layers = model.model.layers
    stats = {}
    hooks = []

    def _fwd(name):
        def h(mod, inp, out):
            if phase["p"] != "fwd":      # skip the checkpoint recompute
                return
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            st = stats[name]
            st["sum_x2"] += float((x * x).mean(dim=1).sum().item())
        return h

    def _bwd(name):
        def h(mod, gin, gout):
            g = gout[0].detach().float().reshape(-1, gout[0].shape[-1])
            st = stats[name]
            st["sum_g2"] += float((g * g).sum().item())
            st["n_tok"] += int(g.shape[0])
        return h

    for li, blk in enumerate(layers):
        for sub, mod in blk.named_modules():
            if isinstance(mod, nn.Linear):
                name = f"model.layers.{li}.{sub}"
                stats[name] = {"sum_g2": 0.0, "sum_x2": 0.0, "n_tok": 0,
                               "R": int(mod.out_features),
                               "C": int(mod.in_features)}
                hooks.append(mod.register_forward_hook(_fwd(name)))
                hooks.append(mod.register_full_backward_hook(_bwd(name)))

    # make activation gradients flow without parameter grads
    def _emb_hook(mod, inp, out):
        return out.requires_grad_(True)
    hooks.append(model.model.embed_tokens.register_forward_hook(_emb_hook))

    t0 = time.time()
    for i, (inp, _tar) in enumerate(dataloader):
        inp = inp.to(dev)
        phase["p"] = "fwd"
        out = model(input_ids=inp, labels=inp)
        phase["p"] = "bwd"
        out.loss.backward()
        if (i + 1) % 16 == 0:
            print(f"K36: {i + 1}/{len(dataloader)} loss={out.loss.item():.4f} "
                  f"t={time.time() - t0:.0f}s", flush=True)
        del out
    for h in hooks:
        h.remove()

    res = {}
    for name, st in stats.items():
        n = max(1, st["n_tok"])
        res[name] = {"s": st["sum_g2"] / n / st["R"],
                     "mean_g2_per_tok": st["sum_g2"] / n,
                     "mean_x2": st["sum_x2"] / n,
                     "n_tok": st["n_tok"], "R": st["R"], "C": st["C"]}
    meta = {"model": args.model, "dataset": args.dataset,
            "nsamples": args.nsamples, "seed": args.seed, "seqlen": seqlen,
            "loss": "causal-LM mean NLL per sequence, labels=input_ids",
            "definition": "s = E_tokens ||dL/dy||^2 / R"}
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "layers": res}, f, indent=1)
    vals = sorted((v["s"], k) for k, v in res.items())
    print(f"K36: wrote {len(res)} layers to {args.out}; s range "
          f"{vals[0][0]:.3e} ({vals[0][1]}) .. {vals[-1][0]:.3e} ({vals[-1][1]})",
          flush=True)


if __name__ == "__main__":
    main()
