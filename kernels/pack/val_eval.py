"""Validation-split scorer for DOML dumps (lane CB-design phase 2 decisions).

Metrics (decision set fixed by the coordinator, 2026-11-08):
  * ARC-Easy / ARC-Challenge VALIDATION (eval_arc, same scoring code as test)
  * MMLU VALIDATION (eval_mmlu, same scoring code; shots from 'dev')
  * c4 PPL (repo PPL path, seqlen 2048)
  * held-out calibration KL: token-mean KL(teacher || student) on the K40
    held-out set (wikitext2 seed 0, nsamples 512, seqs 480..511), same
    formula as k40_global_cb_kd.heldout_kl.

The quantized weights are loaded from <dump>/<layer>.wq.safetensors through
k31's SublayerCodebook (bitwise-gated against the dpk container).

Usage: python -u kernels/pack/val_eval.py --src <dump> --out <json>
       python -u kernels/pack/val_eval.py --fp --model <hf id> --out <json>
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402
import k31_block_tune as K31  # noqa: E402
import k40_global_cb_kd as K40  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--fp", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    src = os.path.abspath(a.src) if a.src else None
    K31.MODEL_NAME = a.model if a.fp else K31.resolve_model(src, a.model)
    K31.set_layer_geometry(K31.MODEL_NAME)
    t0 = time.time()
    model, loader = K31.load_model_and_calib(dev, nsamples=512)
    model.config.use_cache = False
    model.eval()
    ids_all = torch.cat([b[0] for b in loader], 0)
    N, S = ids_all.shape
    ho = list(range(N - 32, N))
    model.to(dev)
    with torch.no_grad():
        h_t = {i: model.model(input_ids=ids_all[i:i + 1].to(dev),
                              use_cache=False).last_hidden_state[0].clone()
               for i in ho}
    nq = 0
    if not a.fp:
        for bi in range(K31.N_BLOCKS):
            blk = model.model.layers[bi]
            for name in K31.SUBLAYER_NAMES:
                lname = f"model.layers.{bi}.{name}"
                sub = K31.SublayerCodebook(src, lname, device="cpu")
                parent = blk
                parts = name.split(".")
                for p_ in parts[:-1]:
                    parent = getattr(parent, p_)
                lin = getattr(parent, parts[-1])
                assert tuple(lin.weight.shape) == tuple(sub.wq.shape), lname
                lin.weight.data.copy_(sub.wq.to(lin.weight.dtype).to(dev))
                nq += 1
                del sub
    res = {"src": src or f"FP:{K31.MODEL_NAME}", "model": K31.MODEL_NAME,
           "n_quant_sublayers": nq}
    with torch.no_grad():
        tot = 0.0
        for i in ho:
            tot += float(K40.seq_kl(model, ids_all[i:i + 1].to(dev), h_t[i],
                                    512, False))
    res["heldout_kl"] = tot / (len(ho) * S)
    del h_t
    torch.cuda.empty_cache()
    print(f"VAL heldout_kl {res['heldout_kl']:.5f} t={time.time()-t0:.0f}s", flush=True)

    from eval_utils import _eval_ppl_one
    res["c4_ppl"] = _eval_ppl_one(model, K31.MODEL_NAME, dev, "c4", 0, None,
                                  "VAL_c4")
    print(f"VAL c4_ppl {res['c4_ppl']:.4f} t={time.time()-t0:.0f}s", flush=True)
    from eval_arc import eval_arc
    arc = eval_arc(model, K31.MODEL_NAME, dev, save_title="VAL_ARC",
                   eval_split="validation")
    res["arc_e_val"] = arc["ARC-Easy"]["accuracy"]
    res["arc_e_val_n"] = arc["ARC-Easy"]["total"]
    res["arc_c_val"] = arc["ARC-Challenge"]["accuracy"]
    res["arc_c_val_n"] = arc["ARC-Challenge"]["total"]
    print(f"VAL arc_e {res['arc_e_val']:.4f} arc_c {res['arc_c_val']:.4f} "
          f"t={time.time()-t0:.0f}s", flush=True)
    from eval_mmlu import eval_mmlu
    res["mmlu_val"] = float(eval_mmlu(model, K31.MODEL_NAME, dev,
                                      save_title="VAL_MMLU",
                                      eval_split="validation"))
    print(f"VAL mmlu {res['mmlu_val']:.4f} t={time.time()-t0:.0f}s", flush=True)
    res["t"] = time.time() - t0
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("VAL DONE " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
