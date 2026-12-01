"""VPTQ (EMNLP 2024, microsoft/VPTQ algorithm branch) baseline runner - wraps upstream code.

Integration mirrors src/run_tesseraq.py (standalone runner; run.py is untouched):
  quantize (upstream layer_quantizer per decoder layer) -> pack (upstream convert_idx_dtype)
  -> save packed checkpoint -> reload FP model + restore packed checkpoint from disk
  -> decode check (restored == in-memory, bitwise) -> evaluate_and_log_all
  (--full_eval / --eval_tasks / --ppl_eval_seqlen exactly as the other runners).

Hessians: either an existing QuIP#/VPTQ Hessian dir (--hessian_dir, e.g. relaxml/Hessians-*
for the paper-protocol sanity check) or collected here from the CRB calibration loader
(--nsamples x --seqlen of `dataset`, --seed), FP-model activations, upstream file format.
See src/vptq_bridge.py for what is upstream vs glue.

Usage:
  python -u src/run_vptq.py Qwen/Qwen3-4B wikitext2 --vptq_config <name> --nsamples 512 \
      --seed 0 --device cuda:0 --save_quantized DIR --full_eval
  python -u src/run_vptq.py Qwen/Qwen3-4B wikitext2 --vptq_config <name> --load_quantized DIR \
      --eval_tasks all
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datautils import set_seed  # noqa: E402
import vptq_bridge as vb  # noqa: E402

# Paper (VPTQ tech report) Table 8 2-bit configurations, verbatim parameters:
#   vector_lens=[v_outlier, v], num_centroids=[k_outlier, k1], num_res_centroids=[-1, k2],
#   npercent = N% outlier columns, group_num.   (-1 = disabled)
VPTQ_CONFIGS = {
    # Llama2-7b/13b 2.02, Table 10 row #4 (13B, no finetune)
    "v6k4096": dict(vector_lens=[-1, 6], num_centroids=[-1, 4096], num_res_centroids=[-1, -1],
                    npercent=0, group_num=1),
    # Table 10 row #8 (13B, 1% outliers v4/k4096 + v6/k4096, no finetune, 2.03)
    "o1v4k4096-v6k4096-g1": dict(vector_lens=[4, 6], num_centroids=[4096, 4096],
                                 num_res_centroids=[-1, -1], npercent=1, group_num=1),
    # Llama3-70b 2.02; Table 10 row #7 (13B, no finetune, 2.04)
    "v12k4096r4096": dict(vector_lens=[-1, 12], num_centroids=[-1, 4096],
                          num_res_centroids=[-1, 4096], npercent=0, group_num=1),
    # Llama3-8b 2.08
    "o1v4k4096-v12k4096r4096-g1": dict(vector_lens=[4, 12], num_centroids=[4096, 4096],
                                       num_res_centroids=[-1, 4096], npercent=1, group_num=1),
    # Llama2-7b 2.26 / Llama2-70b 2.07
    "o1v4k8192-v12k4096r4096-g4": dict(vector_lens=[4, 12], num_centroids=[8192, 4096],
                                       num_res_centroids=[-1, 4096], npercent=1, group_num=4),
    # Llama2-13b 2.18
    "o2v4k8192-v12k4096r4096-g4": dict(vector_lens=[4, 12], num_centroids=[8192, 4096],
                                       num_res_centroids=[-1, 4096], npercent=2, group_num=4),
    # Llama2-70b 2.11
    "o1v4k8192-v12k4096r4096-g8": dict(vector_lens=[4, 12], num_centroids=[8192, 4096],
                                       num_res_centroids=[-1, 4096], npercent=1, group_num=8),
    # Llama3-70b 2.07
    "o1v4k4096-v6k4096-g16": dict(vector_lens=[4, 6], num_centroids=[4096, 4096],
                                  num_res_centroids=[-1, -1], npercent=1, group_num=16),
    # Llama3-8b 2.24
    "o1v4k8192-v6k4096-g16": dict(vector_lens=[4, 6], num_centroids=[8192, 4096],
                                  num_res_centroids=[-1, -1], npercent=1, group_num=16),
}


def main():
    p = argparse.ArgumentParser(description="VPTQ baseline (wraps microsoft/VPTQ algorithm branch)")
    p.add_argument("model", type=str)
    p.add_argument("dataset", type=str, choices=["wikitext2", "c4", "redpajama"],
                   help="calibration source for Hessian collection")
    p.add_argument("--vptq_config", type=str, required=True, choices=sorted(VPTQ_CONFIGS))
    p.add_argument("--no_norm", action="store_true", help="enable_norm=False (default True, "
                   "as in the authors' released checkpoints)")
    p.add_argument("--no_perm", action="store_true", help="enable_perm=False (default True)")
    p.add_argument("--kiter", type=int, default=100)
    p.add_argument("--ktol", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--nsamples", type=int, default=512)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--hessian_dir", type=str, default=None,
                   help="existing QuIP#/VPTQ Hessian dir; default: collect into --work_dir")
    p.add_argument("--work_dir", type=str, default=None,
                   help="where collected Hessians / inv-Hessians go (default under $SCRATCH)")
    p.add_argument("--save_quantized", type=str, default=None)
    p.add_argument("--load_quantized", type=str, default=None)
    p.add_argument("--layers", type=str, default=None, help="debug: comma list of layer ids")
    p.add_argument("--hessians_only", action="store_true")
    p.add_argument("--skip_eval", action="store_true", help="debug: stop after save/restore")
    from csv_utils import append_result as csv_append  # noqa: F401  (same import as TQ runner)
    from eval_utils import add_eval_cli, resolve_eval_flags, evaluate_and_log_all
    add_eval_cli(p)
    args = p.parse_args()

    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    dev = torch.device(args.device)
    from run_tesseraq import get_model, detect_model_type

    cfg = dict(VPTQ_CONFIGS[args.vptq_config], kiter=args.kiter, ktol=args.ktol,
               enable_norm=not args.no_norm, enable_perm=not args.no_perm)
    tag = args.vptq_config + ("-nonorm" if args.no_norm else "") + ("-noperm" if args.no_perm else "")
    if os.environ.get("CRB_VPTQ_PATCHES"):
        tag += "-P" + "+".join(sorted(os.environ["CRB_VPTQ_PATCHES"].split(",")))
    print(f"VPTQ config {tag}: {json.dumps(cfg)}", flush=True)
    vb.load_upstream()

    print(f"Loading model: {args.model}", flush=True)
    model = get_model(args.model)
    model_type = detect_model_type(model)
    quant_time, hess_src = 0.0, None

    if args.load_quantized:
        n = vb.restore_packed(model, args.load_quantized)
        with open(os.path.join(args.load_quantized, "manifest.json")) as f:
            man = json.load(f)
        if man["model"] != args.model or man["vptq_config"] != tag:
            raise SystemExit(f"VPTQ restore REFUSED: manifest {man['model']}/{man['vptq_config']}"
                             f" != {args.model}/{tag}")
        quant_time = float(man.get("quantization_time_s", 0.0))
        hess_src = man.get("hessian_dir")
        print(f"VPTQRESTORE: {n} VQuantLinear modules from {args.load_quantized}", flush=True)
    else:
        short = args.model.rstrip("/").split("/")[-1]
        src = (f"ext-{os.path.basename(os.path.normpath(args.hessian_dir))}" if args.hessian_dir
               else f"{args.dataset}-{args.nsamples}x{args.seqlen}-s{args.seed}")
        work = args.work_dir or os.path.join(
            os.environ.get("CRB_SCRATCH", "/path/to/scratch"), "vptq", f"{short}-{src}")
        hess_dir = args.hessian_dir or os.path.join(work, "hessians")
        inv_dir = os.path.join(work, "inv_hessians")
        hess_src = hess_dir
        n_layers = len(model.model.layers)
        tick = time.time()
        if not os.path.exists(os.path.join(hess_dir, f"{n_layers - 1}_down.pt")):
            from datautils import get_loaders
            print(f"Collecting Hessians: {args.dataset} {args.nsamples}x{args.seqlen} seed "
                  f"{args.seed} -> {hess_dir}", flush=True)
            trainloader, _ = get_loaders(args.dataset, nsamples=args.nsamples, seed=args.seed,
                                         seqlen=args.seqlen, model=args.model)
            vb.collect_hessians(model, trainloader, dev, hess_dir, model_type)
            del trainloader
        if not os.path.exists(os.path.join(inv_dir, f"{n_layers - 1}_down.pt")):
            print(f"Inverse Hessians (upstream script) -> {inv_dir}", flush=True)
            vb.make_inv_hessians(hess_dir, inv_dir)
        if args.hessians_only:
            return
        os.makedirs(args.save_quantized or work, exist_ok=True)
        log_path = os.path.join(args.save_quantized or work, f"vptq_upstream_{tag}.log")
        layer_ids = [int(x) for x in args.layers.split(",")] if args.layers else None
        vb.quantize_model(model, model_type, hess_dir, inv_dir, cfg, args.device, log_path,
                          layer_ids=layer_ids)
        quant_time = time.time() - tick
        dense_pre = vb.dequant_all(model, dev)
        vb.pack(model, dev)
        dense_post = vb.dequant_all(model, dev)
        bad = [n for n in dense_pre if not torch.equal(dense_pre[n], dense_post[n])]
        assert not bad, f"pack round-trip mismatch: {bad[:5]}"
        print(f"VPTQ-PACK: {len(dense_pre)} linears, packed dequant == unpacked dequant (bitwise)",
              flush=True)
        del dense_pre
        rep = vb.vptq_bpw_report(model)
        if args.save_quantized:
            man = {"model": args.model, "method": "vptq", "vptq_config": tag, "cfg": cfg,
                   "upstream": "microsoft/VPTQ@algorithm 5a8dfb9", "hessian_dir": hess_dir,
                   "inv_hessian_dir": inv_dir, "calib": None if args.hessian_dir else
                   {"dataset": args.dataset, "nsamples": args.nsamples, "seqlen": args.seqlen,
                    "seed": args.seed},
                   "patches": os.environ.get("CRB_VPTQ_PATCHES", ""),
                   "quantization_time_s": quant_time, "bpw": rep}
            vb.save_packed(model, args.save_quantized, man)
            vb.save_dense_wq(dense_post, args.save_quantized)
            print(f"Saved packed VPTQ checkpoint -> {args.save_quantized}", flush=True)
            # reload from disk and verify before evaluating the restored model
            del model
            torch.cuda.empty_cache()
            model = get_model(args.model)
            vb.restore_packed(model, args.save_quantized)
            dense_disk = vb.dequant_all(model, dev)
            bad = [n for n in dense_post if not torch.equal(dense_post[n], dense_disk[n])]
            assert not bad, f"restore mismatch: {bad[:5]}"
            print(f"VPTQ-DECODE-CHECK: restored == in-memory for {len(dense_disk)}/"
                  f"{len(dense_post)} linears (bitwise)", flush=True)
            del dense_disk
        del dense_post

    rep = vb.vptq_bpw_report(model)
    if args.skip_eval:
        return
    vb.densify(model, vb.dequant_all(model, dev))
    model.eval()

    eval_flags = resolve_eval_flags(args, primary_dataset="wikitext2")
    short = args.model.rstrip("/").split("/")[-1]
    print(f"\n{'=' * 60}\nRESULT: VPTQ {tag} on {short}\n  measured bpw: {rep['bpw']:.4f}\n"
          f"  hessians: {hess_src}\n  quantization time: {quant_time:.1f}s\n"
          f"  PPL eval datasets: {eval_flags['ppl_datasets']} seqlen "
          f"{eval_flags['ppl_eval_seqlen'] or model.seqlen}\n{'=' * 60}", flush=True)
    evaluate_and_log_all(
        model, args.model, dev, method=f"vptq-{tag}", bpw=rep["bpw"], seed=args.seed,
        blocksize=0, salient_metric="", extra_params={"cfg": cfg, "hessians": hess_src},
        quantization_time_s=quant_time, ppl_datasets=eval_flags["ppl_datasets"],
        eval_mmlu=eval_flags["eval_mmlu"], eval_hellaswag=eval_flags["eval_hellaswag"],
        eval_arc=eval_flags["eval_arc"], ppl_eval_seqlen=eval_flags["ppl_eval_seqlen"],
        save_title_prefix=f"vptq_{tag}_{short}_seed{args.seed}",
        eval_tasks=eval_flags["eval_tasks"])


if __name__ == "__main__":
    main()
