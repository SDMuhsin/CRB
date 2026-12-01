"""QuIP# baseline runner (wraps upstream Cornell-RelaxML/quip-sharp via src/quip_bridge.py).

Stages (each resumable; all heavy outputs under --work):
  hess   Hessians: --hess_devset x --ctx RedPajama sequences (upstream sample_rp1t), QuIP# format.
         Skipped if --hessian_dir is given (e.g. relaxml/Hessians-Llama-2-7b-6144 for the sanity check).
  quant  upstream quantize_finetune_decoder_layer per block (E8P12, scale_override 0.9, within-block
         fine-tuning on a --devset_size RedPajama devset, ft_valid_size 128), checkpoint -> <work>/ckpt
  e2e    end-to-end fine-tuning of SU/SV, norms and LM head (finetune.finetune_susv_e2e loop), KD
         targets = softmax of the FP teacher; ONE change: the teacher is run per batch on the fly
         instead of caching [devset x ctx x vocab] fp32 probabilities (0.2-1 TB for these vocabs).
  eval   restore ckpt (+ e2e state) into the CRB-loaded model -> exact dense weights -> honest bpw
         -> evaluate_and_log_all (--full_eval / --eval_tasks / per-item recorder), as TQ / VPTQ.
"""
import argparse
import copy
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quip_bridge as qb  # noqa: E402


def load_hf(model_name, dtype="auto", attn="sdpa", **kw):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, attn_implementation=attn,
                                             low_cpu_mem_usage=True, **kw)
    m.config.use_cache = False
    return m.eval()


def devset_for(model_name, size, ctx, seed):
    from transformers import AutoTokenizer
    up = qb.load_upstream()
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    return up["data"].sample_rp1t(tok, size, ctx, 1)


def stage_hess(args, dev):
    out = os.path.join(args.work, "hessians")
    m = load_hf(args.model).to(dev)
    cache = os.path.join(args.work, f"hess_devset_{args.hess_devset}x{args.ctx}_s{args.seed}.pt")
    if os.path.exists(cache):
        ds = torch.load(cache)
    else:
        ds = devset_for(args.model, args.hess_devset, args.ctx, args.seed)
        torch.save(ds, cache)
    qb.collect_hessians(m, ds, dev, out, group_layers=args.hess_group)


def quant_args(args, save_path, hessian_path):
    return argparse.Namespace(
        seed=args.seed, num_cpu_threads=8, batch_size=args.fwd_bs, devset_size=args.devset_size,
        ctx_size=args.ctx, save_path=save_path, hessian_path=hessian_path, base_model=args.model,
        sigma_reg=1e-2, sigma_reg2=1e-2, incoh_mode="had", lora_rank=0, scale_override=0.9,
        resid_scale_override=-1, codebook="E8P12", quip_tune_iters=10, use_fp64=False, full_svd=False,
        no_use_buffered=False, rescale_WH=False, sample_proc=1, lowmem_ldlq=False,
        ft_lr=5e-5, ft_susv_lr=5e-4, ft_bs=4, ft_update_freq=2, ft_epochs=args.ft_epochs,
        ft_valid_freq=1, ft_valid_size=128, ft_early_stop=3, ft_train_mode=True, ft_grad_ckpt=False,
        save_pfx=save_path)   # == quantize_finetune_llama.py defaults (+ example.sh flags)


def stage_quant(args, dev):
    up = qb.load_upstream()
    ckpt = os.path.join(args.work, "ckpt")
    hdir = args.hessian_dir or os.path.join(args.work, "hessians")
    os.makedirs(ckpt, exist_ok=True)
    qa = quant_args(args, ckpt, hdir)
    if args.gpu_resident:   # whole FP model on the slice (host RAM is the bottleneck); same math
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", attn_implementation="sdpa",
                                                 device_map={"": dev}).eval()
        m.config.use_cache = False
    else:
        m = load_hf(args.model)
    native = next(m.parameters()).dtype
    # [P2] within-block FT autocast in the model's native dtype (upstream: fp16 for fp16 Llama)
    os.environ["CRB_QUIP_AMP"] = {torch.float16: "float16", torch.bfloat16: "bfloat16"}[native]
    print(f"quant: native dtype {native}, CRB_QUIP_AMP={os.environ['CRB_QUIP_AMP']}", flush=True)
    cb = up["codebook"].get_codebook("E8P12")
    cfg = {"quant_args": vars(qa), "model": args.model,
           "quip_params": {"lora_rank": 0, "rescale_WH": False, "codebook": "E8P12",
                           "codebook_version": cb.version, "codesz": cb.codesz,
                           "idx_dtype": str(cb.idx_dtype), "packsz": cb.packsz,
                           "pack_out": cb.pack_out, "resid_scale_override": -1}}
    torch.save(cfg, os.path.join(ckpt, "config.pt"))
    m.to(dev)
    kw = qb.capture_layer_kwargs(m, args.ctx, dev)
    if not args.gpu_resident:
        m.cpu()
    torch.cuda.empty_cache()
    dsf = os.path.join(args.work, "ft_devset.pt")
    if os.path.exists(dsf):     # resume: same devset
        ds = torch.load(dsf)
        assert ds.shape == (args.devset_size, args.ctx)
    else:
        ds = devset_for(args.model, args.devset_size, args.ctx, args.seed)
        torch.save(ds, dsf)
    torch.set_grad_enabled(False)
    qb.quantize_model(m, ds, kw, qa, dev, ckpt, resident=args.gpu_resident)


def stage_e2e(args, dev):
    """finetune_e2e_llama.main + finetune.finetune_susv_e2e (upstream loop: Adam on SU/SV (susv lr) and all
    other trainable params = norms + LM head (lr), soft-target CE to the FP teacher's softmax, GradScaler,
    update_freq accumulation, valid CE on the last 128 devset seqs each epoch, keep best, early stop 3).
    Changes (memory only, same math): teacher run per batch instead of caching [devset x ctx x vocab] probs;
    the CE is evaluated in sequence chunks (each chunk's logits recomputed in backward) -- mean over all
    positions identical to the single-shot loss; HF gradient checkpointing per decoder layer.
    Devset = the 384-seq quant devset (upstream e2e resamples with the same seed -> same sequences)."""
    from torch.utils.checkpoint import checkpoint
    up = qb.load_upstream()
    ckpt = os.path.join(args.work, "ckpt")
    out = os.path.join(args.work, "e2e_state.pt")
    ds = torch.load(os.path.join(args.work, "ft_devset.pt"))
    teacher = load_hf(args.model, device_map={"": dev})   # straight to GPU: low host RAM
    for p_ in teacher.parameters():
        p_.requires_grad = False
    native = next(teacher.parameters()).dtype
    th = None
    if args.e2e_teacher_cache:
        # 24 GB slice: the FP teacher's final (post-norm) hidden states for the devset are computed once
        # (as upstream computes orig_logits once) into a file-backed buffer; only the teacher LM head stays
        # on the GPU and the soft targets softmax(lm_head(h)) are formed per chunk -> identical targets.
        hs = teacher.config.hidden_size
        fn = os.path.join(args.work, "teacher_hidden.bin")
        th = torch.from_file(fn, shared=True, size=ds.numel() * hs, dtype=native).view(*ds.shape, hs)
        with torch.no_grad():
            for j in range(len(ds)):
                th[j] = teacher.model(ds[j:j + 1].to(dev)).last_hidden_state[0].cpu()
        head_w = teacher.lm_head.weight.detach().clone()
        del teacher
        torch.cuda.empty_cache()
        teacher = nn.Module()
        hdev = "cpu" if args.e2e_teacher_head_cpu else dev   # memory only: soft targets computed on CPU
        teacher.lm_head = nn.Linear(head_w.shape[1], head_w.shape[0], bias=False, device=hdev, dtype=native)
        teacher.lm_head.weight.data.copy_(head_w)
        teacher.lm_head.weight.requires_grad = False
        del head_w
        print(f"E2E teacher hidden cached -> {fn}; teacher body freed", flush=True)
    # memory only: with the teacher cache the GPU is free here -> load the dense student straight to the GPU
    # (each dense block is replaced by its quantized module during build) instead of staging it in host RAM
    student = load_hf(args.model, device_map={"": dev}) if th is not None else load_hf(args.model)
    qb.build_quant_model(student, ckpt, train_mode=True, grad_ckpt=False, lmhead=False)
    for n, mod in qb.quip_modules(student).items():
        mod.SU = nn.Parameter(mod.SU.float(), requires_grad=True)
        mod.SV = nn.Parameter(mod.SV.float(), requires_grad=True)
    student.float()
    tied = student.lm_head.weight is student.model.embed_tokens.weight
    if not tied:   # upstream: input embeddings computed outside the tuned model (not trained)
        student.model.embed_tokens.weight.requires_grad = False
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.config.use_cache = False
    student.train()
    student.to(dev)
    susv, params = up["utils"].extract_susv_params(student)
    print(f"E2E trainable: {len(susv)} SU/SV tensors, {len(params)} other "
          f"({sum(p_.numel() for p_ in params)/1e6:.1f}M params), tied={tied}", flush=True)
    a = argparse.Namespace(ft_lr=args.e2e_lr, ft_susv_lr=args.e2e_susv_lr)
    emb, cpu_master, cpu_opt = None, None, None
    if args.e2e_embed_adam_cpu:
        # memory only (ZeRO-offload style): the (tied) embedding/LM-head keeps its fp32 weight + grad on the GPU,
        # but its Adam moments and fp32 master live on the CPU. Adam is elementwise per parameter, so splitting it
        # out of the upstream param group (same lr / betas / eps) is the same update; GradScaler semantics kept
        # (same inv-scale, a non-finite grad anywhere skips the whole step, scale update sees it).
        emb = student.lm_head.weight
        params = [p_ for p_ in params if p_ is not emb]
        cpu_master = nn.Parameter(emb.detach().cpu().clone())
        cpu_opt = torch.optim.Adam([cpu_master], lr=args.e2e_lr)
    optim = up["utils"].get_susv_adam(susv, params, a)
    nval = 128
    tr, va = ds[:len(ds) - nval], ds[len(ds) - nval:]
    amp = torch.float16 if native == torch.float16 else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    softcap = getattr(student.config, "final_logit_softcapping", None)
    CH = args.e2e_chunk

    def head(m, h):
        o = m.lm_head(h)
        if softcap:
            o = torch.tanh(o / softcap) * softcap
        return o

    def chunk_ce(h, tprob):
        o = head(student, h).float()
        return nn.functional.cross_entropy(o.view(-1, o.shape[-1]), tprob.view(-1, tprob.shape[-1]),
                                           reduction="sum")

    def ce_loss(x, grad, rows=None):
        x = x.to(dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp):
            if th is not None:
                ht = th[rows][:, :-1]
                if not args.e2e_teacher_head_cpu:
                    ht = ht.to(dev)
            else:
                ht = teacher.model(x).last_hidden_state[:, :-1]
        with torch.autocast(device_type="cuda", dtype=amp):
            hs = student.model(x).last_hidden_state[:, :-1]
            npos = hs.shape[0] * hs.shape[1]
            tot = 0.0
            for c in range(0, hs.shape[1], CH):
                with torch.no_grad():
                    if th is not None and args.e2e_teacher_head_cpu:
                        # 2-D GEMM (same math as head(); a 3-D input takes a CPU bmm path that copies the
                        # transposed 1.3 GB head on every call -> 20x slower)
                        hc = ht[:, c:c + CH]
                        o = nn.functional.linear(hc.reshape(-1, hc.shape[-1]).contiguous(),
                                                 teacher.lm_head.weight).view(*hc.shape[:-1], -1)
                        if softcap:
                            o = torch.tanh(o / softcap) * softcap
                        tp = o.float().softmax(dim=-1).to(dev)
                    else:
                        tp = head(teacher, ht[:, c:c + CH]).float().softmax(dim=-1)
                if grad:
                    part = checkpoint(chunk_ce, hs[:, c:c + CH], tp, use_reentrant=False)
                else:
                    part = chunk_ce(hs[:, c:c + CH], tp)
                tot = tot + part
                del tp
        return tot / npos

    @torch.no_grad()
    def valid():
        student.eval()
        tot = 0.0
        for j in range(0, len(va), args.e2e_bs):
            r = torch.arange(len(tr) + j, min(len(tr) + j + args.e2e_bs, len(ds)))
            tot += ce_loss(va[j:j + args.e2e_bs], False, r).item()
        student.train()
        return tot / ((len(va) + args.e2e_bs - 1) // args.e2e_bs)

    def trainable_state():
        return {n: p_.detach().cpu().clone() for n, p_ in student.named_parameters() if p_.requires_grad}

    t0 = time.time()
    best = valid()
    best_sd = trainable_state()
    print(f"E2E initial valid CE {best:.6f} (amp={amp}, {time.time()-t0:.0f}s)", flush=True)
    worse = 0
    g = torch.Generator().manual_seed(args.seed)
    for ep in range(args.e2e_epochs):
        perm = torch.randperm(len(tr), generator=g)
        nb = (len(tr) + args.e2e_bs - 1) // args.e2e_bs
        for b in range(nb):
            r = perm[b * args.e2e_bs:(b + 1) * args.e2e_bs]
            loss = ce_loss(tr[r], True, r)
            scaler.scale(loss).backward()
            if b % args.e2e_update_freq == args.e2e_update_freq - 1 or b == nb - 1:
                if cpu_opt is not None:
                    scaler.unscale_(optim)
                    inv = scaler._scale.double().reciprocal().float()
                    emb.grad.mul_(inv)
                    bad = (~torch.isfinite(emb.grad).all()).float()
                    for t_ in scaler._per_optimizer_states[id(optim)]["found_inf_per_device"].values():
                        t_.add_(bad.to(t_.device))
                    scaler.step(optim)
                    if bad.item() == 0:
                        cpu_master.grad = emb.grad.detach().cpu()
                        cpu_opt.step()
                        with torch.no_grad():
                            emb.copy_(cpu_master.detach().to(dev))
                    cpu_master.grad = None
                    emb.grad = None
                else:
                    scaler.step(optim)
                scaler.update()
                optim.zero_grad()
            if ep == 0 and b == 1:
                print(f"E2E first 2 steps {time.time()-t0:.0f}s, max mem "
                      f"{torch.cuda.max_memory_allocated()/2**30:.1f} GiB", flush=True)
        v = valid()
        tag = "BETTER" if v < best else "WORSE"
        print(f"E2E epoch {ep} new loss {v:.6f} old loss {best:.6f} {tag} ({time.time()-t0:.0f}s)", flush=True)
        if v < best:
            best, best_sd, worse = v, trainable_state(), 0
        else:
            worse += 1
            if worse >= 3:
                break
    torch.save({"state": best_sd, "best_valid_ce": best, "tied": tied}, out)
    print(f"E2E saved {len(best_sd)} tensors -> {out}", flush=True)


def stage_eval(args, dev):
    from run_tesseraq import get_model
    from eval_utils import resolve_eval_flags, evaluate_and_log_all
    ckpt = os.path.join(args.work, "ckpt")
    model = get_model(args.model)
    native = next(model.parameters()).dtype
    qb.build_quant_model(model, ckpt, train_mode=False, lmhead=False)
    tag = "quip-noft-e2e" if args.no_e2e else "quip"
    e2e = os.path.join(args.work, "e2e_state.pt")
    if not args.no_e2e:
        st = torch.load(e2e, map_location="cpu", weights_only=False)["state"]
        sd = model.state_dict()
        for k, v in st.items():
            if k in sd:
                sd[k].copy_(v.to(sd[k].dtype))
            else:   # SU/SV became Parameters (same names)
                raise KeyError(k)
        print(f"E2E restore: {len(st)} tensors", flush=True)
    rep = qb.quip_bpw_report(model)
    n = qb.densify(model, dev)
    model.to(native)
    print(f"QUIP-DENSIFY: {n} quantized modules -> dense {native} Linear(s)", flush=True)
    with open(os.path.join(args.work, f"crb_bpw.json"), "w") as f:
        json.dump(rep, f, indent=1)
    if args.save_dense:
        torch.save({k: v for k, v in model.state_dict().items()}, args.save_dense)
    model.eval()
    if args.sanity_ppl:
        return upstream_ppl(model, args.model, dev, args.ctx)
    flags = resolve_eval_flags(args, primary_dataset="wikitext2")
    short = args.model.rstrip("/").split("/")[-1]
    print(f"\n{'=' * 60}\nRESULT: QuIP# E8P12 ({tag}) on {short}\n  measured bpw: {rep['bpw']:.4f}\n"
          f"  work: {args.work}\n{'=' * 60}", flush=True)
    evaluate_and_log_all(
        model, args.model, dev, method=f"quip#-E8P12-{tag}", bpw=rep["bpw"], seed=args.seed,
        blocksize=0, salient_metric="", extra_params={"work": args.work},
        quantization_time_s=0.0, ppl_datasets=flags["ppl_datasets"],
        eval_mmlu=flags["eval_mmlu"], eval_hellaswag=flags["eval_hellaswag"],
        eval_arc=flags["eval_arc"], ppl_eval_seqlen=flags["ppl_eval_seqlen"],
        save_title_prefix=f"quip_{tag}_{short}_seed{args.seed}", eval_tasks=flags["eval_tasks"])


@torch.no_grad()
def upstream_ppl(model, model_name, dev, seqlen):
    """quip-sharp eval/eval_ppl.py loop (wikitext2 + GPTQ c4, seed 0, ctx=seqlen) on the dense model."""
    import random
    up = qb.load_upstream()
    from lib.utils import gptq_data_utils
    model.to(dev)
    res = {}
    for ds in ("wikitext2", "c4"):
        random.seed(0)
        torch.random.manual_seed(0)
        tok = gptq_data_utils.get_test_tokens(ds, seed=0, seqlen=seqlen, model=model_name)
        ns = tok.numel() // seqlen
        tok = tok[0, :seqlen * ns].view(ns, seqlen)
        lf = torch.nn.CrossEntropyLoss()
        acc = 0.0
        for i in range(ns):
            x = tok[i].to(dev).view(1, -1)
            o = model(x, use_cache=False).logits
            acc += lf(o[:, :-1].float().reshape(-1, o.shape[-1]), x[:, 1:].reshape(-1)).item()
        res[ds] = float(torch.exp(torch.tensor(acc / ns)))
        print(f"UPSTREAM-PPL {ds} ctx{seqlen} n={ns}: {res[ds]:.4f}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--stage", required=True, choices=["hess", "quant", "e2e", "eval"])
    p.add_argument("--work", required=True)
    p.add_argument("--hessian_dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--hess_devset", type=int, default=6144)
    p.add_argument("--hess_group", type=int, default=9)
    p.add_argument("--devset_size", type=int, default=384)
    p.add_argument("--fwd_bs", type=int, default=8)
    p.add_argument("--ft_epochs", type=int, default=5)
    # e2e = quantize_llama/example.sh finetune_e2e_llama flags (+ its ft_lr/ft_susv_lr defaults)
    p.add_argument("--e2e_epochs", type=int, default=8)
    p.add_argument("--e2e_bs", type=int, default=1)
    p.add_argument("--e2e_update_freq", type=int, default=2)
    p.add_argument("--e2e_lr", type=float, default=1e-5)
    p.add_argument("--e2e_susv_lr", type=float, default=1e-4)
    p.add_argument("--no_e2e", action="store_true")
    p.add_argument("--e2e_teacher_cache", action="store_true", help="e2e on 24 GB: cache teacher final hidden")
    p.add_argument("--e2e_embed_adam_cpu", action="store_true", help="e2e: Adam state of tied embed on CPU")
    p.add_argument("--e2e_teacher_head_cpu", action="store_true", help="e2e: teacher LM head on CPU (memory only)")
    p.add_argument("--e2e_chunk", type=int, default=1024, help="CE sequence chunk (memory only)")
    p.add_argument("--sanity_ppl", action="store_true", help="upstream eval_ppl (wt2+c4 @ --ctx) only")
    p.add_argument("--save_dense", default=None)
    p.add_argument("--gpu_resident", action="store_true", help="quant: keep the FP model on the GPU")
    p.add_argument("--device", default="cuda:0")
    from eval_utils import add_eval_cli
    add_eval_cli(p)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    os.makedirs(args.work, exist_ok=True)
    print(f"run_quip {args.stage}: {json.dumps(vars(args))}", flush=True)
    {"hess": stage_hess, "quant": stage_quant, "e2e": stage_e2e, "eval": stage_eval}[args.stage](args, dev)


if __name__ == "__main__":
    main()
    hwm = [l for l in open("/proc/self/status") if l.startswith("VmHWM")]
    print("peak host RSS:", hwm[0].strip() if hwm else "?", flush=True)
