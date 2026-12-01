"""K40 (lane J) - GLOBAL stage-3 codebook refinement by end-to-end KD.

Applied after the block-local stages (k31_block_tune -> k31_assign_tune).
Every earlier refinement is block-local; this stage tunes ALL fp8 codebook
levels of the whole network jointly against the FP teacher's output
distribution, so it can correct error accumulated across blocks.

Frozen (byte-identical): b0/b1 code planes, membership m, salient bitmap s,
meta JSON  => the honest (k29) rate is unchanged by construction.
Trained: the fp8-e4m3 levels cb[R, NG, 3, 4] (the element container has no
separate per-row scales). Slots bit-equal to their left neighbour in the source
(pads + collapsed reals) share ONE parameter, so the per-(row,group,partition)
distinct-level count can only stay or drop (asserted at write-out).

Objective: token-mean KL(p_teacher || p_student), full vocab, T=1, teacher =
pristine bf16 model (final hidden states cached once; frozen tied lm_head
applied on the fly). fp8 STE forward (k31 convention), fp8 projection at the
end. Activation checkpointing per decoder layer + chunked logits.

Settings were fixed a priori - see /path/to/scratch/logs/rerun/
k40-rationale.txt (Adam lr 1e-3 on the k31 relative delta, cosine, batch 4,
240 steps = 2 epochs of 480 seqs, held-out = 32 calib seqs, eval every 20,
patience 3, keep best incl. step 0).

Usage:
  CUDA_VISIBLE_DEVICES=MIG-... python -u kernels/pack/k40_global_cb_kd.py \
      --src <dump> [--out <dump>-gkd] [--smoke-steps N --no-write]
"""

import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

import k31_block_tune as K31  # noqa: E402

FP8 = torch.float8_e4m3fn
SUBLAYER_NAMES = K31.SUBLAYER_NAMES


def tie_map(cb_fp8):
    """[R,NG,3,4] fp8 -> uint8 [R,NG*3,4]: slot k -> canonical slot (first of
    its run of bit-equal adjacent slots)."""
    b = cb_fp8.view(torch.int8)
    R, NG, P, ks = b.shape
    tie = torch.zeros(R, NG, P, ks, dtype=torch.uint8)
    for k in range(1, ks):
        eq = b[..., k] == b[..., k - 1]
        tie[..., k] = torch.where(eq, tie[..., k - 1],
                                  torch.full_like(tie[..., k], k))
    return tie.reshape(R, NG * P, ks)


def adj_changes(cb_fp8):
    c = cb_fp8.to(torch.bfloat16).view(torch.int16)
    return (c[..., 1:] != c[..., :-1]).to(torch.int64).sum(-1)


class _STE(torch.autograd.Function):
    """forward: exact projected tensor (bit-exact, incl. signed zeros);
    backward: identity (straight-through)."""
    @staticmethod
    def forward(ctx, m, p):
        return p

    @staticmethod
    def backward(ctx, g):
        return g, None


class CBLinear(nn.Module):
    """W = fp8_STE(lev0 + scale * delta[tie])[group*12 + pc]; only delta
    trains. Memory-lean: pc (partition*4+code) stored as uint8 [R,NG,g]."""

    def __init__(self, sub):
        super().__init__()
        assert sub.ks == 4 and sub.tie_idx is None, sub.layer_name
        R, NG, g, C0 = sub.R, sub.NG, sub.g, sub.C_orig
        self.R, self.NG, self.g, self.C0 = R, NG, g, C0
        gcol = (torch.arange(C0) // g) * 12
        pc = (sub.idx - gcol.unsqueeze(0))
        assert int(pc.min()) >= 0 and int(pc.max()) < 12
        pcf = torch.zeros(R, NG * g, dtype=torch.uint8)
        pcf[:, :C0] = pc.to(torch.uint8)       # pad cols -> slot 0, sliced off
        self.register_buffer("pc", pcf.view(R, NG, g))
        self.register_buffer("lev0", sub.lev0.clone())
        self.register_buffer("scale", sub.scale.clone())
        self.register_buffer("tie", tie_map(sub.src_tensors["cb"]))
        self.delta = nn.Parameter(torch.zeros_like(sub.lev0))

    def master(self):
        d = self.delta.view(self.R, self.NG * 3, 4).gather(
            2, self.tie.long()).view(self.R, -1)
        return self.lev0 + self.scale * d

    def proj(self, m):
        """fp8-e4m3 projection; a level projected to zero keeps the SOURCE
        zero's sign bit (-0 vs +0 are value-identical but bit-distinct, and
        -0 + 0 = +0 would otherwise flip untouched levels)."""
        p = m.to(FP8).to(torch.float32)
        return torch.where(p == 0, self.lev0 * 0.0, p)

    def weight_bf16(self):
        m = self.master()
        lv = _STE.apply(m, self.proj(m).detach())
        W = lv.view(self.R, self.NG, 12).gather(2, self.pc.long())
        return W.view(self.R, self.NG * self.g)[:, :self.C0].to(torch.bfloat16)

    def forward(self, x):
        return F.linear(x, self.weight_bf16())

    @torch.no_grad()
    def final_cb(self):
        return self.proj(self.master()).to(FP8).view(self.R, self.NG, 3, 4).contiguous()


def kl_chunk(lm_w, hs, ht):
    ls = F.linear(hs, lm_w).float()
    lt = F.linear(ht, lm_w).float()
    lpt = F.log_softmax(lt, -1)
    return (lpt.exp() * (lpt - F.log_softmax(ls, -1))).sum()


def seq_kl(model, ids, h_teacher, chunk, grad):
    """Sum of token KL for one sequence (ids [1,S]); h_teacher [S,H] on dev."""
    hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    lm_w = model.lm_head.weight
    tot = 0.0
    for st in range(0, hs.shape[0], chunk):
        a, b = hs[st:st + chunk], h_teacher[st:st + chunk]
        if grad:
            tot = tot + checkpoint(kl_chunk, lm_w, a, b, use_reentrant=False)
        else:
            tot = tot + kl_chunk(lm_w, a, b)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=None, help="default <src>-gkd")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--nsamples", type=int, default=512)
    ap.add_argument("--n-heldout", type=int, default=32)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--logit-chunk", type=int, default=512)
    ap.add_argument("--smoke-steps", type=int, default=None,
                    help="stop after N steps (smoke test)")
    ap.add_argument("--smoke-heldout", type=int, default=None,
                    help="evaluate only the first N held-out seqs (smoke)")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out) if args.out else src + "-gkd"
    assert out != src
    K31.MODEL_NAME = K31.resolve_model(src, None)
    K31.set_layer_geometry(K31.MODEL_NAME)
    global SUBLAYER_NAMES
    SUBLAYER_NAMES = K31.SUBLAYER_NAMES   # Phi-3: fused names; else unchanged
    dev = torch.device(args.device)
    t0 = time.time()
    torch.manual_seed(0)
    print(f"K40: model={K31.MODEL_NAME} blocks={K31.N_BLOCKS} src={src}",
          flush=True)
    print("K40 config: " + json.dumps(vars(args)), flush=True)

    model, loader = K31.load_model_and_calib(dev, nsamples=args.nsamples)
    try:
        model.set_attn_implementation("sdpa")
        print("K40: attn = sdpa", flush=True)
    except Exception as e:  # pragma: no cover
        print(f"K40: sdpa unavailable ({e}); eager", flush=True)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(dev)
    ids_all = torch.cat([b[0] for b in loader], 0)          # [N, S]
    N, S = ids_all.shape
    n_tr = N - args.n_heldout
    H = model.config.hidden_size

    # --- teacher pass (pristine bf16) -> cached final hidden states --------
    model.eval()
    h_t = torch.empty(N, S, H, dtype=torch.bfloat16).pin_memory()
    with torch.no_grad():
        for i in range(N):
            h_t[i] = model.model(input_ids=ids_all[i:i + 1].to(dev),
                                 use_cache=False).last_hidden_state[0].cpu()
    print(f"K40: teacher hidden cached {tuple(h_t.shape)} "
          f"t={time.time() - t0:.0f}s", flush=True)

    # --- swap every quantized linear for a CBLinear ------------------------
    qlin = {}
    for bi in range(K31.N_BLOCKS):
        blk = model.model.layers[bi]
        for name in SUBLAYER_NAMES:
            lname = f"model.layers.{bi}.{name}"
            sub = K31.SublayerCodebook(src, lname, device="cpu")  # bitwise gate
            parent = blk
            parts = name.split(".")
            for p_ in parts[:-1]:
                parent = getattr(parent, p_)
            lin = getattr(parent, parts[-1])
            assert lin.bias is None and tuple(lin.weight.shape) == \
                (sub.R, sub.C_orig), lname
            ql = CBLinear(sub).to(dev)
            # sanity: CBLinear(delta=0) reproduces the dump's wq bitwise
            assert torch.equal(ql.weight_bf16().view(torch.int16).cpu(),
                               sub.wq.view(torch.int16)), lname
            setattr(parent, parts[-1], ql)
            qlin[lname] = ql
            del sub, lin
        torch.cuda.empty_cache()
    params = [q.delta for q in qlin.values()]
    print(f"K40: {len(qlin)} CBLinears, {sum(p.numel() for p in params)} "
          f"level params; mem={torch.cuda.memory_allocated(dev) / 2**30:.1f}G "
          f"t={time.time() - t0:.0f}s", flush=True)

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})

    ho_idx = list(range(n_tr, N))
    if args.smoke_heldout:
        ho_idx = ho_idx[:args.smoke_heldout]

    def heldout_kl():
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in ho_idx:
                tot += float(seq_kl(model, ids_all[i:i + 1].to(dev),
                                    h_t[i].to(dev), args.logit_chunk, False))
        model.train()
        return tot / (len(ho_idx) * S)

    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    gen = torch.Generator().manual_seed(0)
    order = []
    hist = []
    kl0 = heldout_kl()
    best = (kl0, 0)
    best_delta = None                      # None == source levels (step 0)
    bad = 0
    hist.append({"step": 0, "heldout_kl": kl0})
    print(f"K40: step 0 held-out KL {kl0:.5f} t={time.time() - t0:.0f}s",
          flush=True)
    model.train()
    stop_reason = "steps"
    n_steps = args.smoke_steps or args.steps
    for step in range(1, n_steps + 1):
        if len(order) < args.batch:
            order += torch.randperm(n_tr, generator=gen).tolist()
        sel, order = order[:args.batch], order[args.batch:]
        opt.zero_grad(set_to_none=True)
        lsum = 0.0
        for i in sel:
            l = seq_kl(model, ids_all[i:i + 1].to(dev), h_t[i].to(dev),
                       args.logit_chunk, True) / (S * args.batch)
            l.backward()
            lsum += float(l)
        gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        opt.step()
        sched.step()
        if lsum != lsum:
            raise RuntimeError(f"NaN loss at step {step}")
        print(f"K40 step {step:4d} train KL {lsum:.5f} gnorm {float(gn):.3e} "
              f"lr {sched.get_last_lr()[0]:.2e} t={time.time() - t0:.0f}s "
              f"mem_peak={torch.cuda.max_memory_allocated(dev) / 2**30:.1f}G",
              flush=True)
        if step % args.eval_every == 0 or step == n_steps:
            kl = heldout_kl()
            hist.append({"step": step, "heldout_kl": kl, "train_kl": lsum})
            if kl < best[0]:
                best = (kl, step)
                best_delta = [p.detach().to("cpu", copy=True) for p in params]
                bad = 0
            elif kl == hist[-2]["heldout_kl"]:
                pass   # bit-identical => no fp8 level has moved yet: not a
                       # failed eval (sub-quantum drift), patience not charged
            else:
                bad += 1
            print(f"K40: step {step} held-out KL {kl:.5f} (best {best[0]:.5f}"
                  f" @ {best[1]}, bad={bad})", flush=True)
            if bad >= args.patience:
                stop_reason = f"early-stop (patience {args.patience})"
                break
    print(f"K40: training done ({stop_reason}); best held-out KL "
          f"{best[0]:.5f} @ step {best[1]} (step0 {kl0:.5f}) "
          f"t={time.time() - t0:.0f}s", flush=True)

    with torch.no_grad():
        if best_delta is None:
            for p in params:
                p.zero_()
        else:
            for p, b in zip(params, best_delta):
                p.copy_(b.to(dev))
    if args.no_write:
        print("K40: --no-write; done.")
        return

    # --- write-out: only cb replaced; distinct counts must not increase ----
    os.makedirs(out, exist_ok=True)
    n_chg = n_tot = 0
    for lname, ql in qlin.items():
        cb = ql.final_cb().cpu()
        sub = K31.SublayerCodebook(src, lname, device="cpu")
        if bool((adj_changes(cb) > adj_changes(sub.src_tensors["cb"])).any()):
            raise RuntimeError(f"{lname}: distinct-level count increased")
        W = K31.write_tuned_layer(out, sub, cb)
        W_live = ql.weight_bf16().detach().cpu()
        assert torch.equal(W.view(torch.int16), W_live.view(torch.int16)), \
            lname
        n_chg += int((cb.view(torch.int8) !=
                      sub.src_tensors["cb"].view(torch.int8)).sum())
        n_tot += cb.numel()
    cmp = K31.byte_compare(src, out)
    with open(os.path.join(src, "manifest.json")) as f:
        man = json.load(f)
    man["k40_global_cb_kd"] = {
        "src_dir": src, "model": K31.MODEL_NAME, "config": vars(args),
        "rationale": "/path/to/scratch/logs/rerun/k40-rationale.txt",
        "objective": "token-mean KL(FP teacher || student), full vocab, T=1",
        "calib": f"wikitext2 nsamples={N} seed=0 seqlen={S}; train 0..{n_tr-1},"
                 f" held-out {n_tr}..{N-1}",
        "heldout_kl_step0": kl0, "best_heldout_kl": best[0],
        "best_step": best[1], "stop": stop_reason, "history": hist,
        "cb_slots_changed": n_chg, "cb_slots_total": n_tot,
        "byte_compare": cmp, "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print(f"K40: DONE -> {out}  cb slots changed {n_chg}/{n_tot} "
          f"wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
