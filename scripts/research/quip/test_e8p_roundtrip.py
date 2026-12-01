"""Round-trip test of the built kernels + upstream QuIP# on random W/H: quantize_linear's returned
hatW == QuantizedLinear forward (inference path & train_mode) == quip_bridge.dense_weight."""
import argparse, os, sys, tempfile, torch
sys.path.insert(0, "/path/to/CRB/src")
import quip_bridge as qb
up = qb.load_upstream()
torch.manual_seed(0)
dev = "cuda"
for (m, n, fused) in [(1024, 2560, False), (512, 9728, False), (768, 4096, True)]:
    X = torch.randn(8192, n) * torch.linspace(0.2, 3, n)
    H = (X.T @ X) / len(X); mu = X.mean(0)
    d = tempfile.mkdtemp()
    torch.save({"flatH": up["utils"].sym_to_flat(H - mu[:, None] * mu[None, :]), "mu": mu, "n": n, "ct": 8192}, f"{d}/h.pt")
    args = argparse.Namespace(use_fp64=False, rescale_WH=False, incoh_mode="had", lora_rank=0, sigma_reg=1e-2,
                              scale_override=0.9, resid_scale_override=-1, no_use_buffered=False,
                              lowmem_ldlq=False, quip_tune_iters=10, full_svd=False, save_pfx=d)
    cb = up["codebook"].get_codebook("E8P12")
    Ws = [torch.randn(m // 2, n), torch.randn(m // 2, n) * 2] if fused else [torch.randn(m, n)]
    up["quip"].quantize_linear(Ws, f"{d}/q.pt", f"{d}/h.pt", cb, args, dev)
    saved = torch.load(f"{d}/q.pt", weights_only=False)
    sh = (cb.codesz, cb.packsz, cb.pack_out, str(cb.idx_dtype), cb.version)
    for tm in (False, True):
        kw = dict(rank=0, rescale_WH=False, resid_scale_override=-1, bias=False, train_mode=tm, grad_ckpt=False)
        if fused:
            ql = up["FusedQuantizedLinear"](-1, [w.shape[0] for w in Ws], n, m, *sh, **kw)
            for i, s in enumerate(saved["scales"]): ql.fuse_scales[i].copy_(torch.as_tensor(s))
        else:
            ql = up["QuantizedLinear"](n, m, *sh, **kw)
        up["utils"].unpack_quip(ql, saved, up["codebook"].get_id("E8P12"), cb.codesz)
        ql = ql.to(dev)
        x = torch.randn(5, n, device=dev)
        y = ql(x.half()); y = torch.cat(y, -1) if isinstance(y, tuple) else y
        if not tm: Wd = qb.dense_weight(ql, dev)
        y2 = x @ Wd.T
        rel = ((y.float() - y2).norm() / y2.norm()).item()
        Wref = torch.cat(Ws).to(dev)
        err = ((Wd - Wref).norm() / Wref.norm()).item()
        bits = saved["Qidxs"].numel() * saved["Qidxs"].element_size() * 8 / (m * n)
        print(f"m={m} n={n} fused={fused} train_mode={tm}: |fwd-dense|/|dense|={rel:.2e}  "
              f"rel W err={err:.3f}  Qidxs bits/w={bits:.3f}", flush=True)
