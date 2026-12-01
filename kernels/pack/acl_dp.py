"""Lane CB-design (phase 2): fp8-exact globally optimal scalar codebook design
for DOML's ACL-DP codebook mode (--cb-design acl-dp).

dp_fp8: per row, the globally optimal K-level weighted scalar quantizer with
levels RESTRICTED to the fp8-e4m3 grid and the nearest-level encoder, by exact
dynamic programming over the grid values inside each row's hull (plus one grid
value beyond each end). Ported verbatim from the phase-1 simulator
(/path/to/scratch/lane_cbdesign/sim/sim_cb.py), where it was verified against
brute force (90/90 cases).
"""
import torch

_GRIDS = {}


def _fp8_grid(device):
    key = str(device)
    if key not in _GRIDS:
        a = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        _GRIDS[key] = torch.unique(a[torch.isfinite(a)]).sort().values.to(device)
    return _GRIDS[key]


@torch.no_grad()
def dp_fp8(X, M, wcol, K, fallback, chunk=192):
    """Globally optimal K-level weighted scalar quantizer per row with levels
    RESTRICTED to the fp8-e4m3 grid (exact DP over the grid; nearest-level
    encoder). X [R,n], M [R,n] bool, wcol [n] or [R,n]. Rows with fewer than K
    admissible grid points (or no members) keep `fallback`."""
    R, n = X.shape
    Wt = (wcol.view(1, -1).expand(R, n) if wcol.dim() == 1 else wcol) * M.float()
    big = torch.finfo(torch.float32).max
    lo = torch.where(M, X, torch.full_like(X, big)).min(1).values
    hi = torch.where(M, X, torch.full_like(X, -big)).max(1).values
    has = M.any(1)
    gl = _fp8_grid(X.device)
    # admissible: [prev_grid(lo), next_grid(hi)]
    ilo = (torch.searchsorted(gl, lo.contiguous(), right=True) - 1).clamp(0, len(gl) - 1)
    ihi = torch.searchsorted(gl, hi.contiguous(), right=False).clamp(0, len(gl) - 1)
    gsel_lo = int(ilo[has].min()) if has.any() else 0
    gsel_hi = int(ihi[has].max()) if has.any() else 0
    g = gl[gsel_lo:gsel_hi + 1].double()
    Mg = g.numel()
    out = fallback.clone()
    rows = torch.nonzero(has & ((ihi - ilo + 1) >= K)).flatten()
    mid = ((g.view(-1, 1) + g.view(1, -1)) / 2)               # [Mg,Mg]
    tri = torch.triu(torch.ones(Mg, Mg, dtype=torch.bool, device=X.device), 1)
    for c0 in range(0, rows.numel(), chunk):
        rr = rows[c0:c0 + chunk]
        r = rr.numel()
        xs, order = X[rr].double().sort(1)
        ws = Wt[rr].double().gather(1, order)
        z = torch.zeros(r, 1, dtype=torch.float64, device=X.device)
        S0 = torch.cat([z, ws.cumsum(1)], 1)
        S1 = torch.cat([z, (ws * xs).cumsum(1)], 1)
        S2 = torch.cat([z, (ws * xs * xs).cumsum(1)], 1)

        def rc(a, b, c):              # sum_{a<=t<b} w (x-c)^2
            return ((S2.gather(1, b) - S2.gather(1, a))
                    - 2 * c * (S1.gather(1, b) - S1.gather(1, a))
                    + c * c * (S0.gather(1, b) - S0.gather(1, a)))
        ic = torch.searchsorted(xs.contiguous(), g.view(1, -1).expand(r, -1).contiguous(), right=True)
        im = torch.searchsorted(xs.contiguous(), mid.reshape(1, -1).expand(r, -1).contiguous(), right=True)
        cg = g.view(1, -1).expand(r, -1)
        zero = torch.zeros_like(ic)
        nn_ = torch.full_like(ic, n)
        left = rc(zero, ic, cg)                                   # [r,Mg]
        right = rc(ic, nn_, cg)
        ici = ic.unsqueeze(2).expand(r, Mg, Mg).reshape(r, -1)
        icj = ic.unsqueeze(1).expand(r, Mg, Mg).reshape(r, -1)
        ci = g.view(-1, 1).expand(Mg, Mg).reshape(1, -1).expand(r, -1)
        cj = g.view(1, -1).expand(Mg, Mg).reshape(1, -1).expand(r, -1)
        seg = (rc(ici, im, ci) + rc(im, icj, cj)).view(r, Mg, Mg)
        seg = torch.where(tri.unsqueeze(0), seg, torch.full_like(seg, float("inf")))
        gi = torch.arange(Mg, device=X.device).view(1, -1) + gsel_lo
        adm = (gi >= ilo[rr].view(-1, 1)) & (gi <= ihi[rr].view(-1, 1))
        inf = torch.full_like(left, float("inf"))
        f = torch.where(adm, left, inf)
        segm = torch.where(adm.unsqueeze(2) & adm.unsqueeze(1), seg,
                           torch.full_like(seg, float("inf")))
        back = []
        for _k in range(1, K):
            cand = f.unsqueeze(2) + segm                         # [r,i,j]
            f, arg = cand.min(1)
            back.append(arg)
        tot = f + torch.where(adm, right, inf)
        j = tot.argmin(1)
        idx = [j]
        for arg in reversed(back):
            j = arg.gather(1, j.view(-1, 1)).squeeze(1)
            idx.append(j)
        idx = torch.stack(idx[::-1], 1)                          # ascending
        out[rr] = g[idx].float()
    return out
