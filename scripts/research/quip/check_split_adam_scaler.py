import torch, copy
torch.manual_seed(0)
dev = "cpu"
def make():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 8))
    return m
def run(split, inject):
    m = make(); emb = m[1].weight; su = m[0].weight; others = [m[0].bias, m[1].bias]
    sc = torch.amp.GradScaler(dev, init_scale=2.**10, growth_interval=2)
    if split:
        opt = torch.optim.Adam([{'params': [su], 'lr': 1e-3}, {'params': others, 'lr': 1e-2}])
        master = torch.nn.Parameter(emb.detach().clone()); copt = torch.optim.Adam([master], lr=1e-2)
    else:
        opt = torch.optim.Adam([{'params': [su], 'lr': 1e-3}, {'params': others + [emb], 'lr': 1e-2}])
    g = torch.Generator().manual_seed(1)
    for step in range(8):
        x = torch.randn(4, 8, generator=g)
        loss = m(x).pow(2).mean()
        sc.scale(loss).backward()
        if step == inject:
            emb.grad[0, 0] = float('inf')
        if split:
            sc.unscale_(opt)
            inv = sc._scale.double().reciprocal().float()
            emb.grad.mul_(inv)
            bad = (~torch.isfinite(emb.grad).all()).float()
            for t in sc._per_optimizer_states[id(opt)]["found_inf_per_device"].values(): t.add_(bad)
            sc.step(opt)
            if bad.item() == 0:
                master.grad = emb.grad.detach().clone(); copt.step()
                with torch.no_grad(): emb.copy_(master.detach())
            master.grad = None; emb.grad = None
        else:
            sc.step(opt)
        sc.update(); opt.zero_grad()
    return [p.detach().clone() for p in m.parameters()], sc.get_scale()
for inj in (-1, 3):
    a, sa = run(False, inj); b, sb = run(True, inj)
    print("inject", inj, "maxdiff", max((x - y).abs().max().item() for x, y in zip(a, b)), "scales", sa, sb)
