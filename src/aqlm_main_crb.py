"""Launcher for the UNMODIFIED-algorithm upstream AQLM calibration (Vahe1994/AQLM main.py).

Upstream: https://github.com/Vahe1994/AQLM @ e79a896 (clone: /path/to/scratch/baselines2/temp/AQLM,
symlinked as /path/to/CRB/temp/AQLM) + compat patch
scripts/research/aqlm/aqlm_upstream_C1_hf5_compat.patch (kwarg plumbing for transformers 5.x only).

This file only:
  * puts the upstream repo on sys.path and runs upstream main.main() with the given argv
    (so the CLI is exactly the upstream one, e.g. the README 2-bit command);
  * Gemma-3 only: installs src/gemma3_compat.install_layer_type_fix on the loaded model, because
    upstream main.py captures decoder-layer kwargs once at layer 0 (a sliding-window layer) and
    replays them into every layer; the fix swaps in the global RoPE / full causal mask for the
    global-attention layers (no-op for all other archs and for normal full-model forwards).
    Upstream torch.save(layer) cannot pickle that hook closure, so for the duration of each
    torch.save the hooks are detached and re-attached right after (saved layers are hook-free).
Nothing here touches the quantization math.
"""
import os
import sys

AQLM_SRC = os.environ.get("CRB_AQLM_SRC", "/path/to/scratch/baselines2/temp/AQLM")
CRB_SRC = os.path.dirname(os.path.abspath(__file__))


def main():
    sys.path.insert(0, AQLM_SRC)
    os.chdir(AQLM_SRC)
    import torch
    import main as aqlm_main  # upstream
    assert os.path.realpath(aqlm_main.__file__).startswith(os.path.realpath(AQLM_SRC))

    orig_get_model = aqlm_main.get_model

    def get_model(*a, **k):
        model = orig_get_model(*a, **k)
        if model.config.model_type == "gemma3_text":
            sys.path.insert(0, CRB_SRC)
            from gemma3_compat import install_layer_type_fix
            install_layer_type_fix(model)
        return model

    aqlm_main.get_model = get_model

    orig_save = torch.save

    def save(obj, *a, **k):
        if not isinstance(obj, torch.nn.Module):
            return orig_save(obj, *a, **k)
        stash = []
        for m in obj.modules():
            if m._forward_pre_hooks:
                stash.append((m, dict(m._forward_pre_hooks), dict(m._forward_pre_hooks_with_kwargs)))
                m._forward_pre_hooks.clear()
                m._forward_pre_hooks_with_kwargs.clear()
        try:
            return orig_save(obj, *a, **k)
        finally:
            for m, h, hk in stash:
                m._forward_pre_hooks.update(h)
                m._forward_pre_hooks_with_kwargs.update(hk)

    torch.save = save
    print(f"CRB-AQLM launcher: upstream={AQLM_SRC} argv={sys.argv[1:]}", flush=True)
    aqlm_main.main()


if __name__ == "__main__":
    main()
