"""FERN-v4 Semantic-Boundary Muon + AdamW Optimizer.

Key v4 upgrade over `a100_scaling_kit/src/muon_opt.py`:
  - Option `wh_in_muon=True` (default): routes 2D core entry operator (`core_wh` / `core_wx`) to
    **Muon with `weight_decay = 0.0`** (matching Prelude/Core per-element RMS `0.4*lr` and equalizing
    all singular directions via Newton-Schulz, ideal for learning multi-mode non-normal/rotational core
    transitions without AdamW top-1 rank bottleneck or weight-decay shrinkage!).
  - Option `wh_in_muon=False`: legacy AdamW (`wd=0.0`) control for direct Exp 0 A/B comparison.
  - All norms, embeddings, router_head, logit_scale_raw, biases -> `adam_nodecay (wd=0.0)`.
  - `short_conv` and optional `jepa_*` -> `adam_decay`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
from torch import nn

A100_SRC = Path(__file__).resolve().parent.parent / "a100_scaling_kit" / "src"
if str(A100_SRC) not in sys.path:
    sys.path.insert(0, str(A100_SRC))

from muon_opt import _apply_semantic_ns, _newton_schulz_5  # noqa: E402

_COMPILED_NS5 = None


def _run_semantic_ns_fast(buf: torch.Tensor, kind: str, n_heads: int, head_dim: int, steps: int) -> torch.Tensor:
    """CUDA-compiled Newton-Schulz fast path (exact parity with `_apply_semantic_ns`)."""
    if not buf.is_cuda:
        return _apply_semantic_ns(buf, kind, n_heads, head_dim, steps)
    global _COMPILED_NS5
    if _COMPILED_NS5 is None:
        _COMPILED_NS5 = torch.compile(_newton_schulz_5)
    if kind == "qkv":
        dq = n_heads * head_dim
        d = buf.size(1)
        kv_rows = buf.size(0) - dq
        n_kv = kv_rows // (2 * head_dim)
        dkv = n_kv * head_dim
        all_h = torch.cat((buf[:dq].view(n_heads, head_dim, d), buf[dq : dq + dkv].view(n_kv, head_dim, d), buf[dq + dkv :].view(n_kv, head_dim, d)), dim=0)
        return (_COMPILED_NS5(all_h, steps=steps) * (0.2 * math.sqrt(max(head_dim, d)))).reshape_as(buf)
    if kind == "wq":
        d = buf.size(1)
        return (_COMPILED_NS5(buf.view(n_heads, head_dim, d), steps=steps) * (0.2 * math.sqrt(max(head_dim, d)))).reshape_as(buf)
    if kind == "wkv":
        d = buf.size(1)
        n_kv = buf.size(0) // (2 * head_dim)
        return (_COMPILED_NS5(buf.view(2 * n_kv, head_dim, d), steps=steps) * (0.2 * math.sqrt(max(head_dim, d)))).reshape_as(buf)
    if kind == "wo":
        d = buf.size(0)
        per_h = buf.view(d, n_heads, head_dim).transpose(0, 1).contiguous()
        out = _COMPILED_NS5(per_h, steps=steps) * (0.2 * math.sqrt(max(d, head_dim)))
        return out.transpose(0, 1).contiguous().reshape_as(buf)
    if kind == "w13":
        d_ff = buf.size(0) // 2
        d = buf.size(1)
        return (_COMPILED_NS5(buf.view(2, d_ff, d), steps=steps) * (0.2 * math.sqrt(max(d_ff, d)))).reshape_as(buf)
    m, n = buf.shape
    return _COMPILED_NS5(buf.unsqueeze(0), steps=steps).squeeze(0) * (0.2 * math.sqrt(max(m, n)))


class SemanticMuonV4(torch.optim.Optimizer):
    """Semantic-Boundary Muon (with optional `core_wh`/`core_wx` in Muon `wd=0.0`) + AdamW."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 7.5e-4,
        muon_lr_mult: float = 2.0,
        weight_decay: float = 0.1,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
        wh_in_muon: bool = True,
        wh_lr_mult: float | None = None,
    ):
        n_heads = int(getattr(model, "n_heads", 8))
        d_model = int(getattr(model, "d_model", 512))
        head_dim = d_model // n_heads
        self.wh_in_muon = bool(wh_in_muon)

        muon_decay_buckets: dict[str, list[nn.Parameter]] = {
            "qkv": [],
            "wq": [],
            "wkv": [],
            "wo": [],
            "w13": [],
            "linear2d": [],
        }
        muon_nodecay: list[nn.Parameter] = []
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []

        core_entry_keys = ("core_wh", "core_wx", "adapt_h")
        adam_only_substrings = (
            "tok_emb",
            "lm_head",
            "router_head",
            "gate",
            "short_conv",
            "aux_",
            "jepa_",
        )

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_core_entry_2d = p.ndim == 2 and any(k in name for k in core_entry_keys)
            if is_core_entry_2d:
                if self.wh_in_muon:
                    muon_nodecay.append(p)
                else:
                    adam_nodecay.append(p)
                continue
            is_nodecay_scalar_or_emb = (
                p.ndim < 2
                or ("tok_emb" in name)
                or ("lm_head" in name)
                or ("router_head" in name)
            )
            if is_nodecay_scalar_or_emb:
                adam_nodecay.append(p)
                continue
            if p.ndim != 2 or any(sub in name for sub in adam_only_substrings):
                adam_decay.append(p)
                continue
            if name.endswith(".qkv.weight"):
                muon_decay_buckets["qkv"].append(p)
            elif name.endswith(".wq.weight"):
                muon_decay_buckets["wq"].append(p)
            elif name.endswith(".wkv.weight"):
                muon_decay_buckets["wkv"].append(p)
            elif name.endswith(".wo.weight"):
                muon_decay_buckets["wo"].append(p)
            elif name.endswith(".w13.weight"):
                muon_decay_buckets["w13"].append(p)
            else:
                muon_decay_buckets["linear2d"].append(p)

        param_groups: list[dict] = []
        for kind, params in muon_decay_buckets.items():
            if params:
                param_groups.append(
                    {
                        "params": params,
                        "lr": lr * muon_lr_mult,
                        "lr_mult": muon_lr_mult,
                        "weight_decay": weight_decay,
                        "use_muon": True,
                        "semantic_kind": kind,
                        "n_heads": n_heads,
                        "head_dim": head_dim,
                        "momentum": muon_momentum,
                        "ns_steps": ns_steps,
                        "group_name": f"muon_{kind}",
                    }
                )
        if muon_nodecay:
            w_mult = muon_lr_mult if wh_lr_mult is None else float(wh_lr_mult)
            param_groups.append(
                {
                    "params": muon_nodecay,
                    "lr": lr * w_mult,
                    "lr_mult": w_mult,
                    "weight_decay": 0.0,
                    "use_muon": True,
                    "semantic_kind": "linear2d",
                    "n_heads": n_heads,
                    "head_dim": head_dim,
                    "momentum": muon_momentum,
                    "ns_steps": ns_steps,
                    "group_name": "muon_core_entry_nodecay",
                }
            )
        if adam_decay:
            param_groups.append(
                {
                    "params": adam_decay,
                    "lr": lr,
                    "lr_mult": 1.0,
                    "weight_decay": weight_decay,
                    "use_muon": False,
                    "betas": adam_betas,
                    "eps": adam_eps,
                    "group_name": "adam_decay",
                }
            )
        if adam_nodecay:
            param_groups.append(
                {
                    "params": adam_nodecay,
                    "lr": lr,
                    "lr_mult": 1.0,
                    "weight_decay": 0.0,
                    "use_muon": False,
                    "betas": adam_betas,
                    "eps": adam_eps,
                    "group_name": "adam_nodecay",
                }
            )

        super().__init__(param_groups, defaults={})
        self.muon_param_count = sum(p.numel() for ps in muon_decay_buckets.values() for p in ps) + sum(
            p.numel() for p in muon_nodecay
        )
        self.core_entry_muon_count = sum(p.numel() for p in muon_nodecay)
        self.adam_decay_count = sum(p.numel() for p in adam_decay)
        self.adam_nodecay_count = sum(p.numel() for p in adam_nodecay)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                beta = group["momentum"]
                kind = group["semantic_kind"]
                n_heads = group["n_heads"]
                head_dim = group["head_dim"]
                ns_steps = group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    buf.mul_(beta).add_(g)
                    g_nest = g.add(buf, alpha=beta)
                    upd = _run_semantic_ns_fast(g_nest, kind, n_heads, head_dim, ns_steps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                buckets: dict[int, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    step_t = int(st["step"])
                    bkt = buckets.get(step_t)
                    if bkt is None:
                        bkt = ([], [], [], [])
                        buckets[step_t] = bkt
                    bkt[0].append(p)
                    bkt[1].append(p.grad)
                    bkt[2].append(st["exp_avg"])
                    bkt[3].append(st["exp_avg_sq"])
                for step_t, (ps, gs, ms, vs) in buckets.items():
                    # Fast fused multi-tensor AdamW via torch._foreach_* (exact parity, ~20x fewer kernel launches)
                    bc1 = 1.0 - beta1**step_t
                    bc2_sqrt = math.sqrt(1.0 - beta2**step_t)
                    torch._foreach_mul_(ms, beta1)
                    torch._foreach_add_(ms, gs, alpha=1.0 - beta1)
                    torch._foreach_mul_(vs, beta2)
                    torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
                    if wd != 0.0:
                        torch._foreach_mul_(ps, 1.0 - lr * wd)
                    denoms = torch._foreach_sqrt(vs)
                    torch._foreach_div_(denoms, bc2_sqrt)
                    torch._foreach_add_(denoms, eps)
                    torch._foreach_addcdiv_(ps, ms, denoms, value=-lr / bc1)
        return loss


__all__ = ["SemanticMuonV4"]
