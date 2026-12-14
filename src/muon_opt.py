"""Semantic-Boundary Muon + AdamW Hybrid Optimizer for S4 & Dense Transformers.

Implements K-046 / MiniMax M4 Forge V2.0 + Moonlight (2025) rules:
  1) 5-step quintic Newton-Schulz with RMS-matched scaling `0.2 * sqrt(max(m, n))` + decoupled WD.
  2) Per-parameter semantic boundaries via batched `torch.bmm` (infers per-layer `n_kv_heads` from
     parameter shape so heterogeneous Prelude GQA + Core MQA never crashes):
       - `qkv` `(d + 2*d_kv, d)` -> Q/K/V orthogonalized per head.
       - `wq` `(d, d)` -> per-head `(n_heads, head_dim, d)`.
       - `wkv` `(2*d_kv, d)` -> per-KV-head `(2*n_kv_heads, head_dim, d)`.
       - `wo` `(d, d)` -> per-head `(n_heads, d, head_dim)`.
       - `w13` `(2*d_ff, d)` -> split gate `w1` & up `w3` `(2, d_ff, d)`.
       - `w2` / other 2D trunk -> single 2D orthogonalization.
  3) Mandatory AdamW routing (NEVER Muon):
       - ALL gate/anchor/adapter projections (`gate_`, `x0_`, `adapter`).
       - `tok_emb`, `lm_head`, norms, biases, `logit_scale_raw` (`weight_decay = 0.0`).
       - `short_conv` and training-only `jepa_` / `aux_` heads.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _newton_schulz_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization over last two dims `(*, m, n)`."""
    orig_dtype = g.dtype
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(work_dtype)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    norm = x.float().square().sum(dim=(-2, -1), keepdim=True).sqrt().clamp(min=eps).to(work_dtype)
    x = x / norm
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        at = x @ x.transpose(-2, -1)
        b_mat = b * at + c * (at @ at)
        x = a * x + b_mat @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(orig_dtype)


def _apply_semantic_ns(buf: torch.Tensor, kind: str, n_heads: int, head_dim: int, steps: int) -> torch.Tensor:
    """Apply batched Newton-Schulz along exact semantic boundaries (infers per-param `n_kv_heads`)."""
    if kind == "qkv":
        dq = n_heads * head_dim
        d = buf.size(1)
        kv_rows = buf.size(0) - dq
        if kv_rows <= 0 or kv_rows % (2 * head_dim) != 0:
            raise ValueError(f"Invalid qkv shape {tuple(buf.shape)} for n_heads={n_heads}, head_dim={head_dim}")
        n_kv = kv_rows // (2 * head_dim)
        dkv = n_kv * head_dim
        q_m = buf[:dq].view(n_heads, head_dim, d)
        k_m = buf[dq : dq + dkv].view(n_kv, head_dim, d)
        v_m = buf[dq + dkv :].view(n_kv, head_dim, d)
        all_h = torch.cat((q_m, k_m, v_m), dim=0)
        scale = 0.2 * math.sqrt(max(head_dim, d))
        return (_newton_schulz_5(all_h, steps=steps) * scale).reshape_as(buf)
    if kind == "wq":
        d = buf.size(1)
        scale = 0.2 * math.sqrt(max(head_dim, d))
        return (_newton_schulz_5(buf.view(n_heads, head_dim, d), steps=steps) * scale).reshape_as(buf)
    if kind == "wkv":
        d = buf.size(1)
        if buf.size(0) % (2 * head_dim) != 0:
            raise ValueError(f"Invalid wkv shape {tuple(buf.shape)} for head_dim={head_dim}")
        n_kv = buf.size(0) // (2 * head_dim)
        scale = 0.2 * math.sqrt(max(head_dim, d))
        return (_newton_schulz_5(buf.view(2 * n_kv, head_dim, d), steps=steps) * scale).reshape_as(buf)
    if kind == "wo":
        d = buf.size(0)
        per_h = buf.view(d, n_heads, head_dim).transpose(0, 1).contiguous()
        scale = 0.2 * math.sqrt(max(d, head_dim))
        out = _newton_schulz_5(per_h, steps=steps) * scale
        return out.transpose(0, 1).contiguous().reshape_as(buf)
    if kind == "w13":
        d_ff = buf.size(0) // 2
        d = buf.size(1)
        scale = 0.2 * math.sqrt(max(d_ff, d))
        return (_newton_schulz_5(buf.view(2, d_ff, d), steps=steps) * scale).reshape_as(buf)
    m, n = buf.shape
    scale = 0.2 * math.sqrt(max(m, n))
    return _newton_schulz_5(buf.unsqueeze(0), steps=steps).squeeze(0) * scale


class SemanticMuonAdamW(torch.optim.Optimizer):
    """Unified optimizer combining Semantic-Boundary Muon (2D trunk) + AdamW (gates/emb/norm/aux)."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 5e-4,
        muon_lr_mult: float = 2.0,
        weight_decay: float = 0.1,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
        adam_betas: tuple[float, float] = (0.9, 0.95),
        adam_eps: float = 1e-8,
    ):
        n_heads = int(getattr(model, "n_heads", 8))
        d_model = int(getattr(model, "d_model", 512))
        head_dim = d_model // n_heads

        muon_buckets: dict[str, list[nn.Parameter]] = {
            "qkv": [],
            "wq": [],
            "wkv": [],
            "wo": [],
            "w13": [],
            "linear2d": [],
        }
        adam_decay: list[nn.Parameter] = []
        adam_nodecay: list[nn.Parameter] = []

        exclude_substrings = (
            "tok_emb",
            "lm_head",
            "gate",
            "x0_",
            "adapter",
            "adapt_h",
            "short_conv",
            "aux_",
            "jepa_",
        )

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_nodecay_2d = ("tok_emb" in name) or ("lm_head" in name) or ("adapt_h" in name)
            if is_nodecay_2d or p.ndim < 2:
                adam_nodecay.append(p)
                continue
            if p.ndim != 2 or any(sub in name for sub in exclude_substrings):
                adam_decay.append(p)
                continue
            if name.endswith(".qkv.weight"):
                muon_buckets["qkv"].append(p)
            elif name.endswith(".wq.weight"):
                muon_buckets["wq"].append(p)
            elif name.endswith(".wkv.weight"):
                muon_buckets["wkv"].append(p)
            elif name.endswith(".wo.weight"):
                muon_buckets["wo"].append(p)
            elif name.endswith(".w13.weight"):
                muon_buckets["w13"].append(p)
            else:
                muon_buckets["linear2d"].append(p)

        param_groups: list[dict] = []
        for kind, params in muon_buckets.items():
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
                }
            )

        super().__init__(param_groups, defaults={})
        self.muon_param_count = sum(p.numel() for ps in muon_buckets.values() for p in ps)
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
                    upd = _apply_semantic_ns(g_nest, kind, n_heads, head_dim, ns_steps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["exp_avg"], st["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**t
                    bc2_sqrt = math.sqrt(1.0 - beta2**t)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    # In-place div_/add_ avoids allocating a second FP32 tok_emb copy
                    denom = v.sqrt()
                    denom.div_(bc2_sqrt).add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)
        return loss
