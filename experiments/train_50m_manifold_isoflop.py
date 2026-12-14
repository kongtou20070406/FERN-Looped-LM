"""50M Strict Iso-FLOP Manifold Representation Arena + 5-Lens Diagnostics (FERN-v5 + GOAL.md).

Directly tests the two ultra-simple hypotheses jointly:
  (1) Minimal 2-line Dual-Bank core (`1P+4C+2D`, ZERO learned routers, ZERO external halting gates,
      ZERO TBPTT truncation!) + stationary light-loop LM training (`75% T=1 / 25% T in {2,4}`, `Tbar=1.50`)
      so recurrent models eat ~85% as many LM tokens as Dense 6L under exact FULL Iso-FLOP (including lm_head!).
  (2) Representation-manifold synergy with Readout AC-JEPA under ONE single scalar `lambda`:
      - `dense_6l_iso`         : 6L Dense ALiBi baseline (`24.78M` non-emb, `12.0 MB` KV).
      - `v5_bare_lightloop_iso`: Pure 2-line `1P+4C+2D` (`lambda=0`, no AC-JEPA, no manifold reg).
      - `v5_acjepa_sigreg_iso` : Readout AC-JEPA + Core `LeJEPA SIGReg` (isotropic Gaussian, 2511.08544).
      - `v5_acjepa_stp_iso`    : Readout AC-JEPA + Core local `STP` (geodesic tube, 2602.22617).
      - `v5_acjepa_c1disp_iso` : [OURS] Readout AC-JEPA + Core `C1 Chart-Closure + Spherical Dispersion`
                                 enforcing `F_theta(M) subseteq M` without forcing artificial white noise.

Every arm is X-rayed by a unified 5-Lens Representation & Dynamics Suite (`eval_5lens_diagnostics`):
  Lens 1: Spectral & Nonlinear Manifold (eRank, Participation Ratio, Anisotropy, Two-NN Intrinsic Dim)
  Lens 2: C1 Re-entry Chart Closure & Step Innovation (`T=1 -> 2 -> 4 -> 8 -> 16`) + Sequence Geodesic Cosine
  Lens 3: J-Lens Dual-Response Jacobian Sensitivity (`D_4 L12*` vs `FineWeb`)
  Lens 4: Frozen Ridge Linear-Probe Semantic Future World-Model (`Delta=4, 8` held-out R^2 & cosine)
  Lens 5: Frozen Ridge Linear-Probe Structural State Decodability (`D_4 L12*` & `S_4 L16*` OOD core states)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
_FERN_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_FERN_REPO_ROOT / 'src', _FERN_REPO_ROOT / 'experiments'):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_CAND_ROOTS = [
    _HERE.parent,
    _HERE / "experiments" / "20261204_s4_recurrent_lm_17m",
    _HERE.parent / "experiments" / "20261204_s4_recurrent_lm_17m",
]
for _r in _CAND_ROOTS:
    for _sub in ("fern_v5_dualbank_stage", "fern_v4_2_stage", "fern_v4_stage", "a100_scaling_kit/src"):
        _p = _r / _sub
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from acl_state_benchmarks import (  # noqa: E402
    build_acl_vocab,
    eval_group_prefix_frontier,
    eval_statebench_4tier,
    sample_group_prefix_batch,
    sample_statebench_batch,
)
from baselines import DenseMatchedLM  # noqa: E402
from data_pipeline import MemmapBlockSampler, TokenizerAdapter  # noqa: E402
from eval_frontier import (  # noqa: E402
    eval_fineweb_len_extrap,
    eval_fineweb_nll,
    eval_public_zero_shot,
)
from fern_v4 import chunked_linear_cross_entropy_v4  # noqa: E402
from fern_v5_dualbank import (  # noqa: E402
    FERNv5DualBankLM,
    _rms_norm_f32,
    c1_dispersive_loss,
    polar_dir_only_loss,
    polar_reg_loss,
    sacreg_spectral_loss,
    semantic_tube_loss,
    sigreg_isotropic_loss,
    spec_c1_dispersive_loss,
    wh_spectral_bandpass_loss,
)
from optim_v4 import SemanticMuonV4  # noqa: E402
from train_50m_dualbank_arena import (  # noqa: E402
    _patch_dense_middle_alibi_v4,
    eval_c01_d4_l12,
    prepare_fineweb_plus_finemath_shards,
)


# ---------------------------------------------------------------------------
# Zero-Gate 2-Point Direct Mixture Optimization (DMO, arXiv:2612.14712)
# ---------------------------------------------------------------------------
class _Chunked2PtDMO(torch.autograd.Function):
    """Memory-safe exact chunked 2-point DMO loss: -log((1-a)*p_1(y) + a*p_T(y)) with grad to z1, zT, weight."""

    @staticmethod
    def forward(
        ctx,
        z1: torch.Tensor,
        zT: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        alpha: float = 0.75,
        ignore_index: int = -100,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        orig_shape = z1.shape
        d = orig_shape[-1]
        x1 = z1.reshape(-1, d)
        xT = zT.reshape(-1, d)
        y = targets.reshape(-1)
        n = x1.size(0)
        cs = max(1, int(chunk_size))
        a = float(alpha)
        log_a = math.log(a)
        log_1ma = math.log(1.0 - a)

        if torch.is_autocast_enabled("cuda") and x1.is_cuda:
            mm_dtype = torch.get_autocast_dtype("cuda")
        else:
            mm_dtype = x1.dtype
        w_mm = weight.to(mm_dtype)

        total_loss = torch.zeros((), device=x1.device, dtype=torch.float32)
        total_valid = torch.zeros((), device=x1.device, dtype=torch.long)
        for s in range(0, n, cs):
            e = min(n, s + cs)
            yc = y[s:e]
            valid = yc != ignore_index
            if not valid.any():
                continue
            l1_c = F.cross_entropy(F.linear(x1[s:e].to(mm_dtype), w_mm).float(), yc, ignore_index=ignore_index, reduction="none")
            lT_c = F.cross_entropy(F.linear(xT[s:e].to(mm_dtype), w_mm).float(), yc, ignore_index=ignore_index, reduction="none")
            mix_c = -torch.logaddexp(log_1ma - l1_c, log_a - lT_c)
            if not valid.all():
                mix_c = torch.where(valid, mix_c, torch.zeros_like(mix_c))
            total_loss = total_loss + mix_c.sum()
            total_valid = total_valid + valid.sum()

        ctx.save_for_backward(x1, xT, weight, y, total_valid)
        ctx.alpha = a
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = cs
        ctx.orig_shape = orig_shape
        ctx.mm_dtype = mm_dtype
        return total_loss / total_valid.clamp_min(1).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x1, xT, weight, y, total_valid = ctx.saved_tensors
        a = ctx.alpha
        log_ratio = math.log(a) - math.log(1.0 - a)
        ignore_index = ctx.ignore_index
        cs = ctx.chunk_size
        mm_dtype = ctx.mm_dtype
        n = x1.size(0)
        w_dtype = weight.dtype
        x1_dtype = x1.dtype
        xT_dtype = xT.dtype
        w_mm = weight.to(mm_dtype)

        denom = total_valid.clamp_min(1).to(torch.float32)
        scale = grad_out.float() / denom

        grad_x1 = torch.empty_like(x1) if ctx.needs_input_grad[0] else None
        grad_xT = torch.empty_like(xT) if ctx.needs_input_grad[1] else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[2] else None

        for s in range(0, n, cs):
            e = min(n, s + cs)
            yc = y[s:e]
            valid = yc != ignore_index
            if not valid.any():
                if grad_x1 is not None:
                    grad_x1[s:e].zero_()
                if grad_xT is not None:
                    grad_xT[s:e].zero_()
                continue

            x1c = x1[s:e].to(mm_dtype)
            xTc = xT[s:e].to(mm_dtype)
            yc_safe = yc.clamp_min(0)
            valid_f = valid.to(torch.float32)

            logits1 = F.linear(x1c, w_mm).float()
            l1_c = torch.logsumexp(logits1, dim=-1) - logits1.gather(1, yc_safe.unsqueeze(1)).squeeze(1)
            logitsT = F.linear(xTc, w_mm).float()
            lT_c = torch.logsumexp(logitsT, dim=-1) - logitsT.gather(1, yc_safe.unsqueeze(1)).squeeze(1)

            rT = torch.sigmoid(log_ratio + l1_c - lT_c)
            r1 = 1.0 - rT

            # dL/d(logits1) = (r1 * valid_f * scale) * (softmax(logits1) - one_hot(y))
            p1 = F.softmax(logits1, dim=-1)
            del logits1
            if valid.all():
                p1.scatter_add_(1, yc_safe.unsqueeze(1), torch.full((e - s, 1), -1.0, device=x1.device, dtype=torch.float32))
                w1 = (r1 * scale).unsqueeze(-1)
            else:
                idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                p1[idx, yc_safe[idx]] -= 1.0
                w1 = (r1 * valid_f * scale).unsqueeze(-1)
            dlogits1 = (p1 * w1).to(mm_dtype)
            del p1
            if grad_x1 is not None:
                grad_x1[s:e] = (dlogits1 @ w_mm).to(x1_dtype)
            if grad_w is not None:
                grad_w.add_((dlogits1.t() @ x1c).float())
            del dlogits1

            # dL/d(logitsT) = (rT * valid_f * scale) * (softmax(logitsT) - one_hot(y))
            pT = F.softmax(logitsT, dim=-1)
            del logitsT
            if valid.all():
                pT.scatter_add_(1, yc_safe.unsqueeze(1), torch.full((e - s, 1), -1.0, device=x1.device, dtype=torch.float32))
                wT = (rT * scale).unsqueeze(-1)
            else:
                idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                pT[idx, yc_safe[idx]] -= 1.0
                wT = (rT * valid_f * scale).unsqueeze(-1)
            dlogitsT = (pT * wT).to(mm_dtype)
            del pT
            if grad_xT is not None:
                grad_xT[s:e] = (dlogitsT @ w_mm).to(xT_dtype)
            if grad_w is not None:
                grad_w.add_((dlogitsT.t() @ xTc).float())
            del dlogitsT

        gx1_out = grad_x1.reshape(ctx.orig_shape) if grad_x1 is not None else None
        gxT_out = grad_xT.reshape(ctx.orig_shape) if grad_xT is not None else None
        gw_out = grad_w.to(w_dtype) if grad_w is not None else None
        return gx1_out, gxT_out, gw_out, None, None, None, None


def chunked_2pt_dmo_loss(
    z1: torch.Tensor,
    zT: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    ignore_index: int = -100,
    chunk_size: int = 1024,
) -> torch.Tensor:
    return _Chunked2PtDMO.apply(z1, zT, weight, targets, alpha, ignore_index, chunk_size)


@torch.no_grad()
def eval_fineweb_dmo_mix(
    model: nn.Module,
    val_sampler: MemmapBlockSampler,
    alpha: float = 0.75,
    n_blocks: int = 24,
    batch_size: int = 8,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Popper diagnostic: test if T=1 and T=4 act as complementary experts vs monotone refinement."""
    model.eval()
    dev = device or next(model.parameters()).device
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda"))
    log_a, log_1ma = math.log(alpha), math.log(1.0 - alpha)
    s_l1 = s_l4 = s_mix = s_min = s_gain = s_loss = 0.0
    n_tok = n_better = n_worse = 0
    for x, y in val_sampler.iter_eval_blocks(n_blocks=n_blocks, batch_size=batch_size, device=dev):
        with amp:
            hm = model.forward_multi_depth(x, depths=(1, 4), compute_aux=False, return_core_states=False)
            z1 = hm[1].reshape(-1, hm[1].size(-1))
            z4 = hm[4].reshape(-1, hm[4].size(-1))
            yf = y.reshape(-1)
            w = model.lm_head.weight
            for s in range(0, yf.numel(), 1024):
                e = min(yf.numel(), s + 1024)
                l1 = F.cross_entropy(F.linear(z1[s:e], w).float(), yf[s:e], reduction="none")
                l4 = F.cross_entropy(F.linear(z4[s:e], w).float(), yf[s:e], reduction="none")
                lmix = -torch.logaddexp(log_1ma - l1, log_a - l4)
                lmin = torch.minimum(l1, l4)
                diff = l1 - l4  # >0 means T=4 improved over T=1
                better = diff > 0
                worse = diff < 0
                s_l1 += float(l1.sum().item())
                s_l4 += float(l4.sum().item())
                s_mix += float(lmix.sum().item())
                s_min += float(lmin.sum().item())
                s_gain += float(diff[better].sum().item())
                s_loss += float((-diff[worse]).sum().item())
                n_better += int(better.sum().item())
                n_worse += int(worse.sum().item())
                n_tok += int(e - s)
    d = max(1, n_tok)
    return {
        "nll_T1": round(s_l1 / d, 4),
        "nll_T4": round(s_l4 / d, 4),
        "nll_mix_a75": round(s_mix / d, 4),
        "nll_oracle_min": round(s_min / d, 4),
        "frac_T4_better": round(n_better / d, 4),
        "mean_gain_better": round(s_gain / max(1, n_better), 4),
        "mean_loss_worse": round(s_loss / max(1, n_worse), 4),
    }


# ---------------------------------------------------------------------------
# Full Honest FLOP Accounting (Includes Exact lm_head + no_grad Hinge / DMO + Aux)
# ---------------------------------------------------------------------------
def _param_breakdown(model: nn.Module, is_dense: bool) -> dict[str, int]:
    tot = sum(p.numel() for p in model.parameters())
    emb = model.tok_emb.weight.numel()
    ne = tot - emb
    if is_dense:
        return {
            "total": tot, "non_emb": ne, "core": 0, "coda": 0, "static": ne,
            "jepa": 0, "lm_head": emb, "n_layers": len(model.layers), "n_core": 0, "n_coda": 0,
        }
    core = sum(p.numel() for p in model.rec_layers.parameters())
    if getattr(model, "core_wh", None) is not None:
        core += sum(p.numel() for p in model.core_wh.parameters())
    coda = sum(p.numel() for p in model.coda.parameters())
    jepa = sum(p.numel() for n, p in model.named_parameters() if n.startswith("jepa_"))
    static = ne - core - jepa
    return {
        "total": tot, "non_emb": ne, "core": core, "coda": coda, "static": static,
        "jepa": jepa, "lm_head": emb,
        "n_layers": len(model.prelude) + len(model.rec_layers) + len(model.coda),
        "n_core": len(model.rec_layers), "n_coda": len(model.coda),
    }


def executed_pass_flops_full(
    pb: dict[str, int],
    is_dense: bool,
    d_model: int,
    batch_size: int,
    seq_len: int,
    think_steps: int,
    w_draft: int = 256,
    lm_head_tokens: int | None = None,
    has_nograd_l1_hinge: bool = False,
    has_grad_l1_dmo: bool = False,
    include_jepa: bool = False,
    manifold_aux: str = "none",
) -> float:
    """Exact executed training FLOPs (fwd+bwd) INCLUDING lm_head, no_grad hinge, AC-JEPA, and manifold regularizers."""
    toks = float(batch_size * seq_len)
    head_toks = toks if lm_head_tokens is None else float(lm_head_tokens)
    attn_1l_fwd = 2.0 * float(seq_len) * float(d_model)

    # Grad lm_head matmul (fwd + bwd = 6 * V * d per supervised token)
    head_flops = head_toks * 6.0 * float(pb["lm_head"])

    if is_dense or think_steps <= 1:
        body = toks * (6.0 * float(pb["static"] + pb["core"]) + 3.0 * float(pb["n_layers"]) * attn_1l_fwd)
        jepa_f = toks * (6.0 * float(pb["jepa"]) / 16.0) if (include_jepa and pb["jepa"] > 0) else 0.0
        reg_f = 0.0
        if manifold_aux == "sigreg":
            reg_f = 6.0 * min(toks, 1024.0) * float(d_model) * 64.0
        elif manifold_aux in ("c1disp", "spec_disp", "sigreg_c1", "polar", "dynpolar", "dynpolar_ortho", "polarband", "clean_dynpolar", "polarband_dir", "whband_polar", "polar_h1_only"):
            n_m = min(toks, 512.0)
            reg_f = 6.0 * (n_m * n_m * float(d_model))
        elif manifold_aux == "whband_only":
            reg_f = 2.0 * float(d_model) ** 3
        elif manifold_aux == "sacreg":
            n_m = min(toks, 1024.0)
            reg_f = 6.0 * (n_m * float(d_model) * float(d_model) + float(d_model) ** 3)
        elif manifold_aux == "stp":
            reg_f = 6.0 * 256.0 * float(d_model) * 4.0
        return body + head_flops + jepa_f + reg_f

    # Pass 1 (t=0): static + 1x core with full grad
    pass1 = 6.0 * float(pb["static"] + pb["core"]) + 3.0 * float(pb["n_layers"]) * attn_1l_fwd
    # Extra recurrent steps (t=1..T-1) with FULL BPTT (tbptt_steps=0)
    n_extra = max(0, int(think_steps) - 1)
    w_eff = float(seq_len if w_draft <= 0 else min(seq_len, w_draft))
    attn_dual_fwd = 2.0 * (float(seq_len) + w_eff) * float(d_model)
    extra = float(n_extra) * (6.0 * float(pb["core"]) + 3.0 * float(pb["n_core"]) * attn_dual_fwd)

    # Optional no_grad Coda + lm_head baseline (fwd only = 2x) OR grad Coda + lm_head for 2-pt DMO (fwd+bwd = 6x)
    hinge_f = 0.0
    if has_grad_l1_dmo:
        hinge_f = toks * (6.0 * float(pb["coda"] + pb["lm_head"]) + 3.0 * float(pb["n_coda"]) * attn_1l_fwd)
    elif has_nograd_l1_hinge:
        hinge_f = toks * (2.0 * float(pb["coda"] + pb["lm_head"]) + float(pb["n_coda"]) * attn_1l_fwd)

    jepa_f = toks * (6.0 * float(pb["jepa"]) / 16.0) if (include_jepa and pb["jepa"] > 0) else 0.0
    reg_f = 0.0
    if manifold_aux == "sigreg":
        reg_f = 2.0 * 6.0 * min(toks, 1024.0) * float(d_model) * 64.0
    elif manifold_aux == "innov_sigreg":
        reg_f = 6.0 * min(toks, 1024.0) * float(d_model) * 64.0
    elif manifold_aux in ("c1disp", "spec_disp", "sigreg_c1", "polar", "dynpolar", "dynpolar_ortho", "polarband", "clean_dynpolar", "polarband_dir", "whband_polar", "polar_h1_only"):
        n_m = min(toks, 512.0)
        reg_f = 6.0 * (n_m * n_m * float(d_model) + 2.0 * n_m * float(d_model) * float(d_model))
    elif manifold_aux == "whband_only":
        reg_f = 2.0 * float(d_model) ** 3
    elif manifold_aux == "sacreg":
        n_m = min(toks, 1024.0)
        reg_f = 2.0 * 6.0 * (n_m * float(d_model) * float(d_model) + float(d_model) ** 3)
    elif manifold_aux == "stp":
        reg_f = 6.0 * 256.0 * float(d_model) * 4.0
    return toks * (pass1 + extra) + head_flops + hinge_f + jepa_f + reg_f


# ---------------------------------------------------------------------------
# Arm Factory (Zero Routers, Zero TBPTT Truncation, Strict non_emb <= 24.78M)
# ---------------------------------------------------------------------------
def build_manifold_arm(arm: str, vocab_size: int, lr: float, device: torch.device, smoke: bool):
    d = 128 if smoke else 512
    h = 4 if smoke else 8
    kv_h = 2 if smoke else 4

    if arm == "dense_6l_iso":
        m: nn.Module = DenseMatchedLM(
            vocab_size=vocab_size, d_model=d, n_heads=h, d_ff=256 if smoke else 2176,
            conv_k=4, n_layers=4 if smoke else 6, n_kv_heads=kv_h,
        ).to(device)
        _patch_dense_middle_alibi_v4(m, start_idx=1 if smoke else 2, count=2)
        opt = SemanticMuonV4(m, lr=lr, muon_lr_mult=2.0, weight_decay=0.05, wh_in_muon=False)
        return m, opt, True, {"manifold_aux": "none", "use_jepa": False, "lam": 0.0}

    arm_cfgs = {
        "v5_bare_lightloop_iso": {"manifold_aux": "none", "use_jepa": False, "lam": 0.0, "t_pool": (1, 1, 1, 1, 1, 1, 2, 4)},
        "v5_acjepa_sigreg_iso": {"manifold_aux": "sigreg", "use_jepa": True, "lam": 0.10, "reg_scale": 1.0, "t_pool": (1, 1, 1, 1, 1, 1, 2, 4)},
        "v5_acjepa_stp_iso": {"manifold_aux": "stp", "use_jepa": True, "lam": 0.10, "reg_scale": 3.0, "t_pool": (1, 1, 1, 1, 1, 1, 2, 4)},
        "v5_acjepa_c1disp_iso": {"manifold_aux": "c1disp", "use_jepa": True, "lam": 0.10, "reg_scale": 1.0, "cw": 1.0, "t_pool": (1, 1, 1, 1, 1, 1, 2, 4)},
        # Round-2 refined arms: bottleneck 128-d AC-JEPA freeing +0.6M into trunk (non_emb=24.75M <= Dense 24.78M),
        # gentle lambda=0.04, 65% T=1 / 20% T=2 / 15% T=4 (Tbar=1.65), testing O(d)-invariant Spec-C1 vs gentle C1-Disp vs SIGReg+C1
        "v5_r2_bare_t65": {"manifold_aux": "none", "use_jepa": False, "lam": 0.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r2_c1disp_gentle": {"manifold_aux": "c1disp", "use_jepa": True, "lam": 0.04, "reg_scale": 1.0, "cw": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r2_spec_disp": {"manifold_aux": "spec_disp", "use_jepa": True, "lam": 0.04, "reg_scale": 1.0, "cw": 1.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r2_sigreg_c1hybrid": {"manifold_aux": "sigreg_c1", "use_jepa": True, "lam": 0.04, "reg_scale": 1.0, "cw": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Round-3 HASTE-inspired zero-extra-hyperparam lockstep lambda->0 cosine cooldown (removes 75-100% straitjacket!)
        "v5_r2_c1disp_anneal": {"manifold_aux": "c1disp", "use_jepa": True, "lam": 0.04, "anneal_lam": True, "reg_scale": 1.0, "cw": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r2_sigreg_c1_anneal": {"manifold_aux": "sigreg_c1", "use_jepa": True, "lam": 0.04, "anneal_lam": True, "reg_scale": 1.0, "cw": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Option-A single-variable round: Zero-Gate 2-pt DMO (lambda=0, 0 extra params) + exact 2x2 de-confound (C1-Disp only vs AC-JEPA only)
        "v5_r3_dmo2pt": {"manifold_aux": "none", "use_jepa": False, "lam": 0.0, "dmo_alpha": 0.75, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r3_c1disp_only": {"manifold_aux": "c1disp", "use_jepa": False, "lam": 0.04, "reg_scale": 1.0, "cw": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r3_acjepa_only": {"manifold_aux": "none", "use_jepa": True, "lam": 0.04, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Round-4 Beyond-SIGReg Minimal-Envelope Showdown (gradient-calibrated to ~1-2% of NTP @50M, matching SIGReg/C1-Disp!)
        "v5_r4_bare_diag": {"manifold_aux": "none", "use_jepa": False, "lam": 0.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r4_innov_sigreg": {"manifold_aux": "innov_sigreg", "use_jepa": True, "lam": 0.04, "reg_scale": 0.25, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r4_sacreg": {"manifold_aux": "sacreg", "use_jepa": True, "lam": 0.04, "reg_scale": 8.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r4_polar_jepa": {"manifold_aux": "polar", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Round-5 Recurrence-Native Regularizer Showdown: DynPolar (PolarReg on h_1 + recurrent innovation dh = h_T - sg(h_1)),
        # DynPolar+Ortho (adds M perp S sensory-workspace orthogonality + one-way sg(h_1) chart re-entry), & fair-calibrated SACReg
        "v5_r5_dynpolar": {"manifold_aux": "dynpolar", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r5_dynpolar_ortho": {"manifold_aux": "dynpolar_ortho", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "cw": 0.15, "ortho_w": 5.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r5_sacreg_fair": {"manifold_aux": "sacreg", "use_jepa": True, "lam": 0.04, "reg_scale": 2.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Round-6 Architectural Ceiling Test: Norm-Locked Cumulative Residual (deletes W_h, exact t=0 time-homogeneity!)
        # Replaces reset-to-x0 `x0 + r0 * W_h(u_h)` with `r0 * RMSNorm((1-beta)*u_h + beta*u_0)` + Round-5 winner DynPolar-Ortho
        # CPU-calibrated cw=0.015, ortho_w=10.0 so c1=1.0-2.6% & TOT_AUX=6.1-6.3% matches v5_r5_dynpolar_ortho (6.4%) instead of 25.8% straitjacket!
        "v6_cum_b0_t65": {"manifold_aux": "dynpolar_ortho", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "cw": 0.015, "ortho_w": 10.0, "r2_trunk": True, "state_mix": "cum_norm", "anchor_beta": 0.0, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v6_cum_b20_t65": {"manifold_aux": "dynpolar_ortho", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "cw": 0.015, "ortho_w": 10.0, "r2_trunk": True, "state_mix": "cum_norm", "anchor_beta": 0.20, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v6_cum_b20_bal": {"manifold_aux": "dynpolar_ortho", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "cw": 0.015, "ortho_w": 10.0, "r2_trunk": True, "state_mix": "cum_norm", "anchor_beta": 0.20, "t_pool": (1, 2, 4)},
        # Round-7 Strong-Inference Regularizer Variance Fix (strictly O(d)-invariant, ZERO mag_pen(dh), ZERO coordinate c1_ow!):
        #   - polarband:      PolarReg(h_1) ONLY + dead-zone spectral band-pass on W_h [0.20, 0.85] + AC-JEPA (leaves h_T & dh 100% free!)
        #   - clean_dynpolar: PolarReg(h_1) + direction-only dir_pen(dh) + gentle M perp S ortho (ow=2.0) + AC-JEPA (purges mag_pen & c1_ow!)
        #   - polarband_dir:  PolarReg(h_1) + dead-zone W_h band-pass [0.20, 0.85] + dir_pen(dh) + gentle ortho (ow=2.0) + AC-JEPA
        "v5_r7_polarband": {"manifold_aux": "polarband", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "band_w": 1500.0, "s_lo": 0.20, "s_hi": 0.85, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r7_clean_dynpolar": {"manifold_aux": "clean_dynpolar", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "ortho_w": 3.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r7_polarband_dir": {"manifold_aux": "polarband_dir", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "band_w": 1500.0, "s_lo": 0.20, "s_hi": 0.85, "ortho_w": 3.0, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Round-8 Clean 2x2 De-Confound with Wide Non-Intrusive Dead-Zone W_h Band-Pass [0.05, 1.50] (band_w=250):
        #   - whband_only:  ZERO extra params, ZERO AC-JEPA, ZERO PolarReg (pure 3-line O(d)-invariant W_h dead-zone!)
        #   - whband_polar: ZERO extra params, wide W_h band-pass + gentle 0.25*PolarReg(h_1) ONLY (isolates AC-JEPA!)
        #   - whband_jepa:  wide W_h band-pass + 128-d AC-JEPA ONLY (isolates PolarReg!)
        "v5_r8_whband_only": {"manifold_aux": "whband_only", "use_jepa": False, "lam": 0.04, "reg_scale": 0.15, "band_w": 250.0, "s_lo": 0.05, "s_hi": 1.50, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r8_whband_polar": {"manifold_aux": "whband_polar", "use_jepa": False, "lam": 0.04, "reg_scale": 0.15, "band_w": 250.0, "s_lo": 0.05, "s_hi": 1.50, "polar_w": 0.25, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r8_whband_jepa": {"manifold_aux": "whband_only", "use_jepa": True, "lam": 0.04, "reg_scale": 0.15, "band_w": 250.0, "s_lo": 0.05, "s_hi": 1.50, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        # Round-9 Ultimate Elegance Showdown ("重剑无锋，大巧不工"):
        # ZERO AC-JEPA, ZERO spectral loss, ZERO eigh, ZERO [s_lo, s_hi] magic numbers, ZERO 0.05 monotonic hinge!
        # Intrinsic well-conditioned orthogonal W_h via differentiable Newton-Schulz Polar factor:
        #   - iso_ortho:      W_h = gamma * Polar(U) (1 scalar gamma in (0, 1.5), cond === 1.000 ALWAYS, 100% pure NTP!)
        #   - gated_ortho:    W_h = Polar(U) * diag(g) (g_i in (0, 1.5), bounded spectrum by construction, 100% pure NTP!)
        #   - gated_ortho_p1: W_h = Polar(U) * diag(g) + ONLY gentle 0.25*PolarReg(h_1) (0 extra params, tests if eRank adds value!)
        "v5_r9_iso_ortho": {"manifold_aux": "none", "use_jepa": False, "lam": 0.0, "wh_param": "iso_ortho", "no_hinge": True, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r9_gated_ortho": {"manifold_aux": "none", "use_jepa": False, "lam": 0.0, "wh_param": "gated_ortho", "no_hinge": True, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
        "v5_r9_gated_ortho_p1": {"manifold_aux": "polar_h1_only", "use_jepa": False, "lam": 0.04, "reg_scale": 0.15, "polar_w": 0.25, "wh_param": "gated_ortho", "no_hinge": True, "r2_trunk": True, "t_pool": (1,)*13 + (2,)*4 + (4,)*3},
    }
    if arm not in arm_cfgs:
        raise ValueError(f"Unknown arm={arm!r}; valid={('dense_6l_iso', *arm_cfgs.keys())}")
    cfg = arm_cfgs[arm]
    r2 = bool(cfg.get("r2_trunk", False))

    m = FERNv5DualBankLM(
        kv_mode="dual_bank_live", w_draft=256, measure_norm=True,
        jepa_dim=(32 if smoke else 128) if r2 else None,
        state_mix=str(cfg.get("state_mix", "reset_wh")),
        anchor_beta=float(cfg.get("anchor_beta", 0.0)),
        wh_param=str(cfg.get("wh_param", "free")),
        vocab_size=vocab_size, d_model=d, n_heads=h,
        d_ff=256 if smoke else (2112 if r2 else 2048),
        core_d_ff=64 if smoke else (1472 if r2 else 1408), conv_k=4,
        n_prelude=1, n_core_layers=2 if smoke else 4, n_coda=1 if smoke else 2, n_kv_heads=kv_h,
        core_pos_enc="hybrid_damped_rope", router_mode="dense_all",
        tbptt_steps=0, aux_obj="ac_jepa" if cfg["use_jepa"] else "none", aux_loc="readout",
        core_init_scale=1.5, init_wh_scale=0.25,
    ).to(device)
    opt = SemanticMuonV4(m, lr=lr, muon_lr_mult=2.0, weight_decay=0.05, wh_in_muon=False)
    if m.core_wh is not None:
        wh_p = m.core_wh.weight
        for pg in opt.param_groups:
            pg["params"] = [p for p in pg["params"] if p is not wh_p]
        opt.add_param_group({
            "params": [wh_p], "lr": lr, "lr_mult": 1.0, "weight_decay": 0.003,
            "use_muon": False, "betas": (0.9, 0.95), "eps": 1e-8, "group_name": "adam_wh_mild",
        })
    return m, opt, False, cfg


# ---------------------------------------------------------------------------
# 5-Lens Representation & Dynamics Diagnostics Suite
# ---------------------------------------------------------------------------
def _spectral_and_2nn_metrics(z: torch.Tensor) -> dict[str, float]:
    """Compute eRank, Participation Ratio, Mean Pairwise |Cosine| Anisotropy, and Two-NN Intrinsic Dim."""
    zf = z.float()
    n, d = zf.shape
    zc = zf - zf.mean(dim=0, keepdim=True)
    # Covariance eigenvalues via SVD on centered (N, d)
    svals = torch.linalg.svdvals(zc)
    eigs = (svals.square() / max(1, n)).clamp(min=1e-12)
    p = eigs / eigs.sum()
    erank = float(torch.exp(-(p * p.log()).sum()).item())
    pr = float((eigs.sum().square() / eigs.square().sum()).item())

    # Subsample 512 points for pairwise cosine anisotropy & Two-NN intrinsic dimension
    m = min(512, n)
    zs = zf[:m]
    u = F.normalize(zs, dim=-1, eps=1e-6)
    cos_m = (u @ u.T).abs()
    aniso = float(((cos_m.sum() - float(m)) / max(1, m * (m - 1))).item())

    dist = torch.cdist(zs, zs, p=2.0)
    dist.fill_diagonal_(float("inf"))
    d2, _ = torch.topk(dist, k=2, dim=-1, largest=False)
    r1 = d2[:, 0].clamp(min=1e-6)
    r2 = d2[:, 1].clamp(min=1e-6)
    mu = (r2 / r1).clamp(min=1.0 + 1e-5)
    # Facco et al. (2017) MLE with 5% top-tail trim for outlier robustness
    log_mu = torch.sort(mu.log()).values
    k_trim = max(8, int(0.95 * m))
    id_2nn = float(1.0 / log_mu[:k_trim].mean().clamp(min=1e-6).item())
    return {
        "eRank": round(erank, 2),
        "PR": round(pr, 2),
        "anisotropy": round(aniso, 4),
        "id_2nn": round(id_2nn, 2),
    }


def _ridge_regression_probe(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor, alphas: tuple[float, ...] = (100.0, 1000.0, 5000.0, 20000.0, 100000.0)) -> dict[str, float]:
    """CV-tuned closed-form Ridge regression probe returning calibrated held-out R^2 and mean cosine similarity."""
    xf_tr = _rms_norm_f32(x_tr).float()
    xf_te = _rms_norm_f32(x_te).float()
    yf_tr = y_tr.float()
    yf_te = y_te.float()
    n_tr = xf_tr.size(0)
    n_va = max(8, n_tr // 5)
    xa, ya = xf_tr[:-n_va], yf_tr[:-n_va]
    xv, yv = xf_tr[-n_va:], yf_tr[-n_va:]
    xm_a, ym_a = xa.mean(dim=0, keepdim=True), ya.mean(dim=0, keepdim=True)
    d = xa.size(-1)
    eye = torch.eye(d, device=xa.device)
    xtx_a = (xa - xm_a).T @ (xa - xm_a)
    xty_a = (xa - xm_a).T @ (ya - ym_a)
    best_a, best_mse = alphas[0], float("inf")
    for a in alphas:
        w = torch.linalg.solve(xtx_a + a * eye, xty_a)
        mse = float(((xv - xm_a) @ w + ym_a - yv).square().mean().item())
        if mse < best_mse:
            best_mse, best_a = mse, a

    x_mean, y_mean = xf_tr.mean(dim=0, keepdim=True), yf_tr.mean(dim=0, keepdim=True)
    xc_tr, xc_te, yc_tr = xf_tr - x_mean, xf_te - x_mean, yf_tr - y_mean
    w = torch.linalg.solve(xc_tr.T @ xc_tr + best_a * eye, xc_tr.T @ yc_tr)
    pred = xc_te @ w + y_mean
    ss_res = (yf_te - pred).square().sum().item()
    ss_tot = (yf_te - yf_te.mean(dim=0, keepdim=True)).square().sum().clamp(min=1e-8).item()
    r2 = 1.0 - ss_res / ss_tot
    cos = float(F.cosine_similarity(pred, yf_te, dim=-1, eps=1e-6).mean().item())
    return {"r2": round(float(r2), 4), "cos": round(cos, 4), "alpha": best_a}


def _ridge_classification_probe(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor, n_classes: int, alphas: tuple[float, ...] = (1.0, 10.0, 100.0, 1000.0)) -> float:
    """CV-tuned closed-form Ridge one-hot linear classifier on RMS-normalized states returning held-out accuracy."""
    xf_tr = _rms_norm_f32(x_tr).float()
    xf_te = _rms_norm_f32(x_te).float()
    oh = F.one_hot(y_tr.long(), num_classes=n_classes).float()
    n_tr = xf_tr.size(0)
    n_va = max(8, n_tr // 5)
    xa, ya, yv_lbl = xf_tr[:-n_va], oh[:-n_va], y_tr[-n_va:].long()
    xv = xf_tr[-n_va:]
    xm_a, ym_a = xa.mean(dim=0, keepdim=True), ya.mean(dim=0, keepdim=True)
    d = xa.size(-1)
    eye = torch.eye(d, device=xa.device)
    xtx_a = (xa - xm_a).T @ (xa - xm_a)
    xty_a = (xa - xm_a).T @ (ya - ym_a)
    best_a, best_acc = alphas[0], -1.0
    for a in alphas:
        w = torch.linalg.solve(xtx_a + a * eye, xty_a)
        acc = float((((xv - xm_a) @ w + ym_a).argmax(dim=-1) == yv_lbl).float().mean().item())
        if acc > best_acc:
            best_acc, best_a = acc, a

    x_mean, oh_mean = xf_tr.mean(dim=0, keepdim=True), oh.mean(dim=0, keepdim=True)
    xc_tr, xc_te = xf_tr - x_mean, xf_te - x_mean
    w = torch.linalg.solve(xc_tr.T @ xc_tr + best_a * eye, xc_tr.T @ (oh - oh_mean))
    scores = xc_te @ w + oh_mean
    return round(float((scores.argmax(dim=-1) == y_te.long()).float().mean().item()), 4)


@torch.no_grad()
def _extract_core_and_readout(model: nn.Module, is_dense: bool, x: torch.Tensor, think_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(core_state, readout_hidden)` for Dense (layer 4 pre-coda, final out_norm) or FERN-v5 at `think_steps`."""
    if is_dense:
        h = model.tok_emb(x)
        h, _ = model.short_conv(h)
        mid_idx = max(0, len(model.layers) - 3)  # layer index 3 (4th of 6) = pre-2-layer-coda equivalent
        h_mid = h
        for i, lyr in enumerate(model.layers):
            h, _ = lyr(h)
            if i == mid_idx:
                h_mid = h
        z_out = model.out_norm(h)
        return h_mid, z_out

    x0, _, _, _ = model.encode_prelude(x)
    scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
    h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
    cur = h1
    for _ in range(max(0, think_steps - 1)):
        cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
    z_out, _ = model._run_coda(cur, return_hidden_only=True)
    return cur, z_out


@torch.no_grad()
def eval_5lens_diagnostics(
    model: nn.Module,
    is_dense: bool,
    val_sampler: MemmapBlockSampler,
    av: dict[str, Any],
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    """Comprehensive 5-Lens X-ray: Manifold Spectrum/ID, C1 Closure, J-Lens Dual-Response, Semantic & OOD State Probes."""
    model.eval()
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    # Collect held-out FineWeb validation blocks (2 disjoint splits of size 4x512 = 2048 tokens each)
    n_blk = 2 if smoke else 8
    bs = 2 if smoke else 4
    fw_xs = [xb for xb, _ in val_sampler.iter_eval_blocks(n_blocks=n_blk, batch_size=bs, device=device)]
    x_fw = torch.cat(fw_xs, dim=0)  # (N_seq, L)
    half_b = max(1, x_fw.size(0) // 2)
    x_fw_a, x_fw_b = x_fw[:half_b], x_fw[half_b:] if x_fw.size(0) > 1 else x_fw[:half_b]

    # --- LENS 1 & LENS 2: Spectral / 2NN ID + C1 Chart Closure + Sequence Geodesic Cosine ---
    t_grid = (1,) if is_dense else ((1, 4) if smoke else (1, 2, 4, 8, 16))
    lens1_core: dict[str, Any] = {}
    lens1_readout: dict[str, Any] = {}
    core_by_t: dict[int, torch.Tensor] = {}
    read_by_t: dict[int, torch.Tensor] = {}
    geodesic_seq: dict[str, float] = {}

    if is_dense:
        with amp:
            hc, zr = _extract_core_and_readout(model, True, x_fw_a, 1)
        core_by_t[1], read_by_t[1] = hc.float(), zr.float()
        lens1_core["T1"] = _spectral_and_2nn_metrics(hc.reshape(-1, hc.size(-1))[:2048])
        lens1_readout["T1"] = _spectral_and_2nn_metrics(zr.reshape(-1, zr.size(-1))[:2048])
        geodesic_seq["T1"] = round(float(1.0 - semantic_tube_loss(hc.float(), max_span=16, n_triples=256).item()), 4)
    else:
        with amp:
            x0, _, _, _ = model.encode_prelude(x_fw_a)
            scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
            h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
            cur = h1
            for t in range(1, max(t_grid) + 1):
                if t > 1:
                    cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
                if t in t_grid:
                    zr, _ = model._run_coda(cur, return_hidden_only=True)
                    core_by_t[t] = cur.float()
                    read_by_t[t] = zr.float()
                    if t in (1, 4, 16):
                        lens1_core[f"T{t}"] = _spectral_and_2nn_metrics(cur.reshape(-1, cur.size(-1))[:2048])
                        lens1_readout[f"T{t}"] = _spectral_and_2nn_metrics(zr.reshape(-1, zr.size(-1))[:2048])
                    if t in (1, 4):
                        geodesic_seq[f"T{t}"] = round(float(1.0 - semantic_tube_loss(cur.float(), max_span=16, n_triples=256).item()), 4)

    lens2_c1: dict[str, Any] = {"geodesic_cos_seq": geodesic_seq}
    if not is_dense and 1 in core_by_t:
        z1 = _rms_norm_f32(core_by_t[1]).reshape(-1, core_by_t[1].size(-1))[:1024]
        z1 = z1 - z1.mean(dim=0, keepdim=True)
        cov1 = (z1.T @ z1) / float(z1.size(0))
        cov1_norm = cov1.norm().clamp(min=1e-6)
        chart_drift: dict[str, float] = {}
        step_delta: dict[str, float] = {}
        prev_t = 1
        for t in sorted(core_by_t.keys()):
            if t == 1:
                continue
            zt = _rms_norm_f32(core_by_t[t]).reshape(-1, core_by_t[t].size(-1))[:1024]
            zt = zt - zt.mean(dim=0, keepdim=True)
            covt = (zt.T @ zt) / float(zt.size(0))
            chart_drift[f"T{t}"] = round(float(((covt - cov1).norm() / cov1_norm).item()), 4)
            rel_d = (core_by_t[t] - core_by_t[prev_t]).norm(dim=-1) / core_by_t[prev_t].norm(dim=-1).clamp(min=1e-6)
            step_delta[f"T{prev_t}_to_T{t}"] = round(float(rel_d.mean().item()), 4)
            prev_t = t
        lens2_c1["c1_chart_drift"] = chart_drift
        lens2_c1["step_rel_delta"] = step_delta

    # --- LENS 3: J-Lens Dual-Response Jacobian Sensitivity (FineWeb vs OOD D_4 L12*) ---
    lens3_jlens: dict[str, Any] = {}
    if not is_dense:
        orig_dtype = next(model.parameters()).dtype
        model.float()
        eps = 1e-3
        rng_j = np.random.default_rng(77012)
        x_d4, _ = sample_statebench_batch(av, "solvable", 16 if smoke else 32, 12, rng_j, device)
        j_ts = (2, 4) if smoke else (2, 4, 8)
        for dom_name, x_dom in (("fineweb", x_fw_a[:2, :128]), ("d4_L12", x_d4)):
            x0_d, _, _, _ = model.encode_prelude(x_dom)
            sc_d = [l.precompute_scales(torch.float32) for l in model.rec_layers]
            h1_d, kvs_d = model._first_pass_and_build_kvs(x0_d, None, sc_d)
            # Clean trajectory
            clean_h: dict[int, torch.Tensor] = {}
            cur_c = h1_d
            for t in range(2, max(j_ts) + 1):
                cur_c = model._step_rec(cur_c, x0_d, kvs_d, sc_d, orig_pos=None)
                if t in j_ts:
                    clean_h[t] = cur_c
            # Perturbed trajectory (3 random unit probes averaged)
            gains = {t: [] for t in j_ts}
            gen = torch.Generator(device=device).manual_seed(1234)
            for _ in range(3):
                v = torch.randn(h1_d.shape, generator=gen, device=device, dtype=torch.float32)
                v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                # Scale-normalized relative perturbation so Jacobian gain ||dh_T||/||dh_1|| is dimensionless!
                h1_norm = h1_d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                dh1 = eps * h1_norm * v
                cur_p = h1_d + dh1
                for t in range(2, max(j_ts) + 1):
                    cur_p = model._step_rec(cur_p, x0_d, kvs_d, sc_d, orig_pos=None)
                    if t in j_ts:
                        diff = (cur_p[:, -1:] - clean_h[t][:, -1:]) if dom_name == "d4_L12" else (cur_p - clean_h[t])
                        denom = (dh1[:, -1:].norm(dim=-1) if dom_name == "d4_L12" else dh1.norm(dim=-1)).clamp(min=1e-8)
                        gains[t].append(float((diff.norm(dim=-1) / denom).mean().item()))
            lens3_jlens[dom_name] = {f"T{t}": round(sum(gains[t]) / len(gains[t]), 4) for t in j_ts}
        t_ref = f"T{max(j_ts)}"
        fw_g = max(1e-6, lens3_jlens["fineweb"][t_ref])
        lens3_jlens["dual_response_ratio_d4_over_fw"] = round(lens3_jlens["d4_L12"][t_ref] / fw_g, 3)
        if orig_dtype != torch.float32:
            model.to(dtype=orig_dtype)

    # --- LENS 4: Frozen Ridge Semantic Future World-Model Probe (Delta=4, Delta=8) ---
    lens4_sem: dict[str, Any] = {}
    probe_ts = (1,) if is_dense else (1, 4)
    emb_w = model.tok_emb.weight.detach().float()
    for delta in (4, 8):
        if x_fw_a.size(1) <= delta + 4:
            continue
        # Target = mean token embedding of next `delta` tokens (model-independent semantic content target)
        # Wait: use fixed random projection of future token one-hots? Even better & model-independent:
        # project future token IDs via a FIXED seed random orthonormal matrix R (V, 64) identical across ALL arms!
        gen_r = torch.Generator(device="cpu").manual_seed(202700 + delta)
        r_proj = torch.randn((emb_w.size(0), 64), generator=gen_r, dtype=torch.float32).to(device) / math.sqrt(64.0)

        def _future_target(x_seq: torch.Tensor) -> torch.Tensor:
            e = r_proj[x_seq[:, 1:]]  # (B, L-1, 64)
            # Rolling average over `delta` future tokens
            return F.avg_pool1d(e.transpose(1, 2), kernel_size=delta, stride=1).transpose(1, 2)  # (B, L-delta, 64)

        yt_a = _future_target(x_fw_a)
        yt_b = _future_target(x_fw_b)
        n_pos = yt_a.size(1)
        stride = max(1, n_pos // 256)
        yt_a_f = yt_a[:, ::stride].reshape(-1, 64)[:1024]
        yt_b_f = yt_b[:, ::stride].reshape(-1, 64)[:1024]

        d_res: dict[str, Any] = {}
        for T in probe_ts:
            with amp:
                hc_a, zr_a = _extract_core_and_readout(model, is_dense, x_fw_a, T)
                hc_b, zr_b = _extract_core_and_readout(model, is_dense, x_fw_b, T)
            ca_f = hc_a[:, :n_pos:stride].reshape(-1, hc_a.size(-1))[:1024]
            cb_f = hc_b[:, :n_pos:stride].reshape(-1, hc_b.size(-1))[:1024]
            za_f = zr_a[:, :n_pos:stride].reshape(-1, zr_a.size(-1))[:1024]
            zb_f = zr_b[:, :n_pos:stride].reshape(-1, zr_b.size(-1))[:1024]
            d_res[f"T{T}_core"] = _ridge_regression_probe(ca_f, yt_a_f, cb_f, yt_b_f)
            d_res[f"T{T}_readout"] = _ridge_regression_probe(za_f, yt_a_f, zb_f, yt_b_f)
        lens4_sem[f"delta{delta}"] = d_res

    # --- LENS 5: Frozen Linear-Probe Structural State Decodability (OOD D_4 L12* & S_4 L16*, Core + Readout) ---
    lens5_struct: dict[str, Any] = {}
    n_p = 32 if smoke else 256
    struct_ts = (1,) if is_dense else ((1, 4) if smoke else (1, 4, 8))
    rng_s = np.random.default_rng(88123)
    xd4_tr, yd4_tr = sample_statebench_batch(av, "solvable", n_p, 12, rng_s, device)
    xd4_te, yd4_te = sample_statebench_batch(av, "solvable", n_p, 12, rng_s, device)
    d4_uniq = sorted(set(yd4_tr[:, 0].tolist()) | set(yd4_te[:, 0].tolist()))
    d4_map = {tid: i for i, tid in enumerate(d4_uniq)}
    cd4_tr = torch.tensor([d4_map[int(v)] for v in yd4_tr[:, 0].tolist()], device=device)
    cd4_te = torch.tensor([d4_map[int(v)] for v in yd4_te[:, 0].tolist()], device=device)
    d4_core_p, d4_read_p = {}, {}
    for T in struct_ts:
        with amp:
            h_tr, z_tr = _extract_core_and_readout(model, is_dense, xd4_tr, T)
            h_te, z_te = _extract_core_and_readout(model, is_dense, xd4_te, T)
        d4_core_p[f"T{T}"] = _ridge_classification_probe(h_tr[:, -1], cd4_tr, h_te[:, -1], cd4_te, len(d4_uniq))
        d4_read_p[f"T{T}"] = _ridge_classification_probe(z_tr[:, -1], cd4_tr, z_te[:, -1], cd4_te, len(d4_uniq))
    lens5_struct["d4_L12_core_linear_probe"] = d4_core_p
    lens5_struct["d4_L12_readout_linear_probe"] = d4_read_p

    xs4_tr, ys4_tr = sample_group_prefix_batch(av, "S4", n_p, 16, rng_s, device)
    xs4_te, ys4_te = sample_group_prefix_batch(av, "S4", n_p, 16, rng_s, device)
    s4_uniq = sorted(set(ys4_tr[:, -1].tolist()) | set(ys4_te[:, -1].tolist()))
    s4_map = {tid: i for i, tid in enumerate(s4_uniq)}
    cs4_tr = torch.tensor([s4_map[int(v)] for v in ys4_tr[:, -1].tolist()], device=device)
    cs4_te = torch.tensor([s4_map[int(v)] for v in ys4_te[:, -1].tolist()], device=device)
    s4_core_p, s4_read_p = {}, {}
    for T in struct_ts:
        with amp:
            h_tr, z_tr = _extract_core_and_readout(model, is_dense, xs4_tr, T)
            h_te, z_te = _extract_core_and_readout(model, is_dense, xs4_te, T)
        s4_core_p[f"T{T}"] = _ridge_classification_probe(h_tr[:, -1], cs4_tr, h_te[:, -1], cs4_te, len(s4_uniq))
        s4_read_p[f"T{T}"] = _ridge_classification_probe(z_tr[:, -1], cs4_tr, z_te[:, -1], cs4_te, len(s4_uniq))
    lens5_struct["s4_L16_core_linear_probe"] = s4_core_p
    lens5_struct["s4_L16_readout_linear_probe"] = s4_read_p

    # --- LENS 6: 4-Axis Deep Physical Probes (J^T Spectrum, Superposition/Outliers, M perp S Ortho, D_4 CCGP) ---
    lens6_phys: dict[str, Any] = {}
    # 6B: Superposition Sparsity, Excess Kurtosis & Massive Activation Outliers on raw pre-RMSNorm core states
    sup_out: dict[str, Any] = {}
    for tk_i in (1, 4):
        if tk_i not in core_by_t:
            continue
        raw = core_by_t[tk_i].float().reshape(-1, core_by_t[tk_i].size(-1))[:2048]
        d_f = float(raw.size(-1))
        mu_c = raw.mean(dim=0, keepdim=True)
        xc = raw - mu_c
        var_c = xc.square().mean(dim=0).clamp(min=1e-8)
        kurt = float((xc.pow(4).mean(dim=0) / var_c.square() - 3.0).mean().item())
        rms_all = float(raw.square().mean().sqrt().clamp(min=1e-8).item())
        p999 = float(torch.quantile(raw.abs().reshape(-1), 0.999).item())
        l1 = raw.abs().sum(dim=-1)
        l2 = raw.norm(dim=-1).clamp(min=1e-8)
        hoyer = float(((math.sqrt(d_f) - (l1 / l2)) / max(1.0, math.sqrt(d_f) - 1.0)).mean().item())
        sup_out[f"T{tk_i}"] = {
            "excess_kurtosis": round(kurt, 3),
            "outlier_p999_over_rms": round(p999 / rms_all, 3),
            "hoyer_sparsity": round(hoyer, 4),
        }
    lens6_phys["superposition_and_outliers"] = sup_out

    # 6D: D_4 Discrete Cluster Sharpness (Fisher ratio) + Bernardi et al. (2020 Cell) CCGP Flip Parallelism Score
    d4_t_ref = 1 if is_dense else (4 if smoke else 8)
    with amp:
        hd4_a, _ = _extract_core_and_readout(model, is_dense, xd4_tr, d4_t_ref)
        hd4_b, _ = _extract_core_and_readout(model, is_dense, xd4_te, d4_t_ref)
    z_d4_all = _rms_norm_f32(torch.cat((hd4_a[:, -1], hd4_b[:, -1]), dim=0)).float()
    y_d4_toks = torch.cat((yd4_tr[:, 0], yd4_te[:, 0]), dim=0).cpu().tolist()
    d4_tok_to_elem = {int(av["pool"][i]): i for i in range(8)}
    elem_ids = torch.tensor([d4_tok_to_elem.get(t, -1) for t in y_d4_toks], device=device)
    centroids = []
    within_vars = []
    valid_elem = []
    for e_idx in range(8):
        m_e = elem_ids == e_idx
        if int(m_e.sum().item()) >= 2:
            ze = z_d4_all[m_e]
            ce = ze.mean(dim=0)
            centroids.append(ce)
            within_vars.append(float((ze - ce.unsqueeze(0)).square().sum(dim=-1).mean().item()))
            valid_elem.append(e_idx)
        else:
            centroids.append(None)
    if len(valid_elem) >= 2:
        c_stack = torch.stack([centroids[i] for i in valid_elem], dim=0)
        c_mean = c_stack.mean(dim=0, keepdim=True)
        between_v = float((c_stack - c_mean).square().sum(dim=-1).mean().item())
        within_v = max(1e-6, sum(within_vars) / len(within_vars))
        fisher_d4 = round(between_v / within_v, 4)
    else:
        fisher_d4 = 0.0
    # Flip factor displacement vectors v_k = mu(r^k s) - mu(r^k) for k=0..3
    flip_vecs = [centroids[k + 4] - centroids[k] for k in range(4) if (centroids[k] is not None and centroids[k + 4] is not None)]
    if len(flip_vecs) >= 2:
        fv = F.normalize(torch.stack(flip_vecs, dim=0), dim=-1, eps=1e-6)
        fg = fv @ fv.T
        nf = fv.size(0)
        ccgp_ps = round(float(((fg.sum() - float(nf)) / max(1, nf * (nf - 1))).item()), 4)
    else:
        ccgp_ps = 0.0
    lens6_phys["d4_ccgp_geometry"] = {
        "T_eval": d4_t_ref,
        "fisher_separability": fisher_d4,
        "ccgp_flip_parallelism": ccgp_ps,
    }

    if not is_dense:
        # 6C: Sensory-Workspace Orthogonality |cos(h_T - h_1, x_0)| on FineWeb and D_4 L12*
        ortho_res: dict[str, Any] = {}
        rng_o = np.random.default_rng(99104)
        x_d4_o, _ = sample_statebench_batch(av, "solvable", 16 if smoke else 64, 12, rng_o, device)
        with amp:
            for dname, x_in, last_only in (("fineweb", x_fw_a[:2, :128], False), ("d4_L12", x_d4_o, True)):
                x0_o, _, _, _ = model.encode_prelude(x_in)
                sc_o = [l.precompute_scales(x0_o.dtype) for l in model.rec_layers]
                h1_o, kvs_o = model._first_pass_and_build_kvs(x0_o, None, sc_o)
                cur_o = h1_o
                d_ortho = {}
                max_to = 4 if smoke else 8
                for t in range(2, max_to + 1):
                    cur_o = model._step_rec(cur_o, x0_o, kvs_o, sc_o, orig_pos=None)
                    if t in (4, 8):
                        dh = (cur_o[:, -1] - h1_o[:, -1]) if last_only else (cur_o - h1_o).reshape(-1, x0_o.size(-1))
                        x0_cmp = x0_o[:, -1] if last_only else x0_o.reshape(-1, x0_o.size(-1))
                        h1_cmp = h1_o[:, -1] if last_only else h1_o.reshape(-1, x0_o.size(-1))
                        c_x0 = float(F.cosine_similarity(dh.float(), x0_cmp.float(), dim=-1, eps=1e-6).abs().mean().item())
                        c_h1 = float(F.cosine_similarity(dh.float(), h1_cmp.float(), dim=-1, eps=1e-6).abs().mean().item())
                        d_ortho[f"T{t}"] = {"abs_cos_delta_x0": round(c_x0, 4), "abs_cos_delta_h1": round(c_h1, 4)}
                ortho_res[dname] = d_ortho
        lens6_phys["sensory_workspace_ortho"] = ortho_res

        # 6A: J^T Power-Iteration Jacobian Singular Spectrum (K=8 orthonormal tangent probes at T=2 vs T=8)
        orig_dt = next(model.parameters()).dtype
        model.float()
        k_sub = 4 if smoke else 8
        eps_j = 1e-3
        jac_spec: dict[str, Any] = {}
        jt_list = (2, 4) if smoke else (2, 8)
        for dname, x_in, last_only in (("fineweb", x_fw_a[:1, :32], False), ("d4_L12", x_d4_o[:16], True)):
            x0_j, _, _, _ = model.encode_prelude(x_in)
            sc_j = [l.precompute_scales(torch.float32) for l in model.rec_layers]
            h1_j, kvs_j = model._first_pass_and_build_kvs(x0_j, None, sc_j)
            clean_j: dict[int, torch.Tensor] = {}
            cur_c = h1_j
            for t in range(2, max(jt_list) + 1):
                cur_c = model._step_rec(cur_c, x0_j, kvs_j, sc_j, orig_pos=None)
                if t in jt_list:
                    clean_j[t] = cur_c[:, -1] if last_only else cur_c.reshape(-1, cur_c.size(-1))
            gen_j = torch.Generator(device=device).manual_seed(31415)
            # Shared K orthonormal basis directions in R^d
            raw_v = torch.randn((h1_j.size(-1), k_sub), generator=gen_j, device=device, dtype=torch.float32)
            q_basis, _ = torch.linalg.qr(raw_v, mode="reduced")  # (d, K)
            h1_n = h1_j.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            j_cols: dict[int, list[torch.Tensor]] = {t: [] for t in jt_list}
            for ki in range(k_sub):
                vk = q_basis[:, ki].view(1, 1, -1)
                dh1 = eps_j * h1_n * vk
                cur_p = h1_j + dh1
                for t in range(2, max(jt_list) + 1):
                    cur_p = model._step_rec(cur_p, x0_j, kvs_j, sc_j, orig_pos=None)
                    if t in jt_list:
                        out_p = cur_p[:, -1] if last_only else cur_p.reshape(-1, cur_p.size(-1))
                        denom = (eps_j * h1_n[:, -1]) if last_only else (eps_j * h1_n.reshape(-1, 1))
                        j_cols[t].append((out_p - clean_j[t]) / denom.clamp(min=1e-8))
            dom_sp = {}
            for t in jt_list:
                # Shape (N_pos, K, d)
                j_mat = torch.stack(j_cols[t], dim=1)
                sv = torch.linalg.svdvals(j_mat)  # (N_pos, K)
                s1 = float(sv[:, 0].mean().item())
                sk = float(sv[:, -1].mean().item())
                cond = float((sv[:, 0] / sv[:, -1].clamp(min=1e-6)).median().item())
                p_sv = (sv.square() / sv.square().sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-12)
                j_erank = float(torch.exp(-(p_sv * p_sv.log()).sum(dim=-1)).mean().item())
                dom_sp[f"T{t}"] = {
                    "sigma1": round(s1, 4),
                    f"sigma{k_sub}": round(sk, 4),
                    f"cond_1_{k_sub}": round(cond, 3),
                    "J_eRank": round(j_erank, 3),
                }
            jac_spec[dname] = dom_sp
        lens6_phys["jacobian_spectrum"] = jac_spec
        if getattr(model, "core_wh", None) is not None:
            w_eff = model.effective_wh_matrix().detach().float() if hasattr(model, "effective_wh_matrix") else model.core_wh.weight.detach().float()
            sv_wh = torch.linalg.svdvals(w_eff)
            lens6_phys["wh_spectrum"] = {
                "sigma_max": round(float(sv_wh[0].item()), 4),
                "sigma_med": round(float(sv_wh.median().item()), 4),
                "sigma_min": round(float(sv_wh[-1].item()), 4),
                "cond": round(float((sv_wh[0] / sv_wh[-1].clamp(min=1e-6)).item()), 2),
                "frac_in_020_085": round(float(((sv_wh >= 0.20) & (sv_wh <= 0.85)).float().mean().item()), 4),
            }
        if orig_dt != torch.float32:
            model.to(dtype=orig_dt)

    return {
        "lens1_manifold_core": lens1_core,
        "lens1_manifold_readout": lens1_readout,
        "lens2_c1_closure": lens2_c1,
        "lens3_jlens": lens3_jlens,
        "lens4_semantic_future_probe": lens4_sem,
        "lens5_ood_state_probe": lens5_struct,
        "lens6_deep_physics": lens6_phys,
    }


# ---------------------------------------------------------------------------
# Main Strict Iso-FLOP Training & Evaluation Loop
# ---------------------------------------------------------------------------
def run_manifold_arm(
    arm: str,
    tr_p: Path,
    val_sampler: MemmapBlockSampler,
    seq_len: int,
    av: dict[str, Any],
    tok: TokenizerAdapter,
    flop_budget: float,
    lm_batch: int,
    reason_batch: int,
    lr: float,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    random.seed(seed)
    rng_py = random.Random(5000 + seed)
    rng_np = np.random.default_rng(5000 + seed)
    train_sampler = MemmapBlockSampler(tr_p, seq_len=seq_len, seed=seed)

    model, opt, is_dense, cfg = build_manifold_arm(arm, tok.vocab_size, lr, device, args.smoke)
    pb = _param_breakdown(model, is_dense)
    d_model = int(model.d_model)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    tiers = ("r_trivial", "aperiodic", "solvable", "nc1_a5")

    cum_flops = 0.0
    lm_toks = 0
    step = 0
    log_step_frac = 0.50 if args.smoke else float(args.log_every_frac)
    next_log_frac = log_step_frac
    t0 = time.perf_counter()
    trace = []
    t_hist: list[int] = []
    max_steps = 6 if args.smoke else 100000

    while cum_flops < flop_budget and step < max_steps:
        step += 1
        frac = min(1.0, cum_flops / max(1.0, flop_budget))
        if frac < 0.05:
            sc = max(0.05, frac / 0.05)
        elif frac <= 0.75:
            sc = 1.0
        else:
            prog = (frac - 0.75) / 0.25
            sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"] * sc

        model.train()
        opt.zero_grad(set_to_none=True)
        step_flops = 0.0

        # 1) FineWeb-Edu (70%) + FineMath-4plus (30%) LM Stream
        # Stationary light-loop: 75% T=1 (full 7L pass at <=Dense FLOPs!) + 25% T in {2, 4} (full BPTT + zero-waste hinge)
        x_lm, y_lm = train_sampler.sample_batch(lm_batch, device)
        lm_toks += int(y_lm.numel())
        with amp:
            if is_dense:
                h_lm = model(x_lm, return_hidden_only=True)
                loss_lm = chunked_linear_cross_entropy_v4(h_lm, model.lm_head.weight, y_lm, chunk_size=1024)
                step_flops += executed_pass_flops_full(pb, True, d_model, lm_batch, seq_len, 1)
            else:
                T_lm = int(rng_py.choice(cfg["t_pool"]))
                t_hist.append(T_lm)
                use_j = bool(cfg["use_jepa"])
                m_aux = str(cfg["manifold_aux"])
                base_lam = float(cfg["lam"])
                # Optional lockstep cosine cooldown of lambda -> 0 during final 25% LR decay (0 extra hyperparams!)
                if bool(cfg.get("anneal_lam", False)) and frac > 0.75:
                    lam = base_lam * max(0.0, (sc - 0.05) / 0.95)
                else:
                    lam = base_lam
                reg_sc = float(cfg.get("reg_scale", 1.0))
                cw = float(cfg.get("cw", 1.0))

                if T_lm == 1:
                    if use_j:
                        hm, l_jepa, cs = model.forward_multi_depth(x_lm, depths=(1,), compute_aux=True, return_core_states=True)
                    else:
                        hm, cs = model.forward_multi_depth(x_lm, depths=(1,), compute_aux=False, return_core_states=True)
                        l_jepa = x_lm.new_zeros((), dtype=torch.float32)
                    loss_lm = chunked_linear_cross_entropy_v4(hm[1], model.lm_head.weight, y_lm, chunk_size=1024)
                    l_reg = x_lm.new_zeros((), dtype=torch.float32)
                    if m_aux in ("sigreg", "sigreg_c1"):
                        l_reg = sigreg_isotropic_loss(cs[1])
                    elif m_aux == "stp":
                        l_reg = semantic_tube_loss(cs[1])
                    elif m_aux == "c1disp":
                        l_reg = c1_dispersive_loss(cs[1], h_1=None)
                    elif m_aux == "spec_disp":
                        l_reg = spec_c1_dispersive_loss(cs[1], h_1=None)
                    elif m_aux == "sacreg":
                        l_reg = sacreg_spectral_loss(cs[1])
                    elif m_aux in ("polar", "dynpolar", "dynpolar_ortho", "polarband", "clean_dynpolar", "polarband_dir"):
                        l_reg = polar_reg_loss(cs[1])
                        if m_aux in ("polarband", "polarband_dir") and getattr(model, "core_wh", None) is not None:
                            bw = float(cfg.get("band_w", 20.0))
                            l_reg = l_reg + bw * wh_spectral_bandpass_loss(
                                model.core_wh.weight, float(cfg.get("s_lo", 0.20)), float(cfg.get("s_hi", 0.85))
                            )
                    elif m_aux in ("whband_only", "whband_polar", "polar_h1_only"):
                        l_reg = x_lm.new_zeros((), dtype=torch.float32)
                        if m_aux in ("whband_polar", "polar_h1_only"):
                            l_reg = l_reg + float(cfg.get("polar_w", 0.25)) * polar_reg_loss(cs[1])
                        if m_aux in ("whband_only", "whband_polar") and getattr(model, "core_wh", None) is not None:
                            bw = float(cfg.get("band_w", 250.0))
                            l_reg = l_reg + bw * wh_spectral_bandpass_loss(
                                model.core_wh.weight, float(cfg.get("s_lo", 0.05)), float(cfg.get("s_hi", 1.50))
                            )
                    elif m_aux == "innov_sigreg":
                        # Leave System-1 Zipfian h_1 completely untouched on T=1 steps!
                        l_reg = x_lm.new_zeros((), dtype=torch.float32)
                    if lam > 0.0:
                        loss_lm = loss_lm + lam * (l_jepa + reg_sc * l_reg)
                    step_flops += executed_pass_flops_full(
                        pb, False, d_model, lm_batch, seq_len, 1,
                        has_nograd_l1_hinge=False, include_jepa=use_j, manifold_aux=m_aux,
                    )
                else:
                    # Run full-BPTT recurrence up to T_lm; compute l1_det inside no_grad for zero-waste monotonic hinge!
                    x0, x0_raw, _, _ = model.encode_prelude(x_lm)
                    scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
                    h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
                    cur = h1
                    for _ in range(T_lm - 1):
                        cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
                    z_hi, _ = model._run_coda(cur, return_hidden_only=True)
                    dmo_alpha = cfg.get("dmo_alpha", None)
                    if dmo_alpha is not None:
                        z_1, _ = model._run_coda(h1, return_hidden_only=True)
                        loss_lm = chunked_2pt_dmo_loss(
                            z_1, z_hi, model.lm_head.weight, y_lm, alpha=float(dmo_alpha), chunk_size=1024,
                        )
                    else:
                        l_hi = chunked_linear_cross_entropy_v4(z_hi, model.lm_head.weight, y_lm, chunk_size=1024)
                        if bool(cfg.get("no_hinge", False)):
                            loss_lm = l_hi
                        else:
                            with torch.no_grad():
                                z_1_ng, _ = model._run_coda(h1.detach(), return_hidden_only=True)
                                l1_det = chunked_linear_cross_entropy_v4(z_1_ng, model.lm_head.weight, y_lm, chunk_size=1024)
                            loss_lm = l_hi + 0.05 * F.relu(l_hi - l1_det)
                    l_jepa = model._compute_ac_jepa_loss(x0_raw, z_hi, input_ids=x_lm) if use_j else x_lm.new_zeros((), dtype=torch.float32)
                    l_reg = x_lm.new_zeros((), dtype=torch.float32)
                    if m_aux == "sigreg":
                        l_reg = 0.5 * (sigreg_isotropic_loss(h1) + sigreg_isotropic_loss(cur))
                    elif m_aux == "innov_sigreg":
                        # TC-LeWM / MotionJEPA Innovation SIGReg: apply SIGReg ONLY to recurrent delta h_T - sg(h_1)
                        l_reg = sigreg_isotropic_loss(cur - h1.detach())
                    elif m_aux == "sacreg":
                        l_reg = 0.5 * (sacreg_spectral_loss(h1) + sacreg_spectral_loss(cur))
                    elif m_aux == "polar":
                        l_reg = 0.5 * (polar_reg_loss(h1) + polar_reg_loss(cur))
                    elif m_aux in ("dynpolar", "dynpolar_ortho"):
                        # Recurrence-Native DynPolar: PolarReg on base h_1 + gradient-balanced PolarReg on recurrent innovation dh = h_T - sg(h_1)
                        dh = cur - h1.detach()
                        l_reg = 0.5 * polar_reg_loss(h1) + 0.10 * polar_reg_loss(dh)
                        if m_aux == "dynpolar_ortho":
                            # M perp S sensory-workspace orthogonality + asymmetric one-way chart re-entry into sg(h_1)
                            ow = float(cfg.get("ortho_w", 5.0))
                            ortho_pen = F.cosine_similarity(dh.float(), x0.detach().float(), dim=-1, eps=1e-6).square().mean()
                            z_t_n = _rms_norm_f32(cur).float().reshape(-1, d_model)[:512]
                            z_1_n = _rms_norm_f32(h1.detach()).float().reshape(-1, d_model)[:512]
                            z_t_c = z_t_n - z_t_n.mean(dim=0, keepdim=True)
                            z_1_c = z_1_n - z_1_n.mean(dim=0, keepdim=True)
                            c1_ow = (((z_t_c.T @ z_t_c) - (z_1_c.T @ z_1_c)) / float(z_t_c.size(0))).square().sum() / float(d_model)
                            l_reg = l_reg + ow * ortho_pen + (cw / max(1e-6, reg_sc)) * c1_ow
                    elif m_aux == "polarband":
                        # Strictly O(d)-invariant: PolarReg on h_1 ONLY (leaves h_T & dh 100% free!) + dead-zone W_h band-pass
                        l_reg = 0.5 * polar_reg_loss(h1)
                        if getattr(model, "core_wh", None) is not None:
                            bw = float(cfg.get("band_w", 1500.0))
                            l_reg = l_reg + bw * wh_spectral_bandpass_loss(
                                model.core_wh.weight, float(cfg.get("s_lo", 0.20)), float(cfg.get("s_hi", 0.85))
                            )
                    elif m_aux in ("clean_dynpolar", "polarband_dir"):
                        # Defect-purged DynPolar: PolarReg(h_1) + direction-only dir_pen(dh) [NO mag_pen!] + gentle M perp S ortho [NO c1_ow!]
                        dh = cur - h1.detach()
                        ow = float(cfg.get("ortho_w", 2.0))
                        ortho_pen = F.cosine_similarity(dh.float(), x0.detach().float(), dim=-1, eps=1e-6).square().mean()
                        l_reg = 0.5 * polar_reg_loss(h1) + 0.15 * polar_dir_only_loss(dh) + ow * ortho_pen
                        if m_aux == "polarband_dir" and getattr(model, "core_wh", None) is not None:
                            bw = float(cfg.get("band_w", 20.0))
                            l_reg = l_reg + bw * wh_spectral_bandpass_loss(
                                model.core_wh.weight, float(cfg.get("s_lo", 0.20)), float(cfg.get("s_hi", 0.85))
                            )
                    elif m_aux in ("whband_only", "whband_polar", "polar_h1_only"):
                        l_reg = x_lm.new_zeros((), dtype=torch.float32)
                        if m_aux in ("whband_polar", "polar_h1_only"):
                            l_reg = l_reg + float(cfg.get("polar_w", 0.25)) * polar_reg_loss(h1)
                        if m_aux in ("whband_only", "whband_polar") and getattr(model, "core_wh", None) is not None:
                            bw = float(cfg.get("band_w", 250.0))
                            l_reg = l_reg + bw * wh_spectral_bandpass_loss(
                                model.core_wh.weight, float(cfg.get("s_lo", 0.05)), float(cfg.get("s_hi", 1.50))
                            )
                    elif m_aux == "stp":
                        l_reg = semantic_tube_loss(cur)
                    elif m_aux == "c1disp":
                        l_reg = c1_dispersive_loss(cur, h_1=h1, closure_weight=cw)
                    elif m_aux == "spec_disp":
                        l_reg = spec_c1_dispersive_loss(cur, h_1=h1, spec_weight=cw)
                    elif m_aux == "sigreg_c1":
                        # SIGReg isotropic spread + gentle C1 covariance closure (fixing SIGReg's +0.029 T64 drift!)
                        z_t_n = _rms_norm_f32(cur).float().reshape(-1, d_model)[:512]
                        z_1_n = _rms_norm_f32(h1).float().reshape(-1, d_model)[:512]
                        z_t_c = z_t_n - z_t_n.mean(dim=0, keepdim=True)
                        z_1_c = z_1_n - z_1_n.mean(dim=0, keepdim=True)
                        c1_cl = (((z_t_c.T @ z_t_c) - (z_1_c.T @ z_1_c)) / float(z_t_c.size(0))).square().sum() / float(d_model)
                        l_reg = 0.5 * (sigreg_isotropic_loss(h1) + sigreg_isotropic_loss(cur)) + cw * c1_cl
                    if lam > 0.0:
                        loss_lm = loss_lm + lam * (l_jepa + reg_sc * l_reg)
                    step_flops += executed_pass_flops_full(
                        pb, False, d_model, lm_batch, seq_len, T_lm,
                        has_nograd_l1_hinge=(dmo_alpha is None and not bool(cfg.get("no_hinge", False))),
                        has_grad_l1_dmo=(dmo_alpha is not None),
                        include_jepa=use_j, manifold_aux=m_aux,
                    )
        loss_lm.backward()

        # 2) StateBench 4-Tier (train L in {2..8}, ZERO intermediate labels, FULL BPTT!)
        tier = tiers[(step - 1) % 4]
        L_sb = int(rng_np.choice((2, 3, 4, 5, 6, 8)))
        T_sb = math.ceil(L_sb / 2) + int(rng_py.randint(0, 2))
        x_sb, y_sb = sample_statebench_batch(av, tier, reason_batch, L_sb, rng_np, device)
        with amp:
            lg_sb = model(x_sb)[:, -1] if is_dense else model(x_sb, think_steps=T_sb)[:, -1]
            loss_sb = F.cross_entropy(lg_sb.float(), y_sb[:, 0])
        (0.5 * loss_sb).backward()
        step_flops += executed_pass_flops_full(
            pb, is_dense, d_model, reason_batch, x_sb.size(1), 1 if is_dense else T_sb,
            lm_head_tokens=reason_batch,
        )

        # 3) S_4 Group Prefix Products (train L=8, all positions supervised, FULL BPTT!)
        T_gp = int(rng_py.choice((1, 2, 4, 6)))
        x_gp, y_gp = sample_group_prefix_batch(av, "S4", reason_batch, 8, rng_np, device)
        with amp:
            h_gp = model(x_gp, return_hidden_only=True) if is_dense else model(x_gp, think_steps=T_gp, return_hidden_only=True)
            loss_gp = chunked_linear_cross_entropy_v4(h_gp, model.lm_head.weight, y_gp, chunk_size=1024)
        (0.5 * loss_gp).backward()
        step_flops += executed_pass_flops_full(
            pb, is_dense, d_model, reason_batch, x_gp.size(1), 1 if is_dense else T_gp,
        )

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        cum_flops += step_flops

        new_frac = cum_flops / max(1.0, flop_budget)
        if new_frac >= next_log_frac or cum_flops >= flop_budget or step == max_steps:
            n_m = 16 if args.smoke else 64
            fw4 = eval_fineweb_nll(model, val_sampler, think_steps=1 if is_dense else 4, n_blocks=2 if args.smoke else 16, batch_size=2 if args.smoke else 8, device=device)
            sb_m = eval_statebench_4tier(model, is_dense, av, lengths=(8, 12), t_list=(1, 8), device=device, n_eval=n_m)
            tk = "T1" if is_dense else "T8"
            row = {
                "step": step,
                "flops_e16": round(cum_flops / 1e16, 3),
                "lm_tok_m": round(lm_toks / 1e6, 2),
                "fw_T4": round(fw4["nll"], 4),
                "d4_L12": sb_m["solvable"]["L12"][tk]["acc"],
                "a5_L8": sb_m["nc1_a5"]["L8"][tk]["acc"],
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            trace.append(row)
            print(
                f"  [{arm:24s}] step {step:5d} F={row['flops_e16']:5.3f}e16 ({row['lm_tok_m']:5.1f}M tok) "
                f"FW={row['fw_T4']:.4f} | D4_L12*={100*row['d4_L12']:5.1f}% A5_L8={100*row['a5_L8']:5.1f}% wall={row['wall_s']:.1f}s",
                flush=True,
            )
            while next_log_frac <= new_frac + 1e-6:
                next_log_frac += log_step_frac

    wall = round(time.perf_counter() - t0, 1)
    n_ev = 16 if args.smoke else 128
    fw_ts = (1, 4) if args.smoke else ((1,) if is_dense else (1, 2, 4, 8, 16, 64))
    fw_sweep = {
        f"T{T}": round(eval_fineweb_nll(model, val_sampler, think_steps=T, n_blocks=2 if args.smoke else 24, batch_size=2 if args.smoke else 8, device=device)["nll"], 4)
        for T in fw_ts
    }
    fw_dmo_mix = None if is_dense else eval_fineweb_dmo_mix(
        model, val_sampler, alpha=0.75, n_blocks=2 if args.smoke else 24, batch_size=2 if args.smoke else 8, device=device,
    )
    len_list = (128, 256) if args.smoke else (512, 1024, 2048, 4096)
    fw_len_raw = eval_fineweb_len_extrap(
        model, val_sampler, lengths=len_list, think_steps_list=(1,) if is_dense else (1, 4),
        n_tokens=512 if args.smoke else 16384, device=device,
    )
    fw_len = {lk: {tk: round(tv["nll"], 4) for tk, tv in lv.items()} for lk, lv in fw_len_raw.items()}

    sb_fin = eval_statebench_4tier(
        model, is_dense, av,
        lengths=(8, 12) if args.smoke else (8, 12, 16),
        t_list=(1, 4) if args.smoke else (1, 4, 8, 16, 32),
        device=device, n_eval=n_ev,
    )
    gp_fin = eval_group_prefix_frontier(
        model, is_dense, av, "S4", seq_len=12 if args.smoke else 16,
        t_list=(1, 4) if args.smoke else (1, 4, 8, 16, 32),
        device=device, n_eval=n_ev,
    )
    c01 = None if is_dense else eval_c01_d4_l12(model, av, think_steps=4 if args.smoke else 8, device=device, n_eval=n_ev)
    c01_l16 = None
    ext_2n_state = None
    if not is_dense and getattr(args, "save_ckpt_dir", ""):
        ckpt_dir = Path(args.save_ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"50m_{arm}_s{seed}_bf16.pt"
        bf16_sd = {k: (v.detach().to(torch.bfloat16).cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
        torch.save({"arm": arm, "seed": seed, "scale": "50M", "flop_budget": flop_budget, "lm_train_tokens": lm_toks, "model": bf16_sd}, ckpt_path)
        print(f"  [saved BF16 ckpt] {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        # Extended 2^n state tracking sweep up to T=256 (L=16 and L=24) + D4 L=16 state swap
        ext_t = (1, 4) if args.smoke else (1, 2, 4, 8, 16, 32, 64, 128, 256)
        ext_sb = eval_statebench_4tier(model, False, av, lengths=(12,) if args.smoke else (16, 24), t_list=ext_t, device=device, n_eval=n_ev)
        ext_s4_16 = eval_group_prefix_frontier(model, False, av, "S4", seq_len=12 if args.smoke else 16, t_list=ext_t, device=device, n_eval=n_ev)
        ext_s4_24 = eval_group_prefix_frontier(model, False, av, "S4", seq_len=12 if args.smoke else 24, t_list=ext_t, device=device, n_eval=n_ev)
        ext_2n_state = {"statebench_ext": ext_sb, "s4_L16_ext": ext_s4_16, "s4_L24_ext": ext_s4_24}
        # D4 L=16 mid-loop state swap causal check (exact mirror of eval_c01_d4_l12 at L=16, T=16)
        with torch.no_grad():
            orig_dt = next(model.parameters()).dtype
            model.float().eval()
            rng_sw = np.random.default_rng(85016)
            x_sw, y_sw = sample_statebench_batch(av, "solvable", n_ev, 12 if args.smoke else 16, rng_sw, device)
            x0_sw, _, _, _ = model.encode_prelude(x_sw)
            sc_sw = [l.precompute_scales(torch.float32) for l in model.rec_layers]
            h1_sw, kvs_sw = model._first_pass_and_build_kvs(x0_sw, None, sc_sw)
            t_sw = 4 if args.smoke else 16
            mid_sw = max(1, (t_sw - 1) // 2)
            def _run_sw(do_swap: bool) -> torch.Tensor:
                cur = h1_sw
                for s_i in range(t_sw - 1):
                    if do_swap and s_i == mid_sw:
                        cur = torch.roll(cur, shifts=1, dims=0)
                    cur = model._step_rec(cur, x0_sw, kvs_sw, sc_sw, orig_pos=None)
                lg, _ = model._run_coda(cur)
                return lg[:, -1].argmax(-1) == y_sw[:, 0]
            lg1_sw, _ = model._run_coda(h1_sw)
            ok1 = lg1_sw[:, -1].argmax(-1) == y_sw[:, 0]
            ok_c = _run_sw(False)
            ok_s = _run_sw(True)
            gn = (~ok1) & ok_c
            c01_l16 = {
                "n": n_ev, "L": 12 if args.smoke else 16, "T": t_sw,
                "T1_acc": round(float(ok1.float().mean().item()), 4),
                "clean_acc": round(float(ok_c.float().mean().item()), 4),
                "swap_acc": round(float(ok_s.float().mean().item()), 4),
                "swap_broke": f"{int((gn & (~ok_s)).sum().item())}/{int(gn.sum().item())}",
            }
            if orig_dt != torch.float32:
                model.to(dtype=orig_dt)
            print(f"  [c01_d4_L16] {c01_l16}", flush=True)
    zs = None
    if not args.skip_public_zs:
        try:
            zs = eval_public_zero_shot(
                model, tok, device=device, think_steps=1 if is_dense else 4,
                max_examples=8 if args.smoke else args.zs_max,
            )
        except Exception as exc:
            zs = {"error": str(exc)}

    lenses = eval_5lens_diagnostics(model, is_dense, val_sampler, av, device=device, smoke=args.smoke)

    if is_dense:
        n_l = len(model.layers)
        head_dim = model.d_model // model.n_heads
        n_kv = model.n_kv_heads
        kv_mb = round((n_l * 2048 * 2 * n_kv * head_dim * 2) / (1024.0 * 1024.0), 3)
        kv_info = {"L2048_T16_MB": kv_mb, "L2048_T64_MB": kv_mb}
    else:
        kv_info = {
            "L2048_T16_MB": model.analytical_kv_mb(2048, 16),
            "L2048_T64_MB": model.analytical_kv_mb(2048, 64),
        }

    res = {
        "arm": arm,
        "seed": seed,
        "params": pb,
        "loop_share_pct": round(100.0 * pb["core"] / max(1, pb["non_emb"]), 2),
        "steps": step,
        "executed_flops": cum_flops,
        "lm_train_tokens": lm_toks,
        "mean_T_lm": round(sum(t_hist) / max(1, len(t_hist)), 3) if t_hist else 1.0,
        "wall_sec": wall,
        "kv_L2048": kv_info,
        "trace": trace,
        "fineweb_T_sweep": fw_sweep,
        "fineweb_dmo_mix": fw_dmo_mix,
        "fineweb_len_extrap": fw_len,
        "public_zero_shot": zs,
        "statebench_4tier": sb_fin,
        "s4_prefix_frontier": gp_fin,
        "c01_d4_L12": c01,
        "c01_d4_L16": c01_l16,
        "ext_2n_state": ext_2n_state,
        "five_lens": lenses,
    }
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="50M Strict Iso-FLOP Manifold Representation Arena + 5-Lens Suite")
    p.add_argument(
        "--arms", type=str,
        default="dense_6l_iso,v5_bare_lightloop_iso,v5_acjepa_sigreg_iso,v5_acjepa_stp_iso,v5_acjepa_c1disp_iso",
    )
    p.add_argument("--flop-budget", type=float, default=1.8e16, help="Total executed FLOPs INCLUDING lm_head")
    p.add_argument("--train-tokens", type=int, default=60_000_000, help="Size of 70/30 FineWeb+FineMath shard")
    p.add_argument("--log-every-frac", type=float, default=0.20, help="Trace logging interval as fraction of flop_budget")
    p.add_argument("--lm-batch", type=int, default=16)
    p.add_argument("--reason-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--zs-max", type=int, default=200)
    p.add_argument("--skip-public-zs", action="store_true")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--data-dir", type=str, default="data_cache")
    p.add_argument("--train-bin", type=str, default="", help="Optional prebuilt uint16 train.bin override")
    p.add_argument("--val-bin", type=str, default="", help="Optional prebuilt uint16 val.bin override")
    p.add_argument("--save-ckpt-dir", type=str, default="", help="Optional dir to save BF16 .pt weights + run L=16/24 T<=256 & c01_d4_L16")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    tok = TokenizerAdapter("gpt2")
    seq_len = 64 if args.smoke else 512
    if args.smoke:
        args.lm_batch = 2
        args.reason_batch = 8
        args.flop_budget = 1e12
        args.skip_public_zs = True
    if args.train_bin and args.val_bin:
        tr_p, va_p = Path(args.train_bin), Path(args.val_bin)
    else:
        tr_p, va_p = prepare_fineweb_plus_finemath_shards(
            data_dir, tok, train_tokens=args.train_tokens, val_tokens=1_000_000, smoke=args.smoke,
        )

    val_sampler = MemmapBlockSampler(va_p, seq_len=seq_len, seed=100)
    av = build_acl_vocab(tok)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    print(f"[50M-Manifold-IsoFLOP] device={device} arms={arms} budget={args.flop_budget:.2e} FLOPs L={seq_len} rb={args.reason_batch}", flush=True)

    results = []
    out_path = out_dir / "fern_v5_50m_manifold_results.json"
    for arm in arms:
        r = run_manifold_arm(
            arm, tr_p, val_sampler, seq_len, av, tok,
            args.flop_budget, args.lm_batch, args.reason_batch, args.lr, device, args,
        )
        results.append(r)
        out_path.write_text(json.dumps({"config": vars(args), "results": results}, indent=2), encoding="utf-8")
        print(f"  [checkpoint saved] {out_path} ({len(results)}/{len(arms)} arms)", flush=True)

    print("\n=== 50M Strict Iso-FLOP Manifold Summary ===", flush=True)
    for r in results:
        fw = r["fineweb_T_sweep"]
        t4 = fw.get("T4", fw["T1"])
        d64 = fw.get("T64", t4) - t4
        l4k = r["fineweb_len_extrap"].get("L4096", r["fineweb_len_extrap"].get("L256", {}))
        l4k_v = l4k.get("T4", l4k.get("T1", 0.0))
        tk = "T1" if "dense" in r["arm"] else ("T4" if args.smoke else "T8")
        d4 = r["statebench_4tier"]["solvable"]["L12"][tk]["acc"]
        a5 = r["statebench_4tier"]["nc1_a5"]["L12"][tk]["acc"]
        s4_f = r["s4_prefix_frontier"][tk]["final_acc"]
        s4_m = r["s4_prefix_frontier"][tk]["mean_pos_acc"]
        l1 = r["five_lens"]["lens1_manifold_core"].get("T4", r["five_lens"]["lens1_manifold_core"]["T1"])
        l5_d4 = r["five_lens"]["lens5_ood_state_probe"]["d4_L12_core_linear_probe"].get(tk, 0.0)
        l4_r2 = r["five_lens"]["lens4_semantic_future_probe"].get("delta4", {}).get("T4_readout", r["five_lens"]["lens4_semantic_future_probe"].get("delta4", {}).get("T1_readout", {})).get("r2", 0.0)
        print(
            f"{r['arm']:24s} ({r['params']['non_emb']/1e6:4.1f}M, {r['lm_train_tokens']/1e6:4.1f}M tok) | "
            f"FW={t4:.3f} d64={d64:+.3f} L4k={l4k_v:.3f} | D4={100*d4:5.1f}% A5={100*a5:4.1f}% S4={100*s4_f:4.1f}%({100*s4_m:4.1f}%) | "
            f"eRk={l1['eRank']:5.1f} ID={l1['id_2nn']:4.1f} futR2={l4_r2:.3f} pD4={100*l5_d4:4.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
