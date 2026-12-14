"""FERN-v5 + ResReg (Residual Gaussian-Scale-Mixture Sliced Characteristic-Function Regularization).

Zero-parameter, O(d)-invariant, scale-invariant, O(N*d*M) (<0.3ms) recurrence-native successor
to LeJEPA's SIGReg (Balestriero & LeCun, arXiv:2511.08544) — ZERO AC-JEPA, ZERO eigh/SVD,
ZERO magic spectral brackets, SINGLE scalar lambda:

  1) Entry chart h_1  -> 1D Sliced Epps-Pulley against isotropic Gaussian:
         phi_Gauss(xi) = exp(-0.5 * xi^2)
     (per-token RMSNorm: prevents L4/BF16 rank collapse & preserves high eRank, while leaving
      the final recurrent output h_T 100% free to sharpen into high-Fisher discrete clusters.)

  2) Recurrent residual dh_T = h_T - sg(h_1) -> 1D Sliced Epps-Pulley against exact isotropic
     Gaussian Scale Mixture dh = sqrt(E) * g, E ~ Exp(1), g ~ N(0, I_d):
         phi_GSM(xi) = E_E[exp(-0.5 * E * xi^2)] = 1 / (1 + 0.5 * xi^2)   (exact for ALL d >= 1!)
     (global-batch RMS normalization: 0-homogeneous / scale-free so easy tokens freely converge
      to fixed points dh -> 0 [sharp peak at 0] while hard reasoning tokens take bold heavy-tailed
      jumps with isotropic non-collapsed directions.)

Standalone runner under `fern_resreg_stage/` so existing queued Colab jobs packing
`fern_v5_dualbank_stage/` experience ZERO packed-input hash drift.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
_FERN_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_FERN_REPO_ROOT / 'src', _FERN_REPO_ROOT / 'experiments'):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_HERE = Path(__file__).resolve().parent
_ROOT_EXP = _HERE.parent
for _sub in (
    "fern_v5_dualbank_stage",
    "fern_v4_2_stage",
    "fern_v4_stage",
    "a100_scaling_kit/src",
):
    for _base in (_ROOT_EXP, _HERE, _HERE / "experiments" / "20261204_s4_recurrent_lm_17m", _ROOT_EXP / "experiments" / "20261204_s4_recurrent_lm_17m"):
        _p = _base / _sub
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

from acl_state_benchmarks import (  # noqa: E402
    build_acl_vocab,
    eval_group_prefix_frontier,
    eval_statebench_4tier,
    sample_group_prefix_batch,
    sample_statebench_batch,
)
from data_pipeline import MemmapBlockSampler, TokenizerAdapter  # noqa: E402
from eval_frontier import eval_fineweb_len_extrap, eval_fineweb_nll, eval_public_zero_shot  # noqa: E402
from fern_v4 import chunked_linear_cross_entropy_v4  # noqa: E402
from fern_v5_dualbank import FERNv5DualBankLM, _rms_norm_f32  # noqa: E402
from optim_v4 import SemanticMuonV4  # noqa: E402
from train_50m_dualbank_arena import eval_c01_d4_l12, prepare_fineweb_plus_finemath_shards  # noqa: E402
from train_50m_manifold_isoflop import (  # noqa: E402
    _param_breakdown,
    eval_5lens_diagnostics,
    eval_fineweb_dmo_mix,
    executed_pass_flops_full,
)


def sliced_cf_ep_loss(
    h: torch.Tensor,
    target: str = "gauss",
    norm_mode: str = "token_rms",
    n_proj: int = 64,
    max_tokens: int = 1024,
) -> torch.Tensor:
    """Unified 1D Sliced Epps-Pulley Characteristic-Function Loss (`gauss` or exact `gsm` Laplace).

    - `target="gauss"`, `norm_mode="token_rms"`: standard SIGReg targeting `exp(-0.5 * xi^2)` on unit-RMS states.
    - `target="gsm"`, `norm_mode="batch_rms"`: exact isotropic Gaussian Scale Mixture `dh = sqrt(E)*g`
      (`E ~ Exp(1), g ~ N(0, I_d)`), whose 1D slice CF is `1 / (1 + 0.5 * xi^2)` for ALL `d >= 1`.
      Differentiable batch-RMS normalization preserves per-token zero-spikes & heavy tails while remaining
      strictly 0-homogeneous (zero radial pressure on overall step scale).
    """
    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        x = h.float().reshape(-1, h.size(-1))
        n, d = x.shape
        if n < 8:
            return h.new_zeros((), dtype=torch.float32)
        if n > max_tokens:
            idx = torch.randperm(n, device=h.device)[:max_tokens]
            x = x.index_select(0, idx)
        if norm_mode == "token_rms":
            z = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
        elif norm_mode == "batch_rms":
            xc = x - x.mean(dim=0, keepdim=True)
            rms_b = xc.square().mean().add(1e-6).sqrt()
            z = xc / rms_b
        else:
            raise ValueError(f"Unknown norm_mode={norm_mode!r}")

        u = torch.randn((d, n_proj), device=h.device, dtype=torch.float32)
        u = F.normalize(u, dim=0, eps=1e-8)
        proj = z @ u  # (N, M)
        xi = torch.linspace(0.25, 3.0, 12, device=h.device, dtype=torch.float32)
        if target == "gauss":
            target_cf = torch.exp(-0.5 * xi.square())
        elif target == "gsm":
            target_cf = 1.0 / (1.0 + 0.5 * xi.square())
        else:
            raise ValueError(f"Unknown target={target!r}")
        w_xi = torch.exp(-0.5 * xi.square())
        w_xi = w_xi / w_xi.sum()
        arg = proj.unsqueeze(-1) * xi.view(1, 1, -1)
        re_err = arg.cos().mean(dim=0) - target_cf.view(1, -1)
        im_err = arg.sin().mean(dim=0)
        return 10.0 * ((re_err.square() + im_err.square()) * w_xi.view(1, -1)).sum(dim=-1).mean()


def resreg_loss(
    h1: torch.Tensor,
    hT: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    mode: str = "resreg_pure",
    base_w: float = 0.5,
    innov_w: float = 0.5,
    ortho_w: float = 1.0,
) -> torch.Tensor:
    """Zero-param recurrence-native ResReg (Gauss on h_1 + exact GSM-Laplace on dh_T)."""
    if hT is None:
        if mode == "resreg_innov_only":
            return h1.new_zeros((), dtype=torch.float32)
        return float(base_w) * sliced_cf_ep_loss(h1, target="gauss", norm_mode="token_rms")

    dh = hT - h1.detach()
    if mode == "resreg_innov_only":
        return float(innov_w) * sliced_cf_ep_loss(dh, target="gsm", norm_mode="batch_rms")

    l_base = float(base_w) * sliced_cf_ep_loss(h1, target="gauss", norm_mode="token_rms")
    if mode == "resreg_pure":
        l_innov = float(innov_w) * sliced_cf_ep_loss(dh, target="gsm", norm_mode="batch_rms")
        return l_base + l_innov

    if mode == "resreg_tangent":
        assert x0 is not None
        x0_hat = F.normalize(x0.detach().float(), dim=-1, eps=1e-6)
        dh_f = dh.float()
        proj_par = (dh_f * x0_hat).sum(dim=-1, keepdim=True) * x0_hat
        dh_perp = dh_f - proj_par
        l_innov = float(innov_w) * sliced_cf_ep_loss(dh_perp, target="gsm", norm_mode="batch_rms")
        l_ortho = float(ortho_w) * F.cosine_similarity(dh_f, x0_hat, dim=-1, eps=1e-6).square().mean()
        return l_base + l_innov + l_ortho

    raise ValueError(f"Unknown ResReg mode={mode!r}")


RESREG_ARMS: dict[str, dict[str, Any]] = {
    # Canonical 2-line ResReg: 0 extra params, 0 AC-JEPA, 0 eigh, 0 magic brackets, single scalar lambda=0.04
    "v5_r10_resreg_pure": {
        "mode": "resreg_pure",
        "lam": 0.04,
        "base_w": 0.5,
        "innov_w": 0.5,
        "no_hinge": False,
        "t_pool": (1,) * 13 + (2,) * 4 + (4,) * 3,
    },
    # Tangent-Subspace ResReg: GSM-Epps-Pulley in x0^perp + unit-weight sensory orthogonality, 0 extra params
    "v5_r10_resreg_tangent": {
        "mode": "resreg_tangent",
        "lam": 0.04,
        "base_w": 0.5,
        "innov_w": 0.5,
        "ortho_w": 1.0,
        "no_hinge": False,
        "t_pool": (1,) * 13 + (2,) * 4 + (4,) * 3,
    },
    # Innovation-Only GSM-ResReg: leaves T=1 System-1 h_1 100% untouched (zero Zipfian tax), pure GSM on dh_T!
    "v5_r10_resreg_innov": {
        "mode": "resreg_innov_only",
        "lam": 0.04,
        "base_w": 0.0,
        "innov_w": 1.0,
        "no_hinge": False,
        "t_pool": (1,) * 13 + (2,) * 4 + (4,) * 3,
    },
}


def build_resreg_arm(arm: str, vocab_size: int, lr: float, device: torch.device, smoke: bool):
    if arm not in RESREG_ARMS:
        raise ValueError(f"Unknown arm={arm!r}; valid={tuple(RESREG_ARMS.keys())}")
    cfg = RESREG_ARMS[arm]
    d = 128 if smoke else 512
    h = 4 if smoke else 8
    kv_h = 2 if smoke else 4
    m = FERNv5DualBankLM(
        kv_mode="dual_bank_live",
        w_draft=256,
        measure_norm=True,
        jepa_dim=None,
        vocab_size=vocab_size,
        d_model=d,
        n_heads=h,
        d_ff=256 if smoke else 2112,
        core_d_ff=64 if smoke else 1472,
        conv_k=4,
        n_prelude=1,
        n_core_layers=2 if smoke else 4,
        n_coda=1 if smoke else 2,
        n_kv_heads=kv_h,
        core_pos_enc="hybrid_damped_rope",
        router_mode="dense_all",
        tbptt_steps=0,
        aux_obj="none",
        aux_loc="readout",
        core_init_scale=1.5,
        init_wh_scale=0.25,
    ).to(device)
    opt = SemanticMuonV4(m, lr=lr, muon_lr_mult=2.0, weight_decay=0.05, wh_in_muon=False)
    if m.core_wh is not None:
        wh_p = m.core_wh.weight
        for pg in opt.param_groups:
            pg["params"] = [p for p in pg["params"] if p is not wh_p]
        opt.add_param_group(
            {
                "params": [wh_p],
                "lr": lr,
                "lr_mult": 1.0,
                "weight_decay": 0.003,
                "use_muon": False,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "group_name": "adam_wh_mild",
            }
        )
    return m, opt, cfg


def run_resreg_arm(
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
    seed = int(args.seed)
    torch.manual_seed(seed)
    random.seed(seed)
    rng_py = random.Random(5000 + seed)
    rng_np = np.random.default_rng(5000 + seed)
    train_sampler = MemmapBlockSampler(tr_p, seq_len=seq_len, seed=seed)

    model, opt, cfg = build_resreg_arm(arm, tok.vocab_size, lr, device, args.smoke)
    pb = _param_breakdown(model, False)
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
    lam = float(cfg["lam"])
    mode = str(cfg["mode"])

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

        # 1) FineWeb-Edu (70%) + FineMath-4plus (30%) LM Stream + ResReg
        x_lm, y_lm = train_sampler.sample_batch(lm_batch, device)
        lm_toks += int(y_lm.numel())
        with amp:
            T_lm = int(rng_py.choice(cfg["t_pool"]))
            t_hist.append(T_lm)
            if T_lm == 1:
                hm, cs = model.forward_multi_depth(x_lm, depths=(1,), compute_aux=False, return_core_states=True)
                loss_lm = chunked_linear_cross_entropy_v4(hm[1], model.lm_head.weight, y_lm, chunk_size=1024)
                l_reg = resreg_loss(cs[1], hT=None, mode=mode, base_w=cfg["base_w"], innov_w=cfg["innov_w"])
                loss_lm = loss_lm + lam * l_reg
                step_flops += executed_pass_flops_full(
                    pb, False, d_model, lm_batch, seq_len, 1,
                    has_nograd_l1_hinge=False, include_jepa=False, manifold_aux="sigreg",
                )
            else:
                x0, _, _, _ = model.encode_prelude(x_lm)
                scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
                h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
                cur = h1
                for _ in range(T_lm - 1):
                    cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
                z_hi, _ = model._run_coda(cur, return_hidden_only=True)
                l_hi = chunked_linear_cross_entropy_v4(z_hi, model.lm_head.weight, y_lm, chunk_size=1024)
                if bool(cfg.get("no_hinge", False)):
                    loss_lm = l_hi
                else:
                    with torch.no_grad():
                        z_1_ng, _ = model._run_coda(h1.detach(), return_hidden_only=True)
                        l1_det = chunked_linear_cross_entropy_v4(z_1_ng, model.lm_head.weight, y_lm, chunk_size=1024)
                    loss_lm = l_hi + 0.05 * F.relu(l_hi - l1_det)
                l_reg = resreg_loss(
                    h1, hT=cur, x0=x0, mode=mode,
                    base_w=cfg["base_w"], innov_w=cfg["innov_w"], ortho_w=cfg.get("ortho_w", 1.0),
                )
                loss_lm = loss_lm + lam * l_reg
                step_flops += executed_pass_flops_full(
                    pb, False, d_model, lm_batch, seq_len, T_lm,
                    has_nograd_l1_hinge=(not bool(cfg.get("no_hinge", False))),
                    include_jepa=False, manifold_aux="sigreg",
                )
        loss_lm.backward()

        # 2) StateBench 4-Tier
        tier = tiers[(step - 1) % 4]
        L_sb = int(rng_np.choice((2, 3, 4, 5, 6, 8)))
        T_sb = math.ceil(L_sb / 2) + int(rng_py.randint(0, 2))
        x_sb, y_sb = sample_statebench_batch(av, tier, reason_batch, L_sb, rng_np, device)
        with amp:
            lg_sb = model(x_sb, think_steps=T_sb)[:, -1]
            loss_sb = F.cross_entropy(lg_sb.float(), y_sb[:, 0])
        (0.5 * loss_sb).backward()
        step_flops += executed_pass_flops_full(pb, False, d_model, reason_batch, x_sb.size(1), T_sb, lm_head_tokens=reason_batch)

        # 3) S_4 Group Prefix Products
        T_gp = int(rng_py.choice((1, 2, 4, 6)))
        x_gp, y_gp = sample_group_prefix_batch(av, "S4", reason_batch, 8, rng_np, device)
        with amp:
            h_gp = model(x_gp, think_steps=T_gp, return_hidden_only=True)
            loss_gp = chunked_linear_cross_entropy_v4(h_gp, model.lm_head.weight, y_gp, chunk_size=1024)
        (0.5 * loss_gp).backward()
        step_flops += executed_pass_flops_full(pb, False, d_model, reason_batch, x_gp.size(1), T_gp)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        cum_flops += step_flops

        new_frac = cum_flops / max(1.0, flop_budget)
        if new_frac >= next_log_frac or cum_flops >= flop_budget or step == max_steps:
            n_m = 16 if args.smoke else 64
            fw4 = eval_fineweb_nll(model, val_sampler, think_steps=4, n_blocks=2 if args.smoke else 16, batch_size=2 if args.smoke else 8, device=device)
            sb_m = eval_statebench_4tier(model, False, av, lengths=(8, 12), t_list=(1, 8), device=device, n_eval=n_m)
            row = {
                "step": step,
                "flops_e16": round(cum_flops / 1e16, 3),
                "lm_tok_m": round(lm_toks / 1e6, 2),
                "fw_T4": round(fw4["nll"], 4),
                "d4_L12": sb_m["solvable"]["L12"]["T8"]["acc"],
                "a5_L8": sb_m["nc1_a5"]["L8"]["T8"]["acc"],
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
    fw_ts = (1, 4) if args.smoke else (1, 2, 4, 8, 16, 64)
    fw_sweep = {
        f"T{T}": round(eval_fineweb_nll(model, val_sampler, think_steps=T, n_blocks=2 if args.smoke else 24, batch_size=2 if args.smoke else 8, device=device)["nll"], 4)
        for T in fw_ts
    }
    fw_dmo_mix = eval_fineweb_dmo_mix(model, val_sampler, alpha=0.75, n_blocks=2 if args.smoke else 24, batch_size=2 if args.smoke else 8, device=device)
    len_list = (128, 256) if args.smoke else (512, 1024, 2048, 4096)
    fw_len_raw = eval_fineweb_len_extrap(model, val_sampler, lengths=len_list, think_steps_list=(1, 4), n_tokens=512 if args.smoke else 16384, device=device)
    fw_len = {lk: {tk: round(tv["nll"], 4) for tk, tv in lv.items()} for lk, lv in fw_len_raw.items()}
    sb_fin = eval_statebench_4tier(model, False, av, lengths=(8, 12) if args.smoke else (8, 12, 16), t_list=(1, 4) if args.smoke else (1, 4, 8, 16, 32), device=device, n_eval=n_ev)
    gp_fin = eval_group_prefix_frontier(model, False, av, "S4", seq_len=12 if args.smoke else 16, t_list=(1, 4) if args.smoke else (1, 4, 8, 16, 32), device=device, n_eval=n_ev)
    c01 = eval_c01_d4_l12(model, av, think_steps=4 if args.smoke else 8, device=device, n_eval=n_ev)
    zs = None
    if not args.skip_public_zs:
        try:
            zs = eval_public_zero_shot(model, tok, device=device, think_steps=4, max_examples=8 if args.smoke else args.zs_max)
        except Exception as exc:
            zs = {"error": str(exc)}
    lenses = eval_5lens_diagnostics(model, False, val_sampler, av, device=device, smoke=args.smoke)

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
        "kv_L2048": {"L2048_T16_MB": model.analytical_kv_mb(2048, 16), "L2048_T64_MB": model.analytical_kv_mb(2048, 64)},
        "trace": trace,
        "fineweb_T_sweep": fw_sweep,
        "fineweb_dmo_mix": fw_dmo_mix,
        "fineweb_len_extrap": fw_len,
        "public_zero_shot": zs,
        "statebench_4tier": sb_fin,
        "s4_prefix_frontier": gp_fin,
        "c01_d4_L12": c01,
        "five_lens": lenses,
    }
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="50M Strict Iso-FLOP ResReg (Gauss h_1 + GSM dh_T) Arena")
    p.add_argument("--arms", type=str, default="v5_r10_resreg_pure,v5_r10_resreg_tangent,v5_r10_resreg_innov")
    p.add_argument("--flop-budget", type=float, default=1.8e16)
    p.add_argument("--train-tokens", type=int, default=60_000_000)
    p.add_argument("--log-every-frac", type=float, default=0.20)
    p.add_argument("--lm-batch", type=int, default=16)
    p.add_argument("--reason-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--zs-max", type=int, default=200)
    p.add_argument("--skip-public-zs", action="store_true")
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--data-dir", type=str, default="data_cache")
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
    tr_p, va_p = prepare_fineweb_plus_finemath_shards(
        data_dir, tok, train_tokens=args.train_tokens, val_tokens=1_000_000, smoke=args.smoke,
    )
    val_sampler = MemmapBlockSampler(va_p, seq_len=seq_len, seed=100)
    av = build_acl_vocab(tok)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    print(f"[50M-ResReg-IsoFLOP] device={device} seed={args.seed} arms={arms} budget={args.flop_budget:.2e}", flush=True)

    results = []
    out_path = out_dir / "fern_v5_50m_manifold_results.json"
    for arm in arms:
        r = run_resreg_arm(
            arm, tr_p, val_sampler, seq_len, av, tok,
            args.flop_budget, args.lm_batch, args.reason_batch, args.lr, device, args,
        )
        results.append(r)
        out_path.write_text(json.dumps({"config": vars(args), "results": results}, indent=2), encoding="utf-8")
        print(f"  [checkpoint saved] {out_path} ({len(results)}/{len(arms)} arms)", flush=True)

    print("\n=== 50M Strict Iso-FLOP ResReg Summary ===", flush=True)
    for r in results:
        fw = r["fineweb_T_sweep"]
        t4 = fw.get("T4", fw["T1"])
        d64 = fw.get("T64", t4) - t4
        l4k = r["fineweb_len_extrap"].get("L4096", r["fineweb_len_extrap"].get("L256", {}))
        l4k_v = l4k.get("T4", l4k.get("T1", 0.0))
        tk = "T4" if args.smoke else "T8"
        d4 = r["statebench_4tier"]["solvable"]["L12"][tk]["acc"]
        a5 = r["statebench_4tier"]["nc1_a5"]["L12"][tk]["acc"]
        s4_f = r["s4_prefix_frontier"][tk]["final_acc"]
        l1 = r["five_lens"]["lens1_manifold_core"].get("T4", r["five_lens"]["lens1_manifold_core"]["T1"])
        l5_d4 = r["five_lens"]["lens5_ood_state_probe"]["d4_L12_core_linear_probe"].get(tk, 0.0)
        print(
            f"{r['arm']:24s} (s{r['seed']}, {r['params']['non_emb']/1e6:4.1f}M, {r['lm_train_tokens']/1e6:4.1f}M tok) | "
            f"FW={t4:.3f} d64={d64:+.3f} L4k={l4k_v:.3f} | D4={100*d4:5.1f}% A5={100*a5:4.1f}% S4={100*s4_f:4.1f}% | "
            f"eRk={l1['eRank']:5.1f} pD4={100*l5_d4:4.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
