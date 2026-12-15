"""Mechanistic 3-Clock & Compute/Retain/Reuse Audit for 125M Recurrent LMs.

Empirically dissects the three clock mechanisms across any checkpoint produced by `02_train_fern.py`
(`fern`, `fern_no_ln2`, `frozen_kv`, `full_kv`, `step_clocked`, `huginn`, `ouro`):

  Probe 1 — State Dynamics, Progress-Cue & Compute/Retain/Reuse (T = 1..16):
    * Hidden norm ||h_t||, anchor cosine cos(h_t, x_0), rel delta, fixed-point conv rate (<5%), top-1 flip rate
    * Compute gain (T1 wrong -> Tt right) vs Retention loss (T1/T4 right -> Tt wrong) [arXiv:2610.19768]
    * Step-ID linear probes (raw & unit-RMS) on T={1,2,3,4} vs T={5,8,12,16} + shuffled negative control [arXiv:2610.22655]

  Probe 2 — Causal Clock Interventions [arXiv:2610.22655]:
    * Norm-clock rescaling: pre-readout norm strip (||h_t|| -> ||h_1||) & mid-loop scale shock (0.5x, 2.0x on h_1)
    * Explicit-clock swap (on StepClockedFERN): frozen-0, reversed, and cycling clocks vs normal

  Probe 3 — Dual-Bank Measure-Jump (-ln 2 vs 0) & Bank-Routing Anatomy (on Dual-Bank models):
    * Exact fixed-point s_1 = x_0 comparison (t=0 single Bank 1 vs t=1 Dual-Bank with c=-ln 2 vs c=0):
      near-window mass jump, far-evidence attenuation ratio, layer max-abs output diff, end-to-end logit KL
    * Real-step (t=2, t=4) Bank-2 live-draft attention share stratified by H(p_1) difficulty quartiles Q1..Q4

  Probe 4 — Hole-Free Early-Exit KV Integrity [arXiv:2611.24576] (on Dual-Bank models):
    * Hard-token (H(p_1) >= tau) T=4 NLL under (a) Full Dense T=4, (b) FERN Hole-Free Sparse Early-Exit
      (exited tokens stay 100% readable in Bank 1 KV_E with measure 1.0), vs (c) Holed Early-Exit
      (exited tokens absent from deep-step KV, simulating conventional LoopLM early-exit truncation)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

_HERE = Path(__file__).resolve().parent
_CAND_ROOTS = [_HERE.parent, _HERE]
for _root in _CAND_ROOTS:
    for _sub in ("scripts", "src", "experiments"):
        _p = _root / _sub
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

_spec_tr = importlib.util.spec_from_file_location("train_fern_mod", _HERE / "02_train_fern.py")
assert _spec_tr is not None and _spec_tr.loader is not None
_train_mod = importlib.util.module_from_spec(_spec_tr)
_spec_tr.loader.exec_module(_train_mod)

_spec_ev = importlib.util.spec_from_file_location("eval_all_mod", _HERE / "03_eval_all.py")
assert _spec_ev is not None and _spec_ev.loader is not None
_eval_mod = importlib.util.module_from_spec(_spec_ev)
_spec_ev.loader.exec_module(_eval_mod)

from fern_v4 import _apply_rope_nobreak, chunked_linear_cross_entropy_v4  # noqa: E402
from fern_v5_dualbank import FERNv5DualBankLM, _rms_norm_f32, _rms_val_f32  # noqa: E402
from s4_model import _join_heads, _split_heads  # noqa: E402


def _paired_ci95(vals: list[float]) -> dict[str, Any]:
    return _eval_mod._paired_ci95(vals)


def _encode_anchor(model: torch.nn.Module, arch: str, x: torch.Tensor) -> torch.Tensor:
    if arch == "ouro":
        return model.encode_stem(x)
    if arch == "huginn":
        x0, _, _ = model.encode_prelude(x)
        return x0
    x0, _, _, _ = model.encode_prelude(x)
    return x0


def _mlp_multiclass_acc(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    device: torch.device,
    hidden: int = 128,
    epochs: int = 120,
    lr: float = 3e-3,
    wd: float = 1e-2,
    seed: int = 2027,
) -> float:
    """2-layer nonlinear MLP step-ID probe (raw or unit-RMS features, zero sklearn dependency)."""
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    xa = torch.from_numpy(((x_tr - mu) / sd).astype(np.float32)).to(device)
    xb = torch.from_numpy(((x_te - mu) / sd).astype(np.float32)).to(device)
    ya = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    yb = torch.from_numpy(y_te.astype(np.int64)).to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d = xa.size(1)
    with torch.enable_grad():
        fc1 = torch.nn.Linear(d, hidden)
        fc2 = torch.nn.Linear(hidden, n_classes)
        torch.nn.init.kaiming_uniform_(fc1.weight, a=math.sqrt(5), generator=gen)
        torch.nn.init.zeros_(fc1.bias)
        torch.nn.init.kaiming_uniform_(fc2.weight, a=math.sqrt(5), generator=gen)
        torch.nn.init.zeros_(fc2.bias)
        net = torch.nn.Sequential(fc1, torch.nn.GELU(), fc2).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xa), ya)
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = net(xb).argmax(dim=-1)
        acc = float((pred == yb).float().mean().item())
    return acc


def _ridge_multiclass_acc(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    reg: float = 1e-1,
) -> float:
    """Closed-form ridge linear probe accuracy (zero sklearn dependency, float64 stable)."""
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    xa = (x_tr - mu) / sd
    xb = (x_te - mu) / sd
    # Append bias column
    xa = np.concatenate([xa, np.ones((xa.shape[0], 1), dtype=np.float64)], axis=1)
    xb = np.concatenate([xb, np.ones((xb.shape[0], 1), dtype=np.float64)], axis=1)
    y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    d = xa.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[-1, -1] = 0.0
    w = np.linalg.solve(xa.T @ xa + (reg * xa.shape[0]) * eye, xa.T @ y_oh)
    pred = (xb @ w).argmax(axis=1)
    return float((pred == y_te).mean())


@torch.no_grad()
def probe1_dynamics_and_crr(
    model: torch.nn.Module,
    arch: str,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    max_T: int,
    n_blocks: int,
    device: torch.device,
    chunk_size: int = 512,
    probe_pts_per_block: int = 64,
) -> dict[str, Any]:
    """Probe 1: State dynamics, progress-cue norms, Compute/Retain/Reuse, and Step-ID linear probes."""
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    depths = tuple(range(1, max_T + 1))
    w_head = model.lm_head.weight

    # Per-step accumulators
    sums: dict[str, list[float]] = {
        k: [0.0] * max_T
        for k in (
            "norm", "anchor_cos", "rel_delta", "conv05", "conv10", "adj_cos",
            "nll", "acc", "flip", "comp_gain_t1", "ret_loss_t1", "rec_t4", "harm_t4",
        )
    }
    t4_correct_total = 0
    harm_cond_t4 = [0] * max_T
    n_tok_total = 0

    # Linear probe feature bank: shape (n_blocks, max_T, P, d)
    pos_idx = np.linspace(0, seq_len - 1, num=min(probe_pts_per_block, seq_len), dtype=np.int64)
    pos_t = torch.from_numpy(pos_idx).to(device)
    probe_raw: list[np.ndarray] = []
    probe_unit: list[np.ndarray] = []

    for b_idx in range(n_blocks):
        pos = (b_idx * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).to(device)
        L = int(y.numel())
        n_tok_total += L

        with amp:
            x0 = _encode_anchor(model, arch, x)[0].float()
            h_coda, h_core = model.forward_multi_depth(
                x, depths=depths, compute_aux=False, return_core_states=True
            )

        blk_raw = []
        blk_unit = []
        x0_norm = x0.norm(dim=-1).clamp_min(1e-8)

        # Geometry metrics over core states
        prev_h = None
        for idx, t in enumerate(depths):
            ht = h_core[t][0].float()
            hn = ht.norm(dim=-1).clamp_min(1e-8)
            sums["norm"][idx] += float(hn.sum().item())
            sums["anchor_cos"][idx] += float(((ht * x0).sum(dim=-1) / (hn * x0_norm)).sum().item())
            if prev_h is not None:
                dn = (ht - prev_h).norm(dim=-1)
                rd = dn / hn
                pn = prev_h.norm(dim=-1).clamp_min(1e-8)
                sums["rel_delta"][idx] += float(rd.sum().item())
                sums["conv05"][idx] += float((rd < 0.05).float().sum().item())
                sums["conv10"][idx] += float((rd < 0.10).float().sum().item())
                sums["adj_cos"][idx] += float(((ht * prev_h).sum(dim=-1) / (hn * pn)).sum().item())
            prev_h = ht

            sub = ht.index_select(0, pos_t)
            sub_u = sub * torch.rsqrt(sub.square().mean(dim=-1, keepdim=True) + 1e-6)
            blk_raw.append(sub.cpu().numpy())
            blk_unit.append(sub_u.cpu().numpy())

        probe_raw.append(np.stack(blk_raw, axis=0))
        probe_unit.append(np.stack(blk_unit, axis=0))

        # Chunked vocab projection for NLL, top-1 flips & Compute/Retain/Reuse
        pred_t1 = torch.empty((L,), dtype=torch.long, device=device)
        corr_t1 = torch.empty((L,), dtype=torch.bool, device=device)
        corr_t4 = torch.empty((L,), dtype=torch.bool, device=device) if max_T >= 4 else None
        prev_pred = torch.empty((L,), dtype=torch.long, device=device)

        for idx, t in enumerate(depths):
            pred_cur = torch.empty((L,), dtype=torch.long, device=device)
            nll_sum_t = 0.0
            for s in range(0, L, chunk_size):
                e = min(L, s + chunk_size)
                zc = h_coda[t][0, s:e]
                with amp:
                    lg = F.linear(zc, w_head)
                lg_f = lg.float()
                lp = F.log_softmax(lg_f, dim=-1)
                nll_sum_t += float((-lp.gather(-1, y[s:e].unsqueeze(-1)).squeeze(-1)).sum().item())
                pred_cur[s:e] = lg_f.argmax(dim=-1)
            corr_cur = pred_cur == y
            sums["nll"][idx] += nll_sum_t
            sums["acc"][idx] += float(corr_cur.float().sum().item())
            if idx == 0:
                pred_t1.copy_(pred_cur)
                corr_t1.copy_(corr_cur)
            else:
                sums["flip"][idx] += float((pred_cur != prev_pred).float().sum().item())
                sums["comp_gain_t1"][idx] += float((corr_cur & (~corr_t1)).float().sum().item())
                sums["ret_loss_t1"][idx] += float(((~corr_cur) & corr_t1).float().sum().item())
            if corr_t4 is not None:
                if t == 4:
                    corr_t4.copy_(corr_cur)
                    t4_correct_total += int(corr_cur.sum().item())
                elif t > 4:
                    sums["rec_t4"][idx] += float((corr_cur & (~corr_t4)).float().sum().item())
                    h_mask = (~corr_cur) & corr_t4
                    sums["harm_t4"][idx] += float(h_mask.float().sum().item())
                    harm_cond_t4[idx] += int(h_mask.sum().item())
            prev_pred.copy_(pred_cur)

    # Assemble per-step table
    norm_t1 = max(1e-8, sums["norm"][0] / n_tok_total)
    by_step: dict[str, Any] = {}
    for idx, t in enumerate(depths):
        nm = sums["norm"][idx] / n_tok_total
        row: dict[str, Any] = {
            "nll": round(sums["nll"][idx] / n_tok_total, 5),
            "top1_acc": round(sums["acc"][idx] / n_tok_total, 5),
            "hidden_norm": round(nm, 4),
            "norm_ratio_vs_T1": round(nm / norm_t1, 4),
            "anchor_cos": round(sums["anchor_cos"][idx] / n_tok_total, 5),
        }
        if idx > 0:
            row.update({
                "rel_delta": round(sums["rel_delta"][idx] / n_tok_total, 5),
                "conv_rate_lt_0p05": round(sums["conv05"][idx] / n_tok_total, 5),
                "conv_rate_lt_0p10": round(sums["conv10"][idx] / n_tok_total, 5),
                "adj_cos": round(sums["adj_cos"][idx] / n_tok_total, 5),
                "top1_flip_rate": round(sums["flip"][idx] / n_tok_total, 5),
                "compute_gain_vs_T1": round(sums["comp_gain_t1"][idx] / n_tok_total, 5),
                "retention_loss_vs_T1": round(sums["ret_loss_t1"][idx] / n_tok_total, 5),
            })
        if t > 4 and t4_correct_total > 0:
            row.update({
                "recovery_vs_T4": round(sums["rec_t4"][idx] / n_tok_total, 5),
                "harm_vs_T4": round(sums["harm_t4"][idx] / n_tok_total, 5),
                "harm_rate_cond_T4_right": round(harm_cond_t4[idx] / t4_correct_total, 5),
            })
        by_step[f"T{t}"] = row

    # Step-ID Linear Probes (split blocks 50/50 train/test to prevent sequence leakage)
    raw_arr = np.stack(probe_raw, axis=0).astype(np.float64)    # (B, max_T, P, d)
    unit_arr = np.stack(probe_unit, axis=0).astype(np.float64)
    split = max(1, n_blocks // 2)
    rng = np.random.default_rng(2027)

    def _run_step_probe(step_list: list[int]) -> dict[str, Any]:
        idxs = [s - 1 for s in step_list]
        nc = len(idxs)
        xs_tr_r = np.concatenate([raw_arr[:split, i].reshape(-1, raw_arr.shape[-1]) for i in idxs], axis=0)
        xs_te_r = np.concatenate([raw_arr[split:, i].reshape(-1, raw_arr.shape[-1]) for i in idxs], axis=0)
        xs_tr_u = np.concatenate([unit_arr[:split, i].reshape(-1, unit_arr.shape[-1]) for i in idxs], axis=0)
        xs_te_u = np.concatenate([unit_arr[split:, i].reshape(-1, unit_arr.shape[-1]) for i in idxs], axis=0)
        n_per_tr = raw_arr[:split, 0].size // raw_arr.shape[-1]
        n_per_te = raw_arr[split:, 0].size // raw_arr.shape[-1]
        y_tr = np.concatenate([np.full(n_per_tr, c, dtype=np.int64) for c in range(nc)])
        y_te = np.concatenate([np.full(n_per_te, c, dtype=np.int64) for c in range(nc)])
        y_tr_shuf = rng.permutation(y_tr)
        return {
            "steps": step_list,
            "chance": round(1.0 / nc, 4),
            "raw_acc": round(_ridge_multiclass_acc(xs_tr_r, y_tr, xs_te_r, y_te, nc), 4),
            "unit_rms_acc": round(_ridge_multiclass_acc(xs_tr_u, y_tr, xs_te_u, y_te, nc), 4),
            "shuffled_control_acc": round(_ridge_multiclass_acc(xs_tr_r, y_tr_shuf, xs_te_r, y_te, nc), 4),
            "mlp_raw_acc": round(_mlp_multiclass_acc(xs_tr_r, y_tr, xs_te_r, y_te, nc, device=device), 4),
            "mlp_unit_rms_acc": round(_mlp_multiclass_acc(xs_tr_u, y_tr, xs_te_u, y_te, nc, device=device), 4),
            "mlp_shuffled_control_acc": round(_mlp_multiclass_acc(xs_tr_r, y_tr_shuf, xs_te_r, y_te, nc, device=device), 4),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
        }

    step_probes: dict[str, Any] = {}
    if max_T >= 4 and n_blocks >= 2:
        step_probes["in_horizon_T1_2_3_4"] = _run_step_probe([1, 2, 3, 4])
    if max_T >= 16 and n_blocks >= 2:
        step_probes["extrap_T5_8_12_16"] = _run_step_probe([5, 8, 12, 16])
    elif max_T >= 8 and n_blocks >= 2:
        step_probes["extrap_T5_6_7_8"] = _run_step_probe([5, 6, 7, 8])

    return {
        "n_blocks": n_blocks,
        "seq_len": seq_len,
        "n_tokens": n_tok_total,
        "max_T": max_T,
        "by_step": by_step,
        "step_id_linear_probes": step_probes,
    }


@torch.no_grad()
def probe2_causal_clock_interventions(
    model: torch.nn.Module,
    arch: str,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    n_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    """Probe 2: Causal norm-scale shocks (0.5x/2.0x on h_1) + pre-readout norm strip + StepClock swap."""
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    w_head = model.lm_head.weight

    base_t4: list[float] = []
    strip_readout_d: list[float] = []
    shock_half_d: list[float] = []
    shock_double_d: list[float] = []
    clk_frozen0_d: list[float] = []
    clk_rev_d: list[float] = []

    def _run_from_h1_scale(x: torch.Tensor, scale_h1: float, think_steps: int = 4) -> torch.Tensor:
        if arch == "ouro":
            h = model.encode_stem(x)
            for si in range(think_steps):
                h = model._step_core(h)
                if si == 0 and scale_h1 != 1.0:
                    h = h * scale_h1
            z, _ = model._run_coda(h, return_hidden_only=True)
            return z
        if arch == "huginn":
            x0, _, _ = model.encode_prelude(x)
            h = torch.zeros_like(x0)
            for si in range(think_steps):
                h = model._step_core(h, x0)
                if si == 0 and scale_h1 != 1.0:
                    h = h * scale_h1
            z, _ = model._run_coda(h, return_hidden_only=True)
            return z
        # FERN family (including StepClockedFERN)
        if isinstance(model, _train_mod.StepClockedFERN):
            model._cur_clock_step = 0
        x0, _, _, _ = model.encode_prelude(x)
        scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
        h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
        cur = h1 * scale_h1 if scale_h1 != 1.0 else h1
        for si in range(think_steps - 1):
            if isinstance(model, _train_mod.StepClockedFERN):
                cur = model._step_rec_at(si, cur, x0, kvs, scales, orig_pos=None)
            else:
                cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
        z, _ = model._run_coda(cur, return_hidden_only=True)
        return z

    def _run_stepclock_override(x: torch.Tensor, step_indices: tuple[int, ...]) -> torch.Tensor:
        assert isinstance(model, _train_mod.StepClockedFERN)
        x0, _, _, _ = model.encode_prelude(x)
        scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
        cur, kvs = model._first_pass_and_build_kvs(x0, None, scales)
        for idx in step_indices:
            cur = model._step_rec_at(idx, cur, x0, kvs, scales, orig_pos=None)
        z, _ = model._run_coda(cur, return_hidden_only=True)
        return z

    for b_idx in range(n_blocks):
        pos = (b_idx * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)

        with amp:
            h_coda, h_core = model.forward_multi_depth(x, depths=(1, 4), compute_aux=False, return_core_states=True)
            l_base = float(chunked_linear_cross_entropy_v4(h_coda[4], w_head, y, chunk_size=1024).item())
            # (i) Pre-readout norm strip: rescale ||h_4|| -> ||h_1|| before Coda
            n1 = h_core[1].float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            n4 = h_core[4].float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            h4_strip = (h_core[4].float() * (n1 / n4)).to(h_core[4].dtype)
            z_strip, _ = model._run_coda(h4_strip, return_hidden_only=True)
            l_strip = float(chunked_linear_cross_entropy_v4(z_strip, w_head, y, chunk_size=1024).item())

            # (ii) Mid-loop norm shocks on h_1 before step 2..4
            z_half = _run_from_h1_scale(x, 0.5, think_steps=4)
            z_dbl = _run_from_h1_scale(x, 2.0, think_steps=4)
            l_half = float(chunked_linear_cross_entropy_v4(z_half, w_head, y, chunk_size=1024).item())
            l_dbl = float(chunked_linear_cross_entropy_v4(z_dbl, w_head, y, chunk_size=1024).item())

            if isinstance(model, _train_mod.StepClockedFERN):
                z_f0 = _run_stepclock_override(x, (0, 0, 0))
                z_rev = _run_stepclock_override(x, (2, 1, 0))
                l_f0 = float(chunked_linear_cross_entropy_v4(z_f0, w_head, y, chunk_size=1024).item())
                l_rev = float(chunked_linear_cross_entropy_v4(z_rev, w_head, y, chunk_size=1024).item())
                clk_frozen0_d.append(l_f0 - l_base)
                clk_rev_d.append(l_rev - l_base)

        base_t4.append(l_base)
        strip_readout_d.append(l_strip - l_base)
        shock_half_d.append(l_half - l_base)
        shock_double_d.append(l_dbl - l_base)

    out: dict[str, Any] = {
        "n_blocks": n_blocks,
        "base_T4_nll": round(float(np.mean(base_t4)), 5),
        "pre_readout_norm_strip_dNLL": _paired_ci95(strip_readout_d),
        "mid_loop_h1_scale_0p5x_dNLL": _paired_ci95(shock_half_d),
        "mid_loop_h1_scale_2p0x_dNLL": _paired_ci95(shock_double_d),
    }
    if clk_frozen0_d:
        out["step_clock_frozen0_T4_dNLL"] = _paired_ci95(clk_frozen0_d)
        out["step_clock_reversed_T4_dNLL"] = _paired_ci95(clk_rev_d)
    return out


@torch.no_grad()
def probe3_dual_bank_measure_and_routing(
    model: FERNv5DualBankLM,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    """Probe 3: Exact fixed-point measure-jump (-ln 2 vs c=0) + real-step Bank-2 share by difficulty Q1..Q4."""
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    L = min(seq_len, 1024)
    w_eff = model.w_draft if (model.w_draft > 0 and model.w_draft < L) else max(4, L // 2)
    chunk = np.asarray(val_arr[: L + 1], dtype=np.int64)
    x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
    y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)

    pos = torch.arange(L, device=device, dtype=torch.int64)
    dist_1 = (pos[:, None] - pos[None, :]).to(torch.float32)  # (L, L)
    causal_e = pos[None, :] <= pos[:, None]
    near_mask = causal_e & (dist_1 < float(w_eff))
    far_mask = causal_e & (~near_mask)
    q_slice = slice(w_eff, L)  # queries guaranteed to have both near & far history

    def _layer_attn_stats(
        layer: Any,
        z_in: torch.Tensor,
        kv_e: tuple[torch.Tensor, torch.Tensor],
        scale: torch.Tensor,
        c_bias: float,
        single_bank: bool = False,
    ) -> dict[str, Any]:
        zn = layer.norm_attn(z_in)
        q = layer.q_norm(_split_heads(layer.wq(zn), layer.n_heads))
        k_raw, v_raw = layer.wkv(zn).chunk(2, dim=-1)
        k_live = layer.k_norm(_split_heads(k_raw, layer.n_kv_heads))
        v_live = _split_heads(v_raw, layer.n_kv_heads)
        if layer.core_pos_enc != "nope":
            q = _apply_rope_nobreak(q, pos, layer.rope_frequencies)
            k_live = _apply_rope_nobreak(k_live, pos, layer.rope_frequencies)
        q_sc = (q * scale.to(q.dtype)).float()
        rep = layer.n_heads // layer.n_kv_heads
        ke = kv_e[0].float().repeat_interleave(rep, dim=1)
        ve = kv_e[1].float().repeat_interleave(rep, dim=1)
        kl = k_live.float().repeat_interleave(rep, dim=1)
        vl = v_live.float().repeat_interleave(rep, dim=1)
        inv_sqrt_d = 1.0 / math.sqrt(q_sc.size(-1))

        sc_e = torch.matmul(q_sc, ke.transpose(-2, -1)) * inv_sqrt_d  # (1, H, L, L)
        if layer._const_damp_alphas is not None:
            alibi = -layer._const_damp_alphas.float()[None, :, None, None] * dist_1[None, None, :, :]
            sc_e = sc_e + alibi
        if single_bank:
            sc_m = sc_e.masked_fill(~causal_e[None, None, :, :], float("-inf"))
            p = F.softmax(sc_m, dim=-1)
            out = torch.matmul(p, ve)
            p_q = p[0, :, q_slice, :]
            near_m = (p_q * near_mask[None, q_slice, :].float()).sum(dim=-1).mean()
            far_m = (p_q * far_mask[None, q_slice, :].float()).sum(dim=-1).mean()
            return {"out": out, "near_mass": float(near_m.item()), "far_mass": float(far_m.item())}

        sc_l = torch.matmul(q_sc, kl.transpose(-2, -1)) * inv_sqrt_d
        if layer._const_damp_alphas is not None:
            sc_l = sc_l + alibi
        if c_bias != 0.0:
            sc_e = sc_e + c_bias * near_mask[None, None, :, :].float()
            sc_l = sc_l + c_bias * near_mask[None, None, :, :].float()
        sc_e = sc_e.masked_fill(~causal_e[None, None, :, :], float("-inf"))
        sc_l = sc_l.masked_fill(~near_mask[None, None, :, :], float("-inf"))
        sc_all = torch.cat((sc_e, sc_l), dim=-1)
        p_all = F.softmax(sc_all, dim=-1)
        p_e, p_l = p_all[..., :L], p_all[..., L:]
        out = torch.matmul(p_e, ve) + torch.matmul(p_l, vl)

        p_e_q = p_e[0, :, q_slice, :]
        p_l_q = p_l[0, :, q_slice, :]
        b1_near = (p_e_q * near_mask[None, q_slice, :].float()).sum(dim=-1)   # (H, Q)
        b1_far = (p_e_q * far_mask[None, q_slice, :].float()).sum(dim=-1)     # (H, Q)
        b2_near = (p_l_q * near_mask[None, q_slice, :].float()).sum(dim=-1)   # (H, Q)
        return {
            "out": out,
            "near_mass": float((b1_near + b2_near).mean().item()),
            "far_mass": float(b1_far.mean().item()),
            "b2_total_per_q": b2_near.mean(dim=0).cpu().numpy(),
            "b2_win_share_per_q": (b2_near / (b1_near + b2_near).clamp_min(1e-8)).mean(dim=0).cpu().numpy(),
        }

    with amp:
        x0, _, _, _ = model.encode_prelude(x)
        scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
        h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)

    # 3A) Exact fixed-point s_1 = x_0 layerwise measure jump + end-to-end logit KL
    # Propagate exact t=0 trajectory `cur_e` so k_live(cur_e) == k_e[idx] identically at EVERY core layer!
    layer_jump = []
    cur_e = x0
    for idx, layer in enumerate(model.rec_layers):
        s0 = _layer_attn_stats(layer, cur_e, kvs[idx], scales[idx], c_bias=0.0, single_bank=True)
        s_ln2 = _layer_attn_stats(layer, cur_e, kvs[idx], scales[idx], c_bias=-math.log(2.0), single_bank=False)
        s_zero = _layer_attn_stats(layer, cur_e, kvs[idx], scales[idx], c_bias=0.0, single_bank=False)
        layer_jump.append({
            "layer": idx,
            "near_mass_t0": round(s0["near_mass"], 5),
            "near_mass_t1_ln2": round(s_ln2["near_mass"], 5),
            "near_mass_t1_c0": round(s_zero["near_mass"], 5),
            "far_mass_t0": round(s0["far_mass"], 5),
            "far_mass_t1_ln2": round(s_ln2["far_mass"], 5),
            "far_mass_t1_c0": round(s_zero["far_mass"], 5),
            "far_ratio_ln2": round(s_ln2["far_mass"] / max(1e-8, s0["far_mass"]), 5),
            "far_ratio_c0": round(s_zero["far_mass"] / max(1e-8, s0["far_mass"]), 5),
            "out_max_abs_err_ln2": round(float((s_ln2["out"] - s0["out"]).abs().max().item()), 6),
            "out_max_abs_err_c0": round(float((s_zero["out"] - s0["out"]).abs().max().item()), 6),
        })
        with amp:
            cur_e = layer.block_forward(cur_e, kvs[idx], scales=scales[idx])

    # End-to-end fixed-point s=x0 through full Core + Coda (t=0 single-bank vs t=1 Dual-Bank c=-ln2 vs c=0)
    def _full_core_from_s(s_in: torch.Tensor, kv_mode_override: str, meas_override: bool) -> torch.Tensor:
        orig_kv, orig_mn, orig_w = model.kv_mode, model.measure_norm, model.w_draft
        try:
            model.kv_mode = kv_mode_override
            model.measure_norm = meas_override
            model.w_draft = w_eff
            cur = s_in
            for idx, layer in enumerate(model.rec_layers):
                if kv_mode_override == "frozen_kv":
                    cur = layer.block_forward(cur, kvs[idx], scales=scales[idx])
                else:
                    cur = cur + model._dual_bank_core_attn(layer, idx, cur, kvs[idx], scales[idx])
                    cur = cur + layer.mlp(layer.norm_ff(cur))
            z_out, _ = model._run_coda(cur, return_hidden_only=True)
            return z_out
        finally:
            model.kv_mode, model.measure_norm, model.w_draft = orig_kv, orig_mn, orig_w

    with amp:
        z_t0 = _full_core_from_s(x0, "frozen_kv", True)
        z_ln2 = _full_core_from_s(x0, "dual_bank_live", True)
        z_c0 = _full_core_from_s(x0, "dual_bank_live", False)

    def _kl_and_dnll(za: torch.Tensor, zb: torch.Tensor) -> dict[str, float]:
        w_h = model.lm_head.weight
        kl_s, na_s, nb_s = 0.0, 0.0, 0.0
        n_q = L - w_eff
        for s in range(w_eff, L, 256):
            e = min(L, s + 256)
            with amp:
                la = F.linear(za[0, s:e], w_h)
                lb = F.linear(zb[0, s:e], w_h)
            lpa = F.log_softmax(la.float(), dim=-1)
            lpb = F.log_softmax(lb.float(), dim=-1)
            pa = lpa.exp()
            kl_s += float((pa * (lpa - lpb)).sum(dim=-1).clamp_min(0.0).sum().item())
            yc = y[0, s:e].unsqueeze(-1)
            na_s += float((-lpa.gather(-1, yc)).sum().item())
            nb_s += float((-lpb.gather(-1, yc)).sum().item())
        return {
            "kl_t0_to_t1": round(kl_s / max(1, n_q), 6),
            "nll_t0": round(na_s / max(1, n_q), 5),
            "nll_t1": round(nb_s / max(1, n_q), 5),
            "d_nll": round((nb_s - na_s) / max(1, n_q), 5),
        }

    # 3B) Real-step Bank-2 live-draft share at t=2 and t=4 stratified by H(p_1) quartiles
    with amp:
        h_coda, h_core = model.forward_multi_depth(x, depths=(1, 2, 3, 4), compute_aux=False, return_core_states=True)
    ent1 = np.empty((L,), dtype=np.float32)
    for s in range(0, L, 256):
        e = min(L, s + 256)
        with amp:
            lg = F.linear(h_coda[1][0, s:e], model.lm_head.weight)
        lp = F.log_softmax(lg.float(), dim=-1)
        ent1[s:e] = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0).cpu().numpy()

    ent_q = ent1[w_eff:]
    order = np.argsort(ent_q, kind="mergesort")
    q_bins = np.array_split(order, 4)

    real_routing: dict[str, Any] = {}
    c_model = -math.log(2.0) if model.measure_norm else 0.0
    for target_t, prev_h in ((2, h_core[1]), (4, h_core[3])):
        with amp:
            r0 = _rms_val_f32(x0).detach()
            u = _rms_norm_f32(prev_h)
            s_cur = x0 + r0 * model.core_wh(u)
        b2_tot_layers = []
        b2_win_layers = []
        cur = s_cur
        for idx, layer in enumerate(model.rec_layers):
            st = _layer_attn_stats(layer, cur, kvs[idx], scales[idx], c_bias=c_model, single_bank=False)
            b2_tot_layers.append(st["b2_total_per_q"])
            b2_win_layers.append(st["b2_win_share_per_q"])
            with amp:
                cur = cur + model._dual_bank_core_attn(layer, idx, cur, kvs[idx], scales[idx])
                cur = cur + layer.mlp(layer.norm_ff(cur))
        b2_tot = np.mean(b2_tot_layers, axis=0)   # (Q,)
        b2_win = np.mean(b2_win_layers, axis=0)   # (Q,)
        q_rows = []
        for qi, b_idx_arr in enumerate(q_bins):
            q_rows.append({
                "quartile": f"Q{qi + 1}",
                "mean_H1": round(float(ent_q[b_idx_arr].mean()), 4),
                "bank2_total_mass": round(float(b2_tot[b_idx_arr].mean()), 5),
                "bank2_window_share": round(float(b2_win[b_idx_arr].mean()), 5),
            })
        real_routing[f"T{target_t}"] = {
            "mean_bank2_total_mass": round(float(b2_tot.mean()), 5),
            "mean_bank2_window_share": round(float(b2_win.mean()), 5),
            "by_H1_quartile": q_rows,
        }

    return {
        "seq_len": L,
        "w_eff": w_eff,
        "model_measure_norm": bool(model.measure_norm),
        "fixed_point_s1_eq_x0": {
            "mean_far_ratio_ln2": round(float(np.mean([r["far_ratio_ln2"] for r in layer_jump])), 5),
            "mean_far_ratio_c0": round(float(np.mean([r["far_ratio_c0"] for r in layer_jump])), 5),
            "mean_near_jump_c0": round(float(np.mean([r["near_mass_t1_c0"] - r["near_mass_t0"] for r in layer_jump])), 5),
            "max_layer_out_err_ln2": max(r["out_max_abs_err_ln2"] for r in layer_jump),
            "max_layer_out_err_c0": max(r["out_max_abs_err_c0"] for r in layer_jump),
            "end_to_end_ln2": _kl_and_dnll(z_t0, z_ln2),
            "end_to_end_c0": _kl_and_dnll(z_t0, z_c0),
            "per_layer": layer_jump,
        },
        "real_step_bank2_routing": real_routing,
    }


@torch.no_grad()
def probe4_hole_free_early_exit(
    model: FERNv5DualBankLM,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    n_blocks: int,
    device: torch.device,
    ent_tau: float = 2.0,
) -> dict[str, Any]:
    """Probe 4: Compare Full T=4 vs FERN Hole-Free Sparse Early-Exit vs Holed Early-Exit on hard tokens."""
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    w_head = model.lm_head.weight

    full_nlls: list[float] = []
    hf_nlls: list[float] = []
    holed_nlls: list[float] = []
    d_hf: list[float] = []
    d_holed: list[float] = []
    active_fracs: list[float] = []

    for b_idx in range(n_blocks):
        pos = (b_idx * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).to(device)  # (L,)
        L = int(y.numel())

        with amp:
            x0, _, _, _ = model.encode_prelude(x)
            scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
            h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
            z1, _ = model._run_coda(h1, return_hidden_only=True)

        # Compute Step-1 entropy H(p_1)
        ent1 = torch.empty((L,), dtype=torch.float32, device=device)
        for s in range(0, L, 512):
            e = min(L, s + 512)
            with amp:
                lg = F.linear(z1[0, s:e], w_head)
            lp = F.log_softmax(lg.float(), dim=-1)
            ent1[s:e] = (-(lp.exp() * lp).sum(dim=-1)).clamp_min(0.0)

        active_idx = torch.nonzero(ent1 >= ent_tau, as_tuple=False).squeeze(-1)
        if active_idx.numel() < 4:
            # Fallback to top-50% hardest tokens if tiny synthetic smoke vocab has low entropy
            k_fb = max(4, L // 2)
            active_idx = torch.topk(ent1, k_fb).indices.sort().values
        orig_pos = active_idx.unsqueeze(0)  # (1, K)
        active_fracs.append(float(active_idx.numel() / L))

        def _hard_nll(z_seq: torch.Tensor) -> float:
            # z_seq is (1, L, d)
            z_act = z_seq[0].index_select(0, active_idx)
            y_act = y.index_select(0, active_idx)
            loss = chunked_linear_cross_entropy_v4(z_act.unsqueeze(0), w_head, y_act.unsqueeze(0), chunk_size=512)
            return float(loss.item())

        with amp:
            # (a) Full Dense T=4
            cur_full = h1
            for _ in range(3):
                cur_full = model._step_rec(cur_full, x0, kvs, scales, orig_pos=None)
            z_full, _ = model._run_coda(cur_full, return_hidden_only=True)

            # (b) FERN Hole-Free Sparse Early-Exit (exited tokens stay 100% readable in Bank 1 KV_E, measure 1.0)
            h1_sub = h1.index_select(1, active_idx)
            x0_sub = x0.index_select(1, active_idx)
            cur_hf = h1_sub
            for _ in range(3):
                cur_hf = model._step_rec(cur_hf, x0_sub, kvs, scales, orig_pos=orig_pos)
            h_hf_full = h1.clone()
            h_hf_full[0, active_idx] = cur_hf[0].to(h1.dtype)
            z_hf, _ = model._run_coda(h_hf_full, return_hidden_only=True)

            # (c) Holed Early-Exit (conventional LoopLM without Bank 1 fallback for exited tokens)
            orig_kv_mode = model.kv_mode
            try:
                model.kv_mode = "full_kv_loop"
                cur_hole = h1_sub
                for _ in range(3):
                    cur_hole = model._step_rec(cur_hole, x0_sub, kvs, scales, orig_pos=orig_pos)
            finally:
                model.kv_mode = orig_kv_mode
            h_hole_full = h1.clone()
            h_hole_full[0, active_idx] = cur_hole[0].to(h1.dtype)
            z_hole, _ = model._run_coda(h_hole_full, return_hidden_only=True)

        nf = _hard_nll(z_full)
        nhf = _hard_nll(z_hf)
        nhole = _hard_nll(z_hole)
        full_nlls.append(nf)
        hf_nlls.append(nhf)
        holed_nlls.append(nhole)
        d_hf.append(nhf - nf)
        d_holed.append(nhole - nf)

    return {
        "n_blocks": n_blocks,
        "seq_len": seq_len,
        "ent_tau": ent_tau,
        "mean_active_hard_frac": round(float(np.mean(active_fracs)), 4),
        "hard_token_nll_full_T4": round(float(np.mean(full_nlls)), 5),
        "hard_token_nll_hole_free": round(float(np.mean(hf_nlls)), 5),
        "hard_token_nll_holed": round(float(np.mean(holed_nlls)), 5),
        "delta_hole_free_vs_full": _paired_ci95(d_hf),
        "delta_holed_vs_full": _paired_ci95(d_holed),
    }


@torch.no_grad()
def probe5_bank2_causal_intervention(
    model: FERNv5DualBankLM,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    n_blocks: int,
    device: torch.device,
    ent_tau: float = 2.0,
) -> dict[str, Any]:
    """Probe 5: Causal Bank-2 live-draft interventions at T=4 (drop Bank 2 vs freeze Bank 2 at t=1).

    Tests whether Bank 2's live recurrent KV causally drives multi-step T=4 gains rather than merely
    receiving passive attention mass:
      (a) full_dual_bank : unmodified T=4 Dual-Bank recurrence
      (b) bank2_dropped  : disable Bank 2 at t>=2 (fall back to single-bank frozen KV_E, measure 1.0)
      (c) bank2_frozen_t1: freeze Bank 2's (K_live, V_live) to t=1 values during t=2..4 (no live updates)
    """
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    w_head = model.lm_head.weight
    w_eff = model.w_draft if (model.w_draft > 0 and model.w_draft < seq_len) else seq_len
    c_bias = -math.log(2.0) if model.measure_norm else 0.0

    def _step_with_frozen_b2(
        cur_h: torch.Tensor,
        x0: torch.Tensor,
        kvs: list[tuple[torch.Tensor, torch.Tensor]],
        scales: list[torch.Tensor],
        frozen_b2: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        r0 = _rms_val_f32(x0).detach()
        u = _rms_norm_f32(cur_h)
        cur = x0 + r0 * model.core_wh(u)
        B, L, _ = cur.shape
        pos_full = torch.arange(L, device=cur.device, dtype=torch.int64)
        for idx, layer in enumerate(model.rec_layers):
            zn = layer.norm_attn(cur)
            q = layer.q_norm(_split_heads(layer.wq(zn), layer.n_heads))
            if layer.core_pos_enc != "nope":
                q = _apply_rope_nobreak(q, pos_full, layer.rope_frequencies)
            q_sc = q * scales[idx].to(q.dtype)
            ke, ve = kvs[idx][0].to(q.dtype), kvs[idx][1].to(q.dtype)
            kf, vf = frozen_b2[idx][0].to(q.dtype), frozen_b2[idx][1].to(q.dtype)
            k_all = torch.cat((ke, kf), dim=-2)
            v_all = torch.cat((ve, vf), dim=-2)
            # Chunked causal Dual-Bank attention with frozen Bank 2 (memory-safe for L=2048)
            outs = []
            blk = 512
            for s in range(0, L, blk):
                e = min(L, s + blk)
                pq = pos_full[s:e]
                dist = (pq[:, None] - pos_full[None, :]).to(torch.float32)
                ce = pos_full[None, :] <= pq[:, None]
                cz = ce & (dist < float(w_eff))
                if layer._const_damp_alphas is not None:
                    alibi = -layer._const_damp_alphas[:, None, None] * dist[None, :, :]
                    be = alibi.clone()
                    bz = alibi.clone()
                else:
                    be = torch.zeros((1, e - s, L), device=cur.device, dtype=torch.float32)
                    bz = torch.zeros((1, e - s, L), device=cur.device, dtype=torch.float32)
                if c_bias != 0.0:
                    be = be + c_bias * cz.unsqueeze(0).to(torch.float32)
                    bz = bz + c_bias * cz.unsqueeze(0).to(torch.float32)
                be = be.masked_fill(~ce.unsqueeze(0), float("-inf"))
                bz = bz.masked_fill(~cz.unsqueeze(0), float("-inf"))
                mask = torch.cat((be, bz), dim=-1).unsqueeze(0).to(q.dtype)
                o = F.scaled_dot_product_attention(
                    q_sc[:, :, s:e, :], k_all, v_all, attn_mask=mask, enable_gqa=layer.enable_gqa
                )
                outs.append(o)
            out_attn = layer.wo(_join_heads(torch.cat(outs, dim=-2)))
            cur = cur + out_attn
            cur = cur + layer.mlp(layer.norm_ff(cur))
        return cur

    full_nlls: list[float] = []
    drop_nlls: list[float] = []
    frz_nlls: list[float] = []
    d_drop_all: list[float] = []
    d_frz_all: list[float] = []
    d_drop_hard: list[float] = []
    d_frz_hard: list[float] = []
    kl_drop_list: list[float] = []
    kl_frz_list: list[float] = []

    for b_idx in range(n_blocks):
        pos = (b_idx * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).to(device)
        L = int(y.numel())
        pos_full = torch.arange(L, device=device, dtype=torch.int64)

        with amp:
            x0, _, _, _ = model.encode_prelude(x)
            scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
            h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)
            z1, _ = model._run_coda(h1, return_hidden_only=True)

            # Capture Bank 2 (K_live, V_live) at step t=2 entry from h_1 to test freezing live updates
            r0 = _rms_val_f32(x0).detach()
            s1_entry = x0 + r0 * model.core_wh(_rms_norm_f32(h1))
            frozen_b2: list[tuple[torch.Tensor, torch.Tensor]] = []
            cur_tmp = s1_entry
            for idx, layer in enumerate(model.rec_layers):
                zn = layer.norm_attn(cur_tmp)
                kr, vr = layer.wkv(zn).chunk(2, dim=-1)
                kl = layer.k_norm(_split_heads(kr, layer.n_kv_heads))
                vl = _split_heads(vr, layer.n_kv_heads)
                if layer.core_pos_enc != "nope":
                    kl = _apply_rope_nobreak(kl, pos_full, layer.rope_frequencies)
                frozen_b2.append((kl.detach(), vl.detach()))
                cur_tmp = model._dual_bank_step_layer_dense(layer, idx, cur_tmp, kvs[idx], scales[idx])

            # (a) Full Dual-Bank T=4
            cur_full = h1
            for _ in range(3):
                cur_full = model._step_rec(cur_full, x0, kvs, scales, orig_pos=None)
            z_full, _ = model._run_coda(cur_full, return_hidden_only=True)

            # (b) Drop Bank 2 at t>=2 (single-bank frozen KV_E only)
            orig_kv = model.kv_mode
            try:
                model.kv_mode = "frozen_kv"
                cur_drop = h1
                for _ in range(3):
                    cur_drop = model._step_rec(cur_drop, x0, kvs, scales, orig_pos=None)
            finally:
                model.kv_mode = orig_kv
            z_drop, _ = model._run_coda(cur_drop, return_hidden_only=True)

            # (c) Freeze Bank 2 to t=1 live KV across t=2..4
            cur_frz = h1
            for _ in range(3):
                cur_frz = _step_with_frozen_b2(cur_frz, x0, kvs, scales, frozen_b2)
            z_frz, _ = model._run_coda(cur_frz, return_hidden_only=True)

        # Compute tokenwise NLLs, Step-1 entropy mask, and KL(p_full || p_intervened)
        ent1 = torch.empty((L,), dtype=torch.float32, device=device)
        nll_f = torch.empty((L,), dtype=torch.float32, device=device)
        nll_d = torch.empty((L,), dtype=torch.float32, device=device)
        nll_z = torch.empty((L,), dtype=torch.float32, device=device)
        kl_d_sum = 0.0
        kl_z_sum = 0.0
        for s in range(0, L, 512):
            e = min(L, s + 512)
            yc = y[s:e].unsqueeze(-1)
            with amp:
                l1 = F.linear(z1[0, s:e], w_head)
                lf = F.linear(z_full[0, s:e], w_head)
                ld = F.linear(z_drop[0, s:e], w_head)
                lz = F.linear(z_frz[0, s:e], w_head)
            lp1 = F.log_softmax(l1.float(), dim=-1)
            ent1[s:e] = (-(lp1.exp() * lp1).sum(dim=-1)).clamp_min(0.0)
            lpf = F.log_softmax(lf.float(), dim=-1)
            lpd = F.log_softmax(ld.float(), dim=-1)
            lpz = F.log_softmax(lz.float(), dim=-1)
            pf = lpf.exp()
            nll_f[s:e] = -lpf.gather(-1, yc).squeeze(-1)
            nll_d[s:e] = -lpd.gather(-1, yc).squeeze(-1)
            nll_z[s:e] = -lpz.gather(-1, yc).squeeze(-1)
            kl_d_sum += float((pf * (lpf - lpd)).sum(dim=-1).clamp_min(0.0).sum().item())
            kl_z_sum += float((pf * (lpf - lpz)).sum(dim=-1).clamp_min(0.0).sum().item())

        hard_m = ent1 >= ent_tau
        if int(hard_m.sum().item()) < 4:
            hard_m = ent1 >= ent1.median()

        nf_m, nd_m, nz_m = float(nll_f.mean().item()), float(nll_d.mean().item()), float(nll_z.mean().item())
        full_nlls.append(nf_m)
        drop_nlls.append(nd_m)
        frz_nlls.append(nz_m)
        d_drop_all.append(nd_m - nf_m)
        d_frz_all.append(nz_m - nf_m)
        d_drop_hard.append(float((nll_d[hard_m] - nll_f[hard_m]).mean().item()))
        d_frz_hard.append(float((nll_z[hard_m] - nll_f[hard_m]).mean().item()))
        kl_drop_list.append(kl_d_sum / L)
        kl_frz_list.append(kl_z_sum / L)

    return {
        "n_blocks": n_blocks,
        "seq_len": seq_len,
        "ent_tau": ent_tau,
        "full_dual_bank_T4_nll": round(float(np.mean(full_nlls)), 5),
        "bank2_dropped_T4_nll": round(float(np.mean(drop_nlls)), 5),
        "bank2_frozen_t1_T4_nll": round(float(np.mean(frz_nlls)), 5),
        "delta_drop_all": _paired_ci95(d_drop_all),
        "delta_drop_hard": _paired_ci95(d_drop_hard),
        "delta_frozen_t1_all": _paired_ci95(d_frz_all),
        "delta_frozen_t1_hard": _paired_ci95(d_frz_hard),
        "kl_full_to_drop": _paired_ci95(kl_drop_list),
        "kl_full_to_frozen_t1": _paired_ci95(kl_frz_list),
    }


@torch.no_grad()
def probe6_midloop_activation_swap_and_randomize(
    model: FERNv5DualBankLM,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    n_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    """Probe 6: Causal mid-loop state swap / Gaussian randomize / zero-recurrence at T=4.

    Directly tests whether the recurrent state h_1 carries causal information into steps 2..4
    on top of the anchored Prelude evidence x_0 (complementing C0.1 state swap on D_4/S_4).
    """
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    w_head = model.lm_head.weight
    n_blk = max(2, n_blocks)
    xs, ys = [], []
    for b in range(n_blk):
        st = b * seq_len
        chunk = np.asarray(val_arr[st : st + seq_len + 1], dtype=np.int64)
        xs.append(torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device))
        ys.append(torch.from_numpy(chunk[1:]).unsqueeze(0).to(device))

    clean_nlls, swap_nlls, rand_nlls, zero_nlls = [], [], [], []
    d_swap, d_rand, d_zero = [], [], []
    kl_swap, kl_rand, kl_zero = [], [], []

    # Precompute donor h_1 states across blocks for distribution-matched cross-sequence swap
    h1_cache: list[torch.Tensor] = []
    for b in range(n_blk):
        with amp:
            x0_b, _, _, _ = model.encode_prelude(xs[b])
            scales_b = [l.precompute_scales(x0_b.dtype) for l in model.rec_layers]
            h1_b, _ = model._first_pass_and_build_kvs(x0_b, None, scales_b)
        h1_cache.append(h1_b.detach())

    gen = torch.Generator(device=device)
    gen.manual_seed(2027)

    for b in range(n_blk):
        x, y = xs[b], ys[b]
        donor = h1_cache[(b + 1) % n_blk]
        with amp:
            x0, _, _, _ = model.encode_prelude(x)
            scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
            h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)

            def _roll_from(h_init: torch.Tensor) -> torch.Tensor:
                cur = h_init
                for _ in range(3):
                    cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
                z, _ = model._run_coda(cur, return_hidden_only=True)
                return z

            rms_h1 = h1.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
            noise = torch.randn(h1.shape, generator=gen, device=device, dtype=torch.float32)
            noise = (noise / noise.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6) * rms_h1).to(h1.dtype)

            z_clean = _roll_from(h1)
            z_swap = _roll_from(donor.to(h1.dtype))
            z_rand = _roll_from(noise)
            z_zero = _roll_from(torch.zeros_like(h1))

            L = x.size(1)
            nc = ns = nr = nz = 0.0
            k_s = k_r = k_z = 0.0
            for s in range(0, L, 256):
                e = min(L, s + 256)
                yc = y[0, s:e].unsqueeze(-1)
                lpc = F.log_softmax(F.linear(z_clean[0, s:e], w_head).float(), dim=-1)
                lps = F.log_softmax(F.linear(z_swap[0, s:e], w_head).float(), dim=-1)
                lpr = F.log_softmax(F.linear(z_rand[0, s:e], w_head).float(), dim=-1)
                lpz = F.log_softmax(F.linear(z_zero[0, s:e], w_head).float(), dim=-1)
                pc = lpc.exp()
                nc += float((-lpc.gather(-1, yc)).sum().item())
                ns += float((-lps.gather(-1, yc)).sum().item())
                nr += float((-lpr.gather(-1, yc)).sum().item())
                nz += float((-lpz.gather(-1, yc)).sum().item())
                k_s += float((pc * (lpc - lps)).sum(dim=-1).clamp_min(0.0).sum().item())
                k_r += float((pc * (lpc - lpr)).sum(dim=-1).clamp_min(0.0).sum().item())
                k_z += float((pc * (lpc - lpz)).sum(dim=-1).clamp_min(0.0).sum().item())

        nc /= L; ns /= L; nr /= L; nz /= L
        clean_nlls.append(nc); swap_nlls.append(ns); rand_nlls.append(nr); zero_nlls.append(nz)
        d_swap.append(ns - nc); d_rand.append(nr - nc); d_zero.append(nz - nc)
        kl_swap.append(k_s / L); kl_rand.append(k_r / L); kl_zero.append(k_z / L)

    return {
        "n_blocks": n_blk,
        "seq_len": seq_len,
        "clean_T4_nll": round(float(np.mean(clean_nlls)), 5),
        "swap_h1_T4_nll": round(float(np.mean(swap_nlls)), 5),
        "rand_h1_T4_nll": round(float(np.mean(rand_nlls)), 5),
        "zero_h1_T4_nll": round(float(np.mean(zero_nlls)), 5),
        "delta_swap_h1": _paired_ci95(d_swap),
        "delta_rand_h1": _paired_ci95(d_rand),
        "delta_zero_h1": _paired_ci95(d_zero),
        "kl_clean_to_swap": _paired_ci95(kl_swap),
        "kl_clean_to_rand": _paired_ci95(kl_rand),
        "kl_clean_to_zero": _paired_ci95(kl_zero),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Mechanistic 3-Clock & Compute/Retain/Reuse Audit")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--max-T", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=8)
    p.add_argument("--ent-tau", type=float, default=2.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    tr_args = blob["args"]
    arch = tr_args["arch"]
    scale = tr_args["scale"]
    assert arch != "dense", "Clock mechanistic audit applies to recurrent architectures only."

    # Use eager attention path cleanly; Probe 3 computes exact fp32 attention matrices directly
    model, preset = _train_mod.build_model(arch, scale, use_flex=(device.type == "cuda"), device=device)
    model.load_state_dict(blob["model"])
    model.eval()
    val_arr = np.memmap(Path(args.data_dir) / "val.bin", dtype=np.uint16, mode="r")

    seq_len = 64 if args.smoke else preset["seq_len"]
    max_t = min(8, args.max_T) if args.smoke else args.max_T
    n_blk = 2 if args.smoke else args.n_blocks

    t0 = time.perf_counter()
    print(f"[CLOCK-AUDIT START] arch={arch} scale={scale} L={seq_len} max_T={max_t} n_blocks={n_blk} dev={device.type}", flush=True)

    p1 = probe1_dynamics_and_crr(model, arch, val_arr, seq_len, max_t, n_blk, device)
    p2 = probe2_causal_clock_interventions(model, arch, val_arr, seq_len, max(2, n_blk // 2), device)
    p3 = None
    p4 = None
    p5 = None
    p6 = None
    if isinstance(model, FERNv5DualBankLM) and model.kv_mode == "dual_bank_live" and not isinstance(model, _train_mod.StepClockedFERN):
        p3 = probe3_dual_bank_measure_and_routing(model, val_arr, seq_len, device)
        p4 = probe4_hole_free_early_exit(model, val_arr, seq_len, max(2, n_blk // 2), device, ent_tau=args.ent_tau)
        p5 = probe5_bank2_causal_intervention(model, val_arr, seq_len, max(2, n_blk // 2), device, ent_tau=args.ent_tau)
        p6 = probe6_midloop_activation_swap_and_randomize(model, val_arr, seq_len, max(2, n_blk // 2), device)

    report = {
        "ckpt": str(args.ckpt),
        "arch": arch,
        "scale": scale,
        "reg": tr_args.get("reg"),
        "seen_tokens": blob.get("seen_tokens"),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "probe1_dynamics_crr_and_step_probes": p1,
        "probe2_causal_clock_interventions": p2,
        "probe3_dual_bank_measure_and_routing": p3,
        "probe4_hole_free_early_exit": p4,
        "probe5_bank2_causal_intervention": p5,
        "probe6_midloop_activation_swap_and_randomize": p6,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact console summary
    sp = p1["step_id_linear_probes"]
    s_in = sp.get("in_horizon_T1_2_3_4", {})
    s_ex = sp.get("extrap_T5_8_12_16") or sp.get("extrap_T5_6_7_8") or {}
    t4_s = p1["by_step"].get("T4", {})
    tmax_s = p1["by_step"].get(f"T{max_t}", {})
    print(
        f"[CLOCK-AUDIT DONE {report['wall_sec']}s] arch={arch} | "
        f"T4 norm_ratio={t4_s.get('norm_ratio_vs_T1')} anchor_cos={t4_s.get('anchor_cos')} rel_d={t4_s.get('rel_delta')} | "
        f"T{max_t} harm_cond_T4={tmax_s.get('harm_rate_cond_T4_right')} | "
        f"StepProbe(1..4)={s_in.get('raw_acc')}/{s_in.get('unit_rms_acc')} "
        f"StepProbe(extrap)={s_ex.get('raw_acc')}/{s_ex.get('unit_rms_acc')} "
        f"MLP={s_ex.get('mlp_raw_acc')}/{s_ex.get('mlp_unit_rms_acc')} (shuf={s_ex.get('shuffled_control_acc')}/{s_ex.get('mlp_shuffled_control_acc')}) | "
        f"h1_shock2x_dNLL={p2['mid_loop_h1_scale_2p0x_dNLL']['mean']:+.5f}",
        flush=True,
    )
    if p3 is not None:
        fp = p3["fixed_point_s1_eq_x0"]
        print(
            f"  [PROBE3 -ln2] far_ratio(ln2)={fp['mean_far_ratio_ln2']} vs far_ratio(c=0)={fp['mean_far_ratio_c0']} | "
            f"KL(ln2)={fp['end_to_end_ln2']['kl_t0_to_t1']} vs KL(c=0)={fp['end_to_end_c0']['kl_t0_to_t1']} | "
            f"T4 Bank2 win_share={p3['real_step_bank2_routing']['T4']['mean_bank2_window_share']}",
            flush=True,
        )
    if p4 is not None:
        print(
            f"  [PROBE4 HoleFree] full={p4['hard_token_nll_full_T4']} "
            f"hole_free={p4['hard_token_nll_hole_free']} ({p4['delta_hole_free_vs_full']['mean']:+.4f}) "
            f"holed={p4['hard_token_nll_holed']} ({p4['delta_holed_vs_full']['mean']:+.4f})",
            flush=True,
        )
    if p5 is not None:
        print(
            f"  [PROBE5 Bank2-Causal] full={p5['full_dual_bank_T4_nll']} "
            f"drop={p5['bank2_dropped_T4_nll']} (all {p5['delta_drop_all']['mean']:+.4f}, hard {p5['delta_drop_hard']['mean']:+.4f}, KL={p5['kl_full_to_drop']['mean']:.4f}) | "
            f"frozen_t1={p5['bank2_frozen_t1_T4_nll']} (all {p5['delta_frozen_t1_all']['mean']:+.4f}, hard {p5['delta_frozen_t1_hard']['mean']:+.4f}, KL={p5['kl_full_to_frozen_t1']['mean']:.4f})",
            flush=True,
        )
    if p6 is not None:
        print(
            f"  [PROBE6 State-Swap] clean={p6['clean_T4_nll']} "
            f"swap_h1={p6['swap_h1_T4_nll']} ({p6['delta_swap_h1']['mean']:+.4f}, KL={p6['kl_clean_to_swap']['mean']:.4f}) | "
            f"rand_h1={p6['rand_h1_T4_nll']} ({p6['delta_rand_h1']['mean']:+.4f}, KL={p6['kl_clean_to_rand']['mean']:.4f}) | "
            f"zero_h1={p6['zero_h1_T4_nll']} ({p6['delta_zero_h1']['mean']:+.4f}, KL={p6['kl_clean_to_zero']['mean']:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
