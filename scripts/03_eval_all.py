"""Unified Evaluation Harness for FERN 125M Checkpoints.

Evaluates any checkpoint produced by `02_train_fern.py` across ALL paper tables:
  1) Standard NLP & Reasoning Benchmarks via `lm-eval==0.4.13` (`FERNLMEvalWrapper(think_steps=T)`):
     lambada_openai, hellaswag, piqa, winogrande, arc_easy, arc_challenge, mmlu,
     drop, gsm8k, bbh_fewshot, minerva_math500
  2) Axis 1 — Depth Extrapolation & Drift: held-out `val.bin` NLL across T = 1, 2, 4, 8, 16, 32, 64
  3) Axis 2 — Length Extrapolation & Constant-KV Memory Proof: L = 2048 -> 4096 -> 8192 NLL +
     actual measured peak VRAM (GB) and analytical KV cache (MB) at T = 16 & T = 64
  4) Axis 3 — Causal Reasoning & Latent Intervention: StateBench 4-Tier (D4 L12*/L16*) + S4 frontier + C0.1 swap
  5) Axis 4 — Zero-Parameter Test-Time Adaptive Depth Pareto & Difficulty Stratification:
     training-free halting via core residual delta, step KL (Huginn-style), and Step-1 entropy fast-exit,
     checked against fixed-depth, random-matched-T_avg (Popper control), and per-token Oracle envelopes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from torch.nn import functional as F

_HERE = Path(__file__).resolve().parent
_CAND_ROOTS = [_HERE.parent, _HERE, _HERE.parent / "experiments" / "20261204_s4_recurrent_lm_17m"]
for _root in _CAND_ROOTS:
    for _sub in (
        "scripts",
        "fern_h200_kit",
        "src",
        "experiments",
        "fern_resreg_stage",
        "fern_v5_dualbank_stage",
        "fern_v4_2_stage",
        "fern_v4_stage",
        "a100_scaling_kit/src",
    ):
        _p = _root / _sub
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

# Import model builder cleanly from sibling 02_train_fern.py
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_fern_mod", _HERE / "02_train_fern.py")
assert _spec is not None and _spec.loader is not None
_train_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train_mod)

from fern_v4 import chunked_linear_cross_entropy_v4  # noqa: E402
from kv_decode import generate_until_kv_cached, supports_kv_decode  # noqa: E402


# Exact two-sided Student-t 95% critical values (df = 1..30) for small-N block-level paired CIs.
_T95_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def _paired_ci95(values: list[float]) -> dict[str, Any]:
    """Compute mean, block-level 95% t-CI, and worst-block value (max for NLL/delta ↓)."""
    n = len(values)
    if n == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "worst": float("nan"), "n_blocks": 0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if n == 1:
        return {"mean": round(mean, 5), "ci95": [round(mean, 5), round(mean, 5)], "worst": round(mean, 5), "n_blocks": 1}
    se = float(arr.std(ddof=1) / math.sqrt(n))
    t_crit = _T95_TABLE.get(n - 1, 1.960)
    half = t_crit * se
    return {
        "mean": round(mean, 5),
        "ci95": [round(mean - half, 5), round(mean + half, 5)],
        "worst": round(float(arr.max()), 5),
        "n_blocks": n,
    }


def _effective_layers(model: torch.nn.Module, avg_t: float) -> float:
    n_pre = len(getattr(model, "prelude", ()))
    core_list = getattr(model, "rec_layers", None)
    if core_list is None:
        core_list = getattr(model, "core_layers", ())
    n_core = len(core_list)
    n_coda = len(getattr(model, "coda", ()))
    if n_core == 0:
        return float(len(getattr(model, "layers", ())))
    return round(n_pre + float(avg_t) * n_core + n_coda, 3)


def _select_halting_steps(
    metric: torch.Tensor,
    thresh: float,
    start_step: int,
    max_t: int,
) -> torch.Tensor:
    """Return 1-based exit step in [start_step, max_t] for first step where metric < thresh.

    metric shape: (M, N) corresponding to steps [start_step, ..., max_t].
    """
    below = metric < thresh
    any_below = below.any(dim=0)
    first_idx = below.to(torch.int64).argmax(dim=0)
    steps = torch.where(
        any_below,
        first_idx + start_step,
        torch.full_like(first_idx, max_t),
    )
    return steps


@torch.no_grad()
def eval_adaptive_depth(
    model: torch.nn.Module,
    val_arr: np.memmap | np.ndarray,
    seq_len: int,
    max_T: int,
    n_blocks: int,
    device: torch.device,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """Zero-parameter test-time adaptive depth benchmark with Popper random-matched controls.

    In a single multi-depth pass per block (1..max_T), evaluates:
      1) state_rel_delta: core-state convergence ||h_t - h_{t-1}|| / ||h_t|| < eps (0 extra Coda/head calls)
      2) kl_exit: consecutive output KL D_KL(p_t || p_{t-1}) < tau (Huginn canonical test-time halting)
      3) entropy_t1_gate_to_T4: Step-1 entropy H(p_1) < tau -> T=1 else T=4 (zero-param DMO gate)
      4) entropy_t1_then_kl: Step-1 entropy H(p_1) < tau -> T=1 else KL<0.01 up to max_T
      5) Difficulty stratification (Q1 easiest .. Q4 hardest by H(p_1))
      6) Exact T=4 -> max_T NLL drift decomposition: d_nll = (p_4 - e_y)^T(z_T - z_4) + D_KL(p_4 || p_T)
    """
    assert max_T >= 2, f"eval_adaptive_depth requires max_T >= 2, got {max_T}"
    model.eval()
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    depths = tuple(range(1, max_T + 1))
    has_t4 = max_T >= 4
    ref_t = 4 if has_t4 else max_T

    delta_grid = (0.50, 0.30, 0.20, 0.12, 0.07, 0.04, 0.02)
    kl_grid = (0.20, 0.08, 0.03, 0.01, 0.003, 0.001, 0.0003)
    ent_grid = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5)
    kl_followup_tau = 0.01

    policy_specs: dict[str, list[tuple[str, float]]] = {
        "state_rel_delta": [(f"eps={e:g}", e) for e in delta_grid],
        "kl_exit": [(f"tau={t:g}", t) for t in kl_grid],
        "entropy_t1_then_kl": [(f"H1<{h:g}_kl0.01", h) for h in ent_grid],
    }
    if has_t4:
        policy_specs["entropy_t1_gate_to_T4"] = [(f"H1<{h:g}_to_T4", h) for h in ent_grid]

    # Per-block accumulators for exact block-level paired 95% CIs
    fixed_blk: dict[int, list[float]] = {t: [] for t in depths}
    oracle_all_blk: list[float] = []
    oracle_14_blk: list[float] = []
    dmo_mix_blk: list[float] = []
    dmo_stats = {"n_tok": 0, "n_better": 0, "n_worse": 0, "s_gain": 0.0, "s_loss": 0.0}

    pol_acc: dict[str, dict[str, dict[str, Any]]] = {
        pname: {
            lbl: {
                "nll_blk": [],
                "rand_blk": [],
                "diff_rand_blk": [],
                "diff_t1_blk": [],
                "diff_ref_blk": [],
                "avg_t_blk": [],
                "exit_counts": np.zeros(max_T, dtype=np.int64),
            }
            for lbl, _ in specs
        }
        for pname, specs in policy_specs.items()
    }

    # Global lightweight token arrays for exact H(p_1) quartile stratification & worst-1% drift
    all_ent1: list[np.ndarray] = []
    all_nll_t1: list[np.ndarray] = []
    all_nll_t2: list[np.ndarray] = []
    all_nll_tref: list[np.ndarray] = []
    all_nll_tmax: list[np.ndarray] = []
    all_delta_t2: list[np.ndarray] = []
    all_kl_t2: list[np.ndarray] = []
    all_drift_4_tmax: list[np.ndarray] = []
    drift_sums = {"d_nll": 0.0, "kl_4_T": 0.0, "grad_align": 0.0, "n_tok": 0}

    t0 = time.perf_counter()
    w_head = model.lm_head.weight
    log_a, log_1ma = math.log(0.75), math.log(0.25)

    for b_idx in range(n_blocks):
        pos = (b_idx * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).to(device)  # (L,)
        L = int(y.numel())

        with amp:
            h_coda_dict, h_core_dict = model.forward_multi_depth(
                x, depths=depths, compute_aux=False, return_core_states=True
            )

        # Collect compact per-token matrices for this block on CPU/device: (max_T, L)
        nll_mat = torch.empty((max_T, L), dtype=torch.float32, device=device)
        delta_mat = torch.empty((max_T - 1, L), dtype=torch.float32, device=device)
        kl_mat = torch.empty((max_T - 1, L), dtype=torch.float32, device=device)
        ent1 = torch.empty((L,), dtype=torch.float32, device=device)
        kl_4_tmax = torch.empty((L,), dtype=torch.float32, device=device) if has_t4 and max_T > 4 else None

        # 1) Core relative residual deltas (zero Coda/head work!)
        for idx_step in range(max_T - 1):
            t_cur = idx_step + 2
            h_prev = h_core_dict[t_cur - 1][0].float()
            h_cur = h_core_dict[t_cur][0].float()
            diff_n = (h_cur - h_prev).norm(dim=-1)
            cur_n = h_cur.norm(dim=-1).clamp_min(1e-8)
            delta_mat[idx_step] = diff_n / cur_n

        # 2) Chunked vocab projection (keeps peak logits VRAM < 250 MB)
        for s in range(0, L, chunk_size):
            e = min(L, s + chunk_size)
            yc = y[s:e]
            prev_log_p = None
            p4_chunk = None
            log_p4_chunk = None
            for t in depths:
                zc = h_coda_dict[t][0, s:e]
                with amp:
                    lg = F.linear(zc, w_head)
                lg_f = lg.float()
                log_p = F.log_softmax(lg_f, dim=-1)
                p = log_p.exp()
                nll_mat[t - 1, s:e] = -log_p.gather(-1, yc.unsqueeze(-1)).squeeze(-1)
                if t == 1:
                    ent1[s:e] = (-(p * log_p).sum(dim=-1)).clamp_min(0.0)
                else:
                    assert prev_log_p is not None
                    kl_mat[t - 2, s:e] = (p * (log_p - prev_log_p)).sum(dim=-1).clamp_min(0.0)
                if has_t4 and max_T > 4 and t == 4:
                    p4_chunk = p
                    log_p4_chunk = log_p
                if has_t4 and max_T > 4 and t == max_T:
                    assert p4_chunk is not None and log_p4_chunk is not None and kl_4_tmax is not None
                    kl_4_tmax[s:e] = (p4_chunk * (log_p4_chunk - log_p)).sum(dim=-1).clamp_min(0.0)
                prev_log_p = log_p

        # 3) Fixed depth & Oracle / DMO metrics on this block
        fixed_means = nll_mat.mean(dim=-1)  # (max_T,)
        for t in depths:
            fixed_blk[t].append(float(fixed_means[t - 1].item()))
        oracle_all_blk.append(float(nll_mat.min(dim=0).values.mean().item()))

        if has_t4:
            l1 = nll_mat[0]
            l4 = nll_mat[3]
            lmix = -torch.logaddexp(log_1ma - l1, log_a - l4)
            dmo_mix_blk.append(float(lmix.mean().item()))
            oracle_14_blk.append(float(torch.minimum(l1, l4).mean().item()))
            diff14 = l1 - l4
            better = diff14 > 0
            worse = diff14 < 0
            dmo_stats["n_tok"] += L
            dmo_stats["n_better"] += int(better.sum().item())
            dmo_stats["n_worse"] += int(worse.sum().item())
            dmo_stats["s_gain"] += float(diff14[better].sum().item())
            dmo_stats["s_loss"] += float((-diff14[worse]).sum().item())

        if has_t4 and max_T > 4 and kl_4_tmax is not None:
            d_nll_vec = nll_mat[max_T - 1] - nll_mat[3]
            grad_align_vec = d_nll_vec - kl_4_tmax
            drift_sums["d_nll"] += float(d_nll_vec.sum().item())
            drift_sums["kl_4_T"] += float(kl_4_tmax.sum().item())
            drift_sums["grad_align"] += float(grad_align_vec.sum().item())
            drift_sums["n_tok"] += L
            all_drift_4_tmax.append(d_nll_vec.detach().cpu().numpy())

        all_ent1.append(ent1.detach().cpu().numpy())
        all_nll_t1.append(nll_mat[0].detach().cpu().numpy())
        all_nll_t2.append(nll_mat[1].detach().cpu().numpy())
        all_nll_tref.append(nll_mat[ref_t - 1].detach().cpu().numpy())
        all_nll_tmax.append(nll_mat[max_T - 1].detach().cpu().numpy())
        all_delta_t2.append(delta_mat[0].detach().cpu().numpy())
        all_kl_t2.append(kl_mat[0].detach().cpu().numpy())

        # 4) Evaluate every zero-parameter adaptive policy + exact random-matched control
        pos_idx = torch.arange(L, device=device)
        kl_follow_steps = _select_halting_steps(kl_mat, kl_followup_tau, start_step=2, max_t=max_T)

        def _record_policy(pname: str, lbl: str, steps_1b: torch.Tensor) -> None:
            sel_nll = float(nll_mat[steps_1b - 1, pos_idx].mean().item())
            avg_t = float(steps_1b.float().mean().item())
            counts = torch.bincount(steps_1b - 1, minlength=max_T)
            probs = counts.float() / float(L)
            # Exact analytical expected NLL under random depth assignment with identical exit histogram
            rand_nll = float((probs * fixed_means).sum().item())
            t1_nll = float(fixed_means[0].item())
            tref_nll = float(fixed_means[ref_t - 1].item())
            slot = pol_acc[pname][lbl]
            slot["nll_blk"].append(sel_nll)
            slot["rand_blk"].append(rand_nll)
            slot["diff_rand_blk"].append(sel_nll - rand_nll)
            slot["diff_t1_blk"].append(sel_nll - t1_nll)
            slot["diff_ref_blk"].append(sel_nll - tref_nll)
            slot["avg_t_blk"].append(avg_t)
            slot["exit_counts"] += counts.detach().cpu().numpy()

        for lbl, eps in policy_specs["state_rel_delta"]:
            steps = _select_halting_steps(delta_mat, eps, start_step=2, max_t=max_T)
            _record_policy("state_rel_delta", lbl, steps)

        for lbl, tau in policy_specs["kl_exit"]:
            steps = _select_halting_steps(kl_mat, tau, start_step=2, max_t=max_T)
            _record_policy("kl_exit", lbl, steps)

        for lbl, h_tau in policy_specs["entropy_t1_then_kl"]:
            steps = torch.where(ent1 < h_tau, torch.ones_like(kl_follow_steps), kl_follow_steps)
            _record_policy("entropy_t1_then_kl", lbl, steps)

        if has_t4:
            ones = torch.ones((L,), dtype=torch.int64, device=device)
            fours = torch.full((L,), 4, dtype=torch.int64, device=device)
            for lbl, h_tau in policy_specs["entropy_t1_gate_to_T4"]:
                steps = torch.where(ent1 < h_tau, ones, fours)
                _record_policy("entropy_t1_gate_to_T4", lbl, steps)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_sec = round(time.perf_counter() - t0, 2)

    # Summarize fixed baselines
    fixed_summary = {}
    for t in depths:
        m = float(np.mean(fixed_blk[t]))
        fixed_summary[f"T{t}"] = {
            "nll": round(m, 4),
            "ppl": round(math.exp(min(20.0, m)), 2),
            "effective_layers": _effective_layers(model, float(t)),
        }

    # Summarize policies
    policies_out: dict[str, list[dict[str, Any]]] = {}
    for pname, specs in policy_specs.items():
        rows = []
        for lbl, thresh in specs:
            slot = pol_acc[pname][lbl]
            mean_nll = float(np.mean(slot["nll_blk"]))
            mean_rand = float(np.mean(slot["rand_blk"]))
            avg_t = float(np.mean(slot["avg_t_blk"]))
            tot_c = max(1, int(slot["exit_counts"].sum()))
            hist = {f"T{t}": round(float(slot["exit_counts"][t - 1]) / tot_c, 4) for t in depths}
            rows.append({
                "label": lbl,
                "threshold": thresh,
                "avg_T": round(avg_t, 3),
                "effective_layers": _effective_layers(model, avg_t),
                "compute_ratio_vs_ref": round(avg_t / float(ref_t), 4),
                "nll": round(mean_nll, 4),
                "ppl": round(math.exp(min(20.0, mean_nll)), 2),
                "random_matched_nll": round(mean_rand, 4),
                "delta_vs_random_matched": _paired_ci95(slot["diff_rand_blk"]),
                "delta_vs_T1": _paired_ci95(slot["diff_t1_blk"]),
                f"delta_vs_T{ref_t}": _paired_ci95(slot["diff_ref_blk"]),
                "exit_hist": hist,
            })
        policies_out[pname] = rows

    # Difficulty stratification by Step-1 entropy H(p_1) quartiles
    ent1_cat = np.concatenate(all_ent1)
    nll1_cat = np.concatenate(all_nll_t1)
    nll2_cat = np.concatenate(all_nll_t2)
    nllr_cat = np.concatenate(all_nll_tref)
    nllm_cat = np.concatenate(all_nll_tmax)
    del2_cat = np.concatenate(all_delta_t2)
    kl2_cat = np.concatenate(all_kl_t2)
    order = np.argsort(ent1_cat, kind="mergesort")
    splits = np.array_split(order, 4)
    quartiles = []
    for qi, idx_q in enumerate(splits):
        if idx_q.size == 0:
            continue
        lo_q = float(ent1_cat[idx_q[0]])
        hi_q = float(ent1_cat[idx_q[-1]])
        m1 = float(nll1_cat[idx_q].mean())
        m2 = float(nll2_cat[idx_q].mean())
        mr = float(nllr_cat[idx_q].mean())
        mm = float(nllm_cat[idx_q].mean())
        quartiles.append({
            "quartile": f"Q{qi + 1}_{'easiest' if qi == 0 else ('hardest' if qi == 3 else 'mid')}",
            "n_tokens": int(idx_q.size),
            "H1_range": [round(lo_q, 3), round(hi_q, 3)],
            "mean_H1": round(float(ent1_cat[idx_q].mean()), 3),
            "nll_T1": round(m1, 4),
            "nll_T2": round(m2, 4),
            f"nll_T{ref_t}": round(mr, 4),
            f"nll_T{max_T}": round(mm, 4),
            f"gain_T1_to_T{ref_t}_up": round(m1 - mr, 4),
            f"gain_T1_to_T{max_T}_up": round(m1 - mm, 4),
            "mean_delta_T2": round(float(del2_cat[idx_q].mean()), 4),
            "mean_kl_T2": round(float(kl2_cat[idx_q].mean()), 4),
        })

    # DMO & Oracle summary
    dmo_oracle: dict[str, Any] = {
        f"nll_oracle_1_to_T{max_T}": round(float(np.mean(oracle_all_blk)), 4),
    }
    if has_t4:
        nt = max(1, dmo_stats["n_tok"])
        dmo_oracle.update({
            "nll_T1": fixed_summary["T1"]["nll"],
            "nll_T4": fixed_summary["T4"]["nll"],
            "nll_mix_a75_T1_T4": round(float(np.mean(dmo_mix_blk)), 4),
            "nll_oracle_T1_T4": round(float(np.mean(oracle_14_blk)), 4),
            "frac_T4_better": round(dmo_stats["n_better"] / nt, 4),
            "mean_gain_better": round(dmo_stats["s_gain"] / max(1, dmo_stats["n_better"]), 4),
            "mean_loss_worse": round(dmo_stats["s_loss"] / max(1, dmo_stats["n_worse"]), 4),
        })

    # Drift decomposition (T=4 -> max_T)
    drift_decomp = None
    if has_t4 and max_T > 4 and drift_sums["n_tok"] > 0:
        nt = float(drift_sums["n_tok"])
        dr_cat = np.concatenate(all_drift_4_tmax)
        pos_dr = np.maximum(dr_cat, 0.0)
        tot_pos = float(pos_dr.sum())
        k1 = max(1, int(math.ceil(0.01 * dr_cat.size)))
        top1_pos = float(np.partition(pos_dr, -k1)[-k1:].sum())
        drift_decomp = {
            "from_T": 4,
            "to_T": max_T,
            "d_nll": round(drift_sums["d_nll"] / nt, 5),
            "grad_align_term": round(drift_sums["grad_align"] / nt, 5),
            "kl_drift_term": round(drift_sums["kl_4_T"] / nt, 5),
            "worst_1pct_pos_share": round(top1_pos / max(1e-12, tot_pos), 4),
        }

    return {
        "protocol": {
            "seq_len": seq_len,
            "n_blocks": n_blocks,
            "n_tokens": int(ent1_cat.size),
            "max_T": max_T,
            "ref_T": ref_t,
            "wall_sec": wall_sec,
            "directions": {"nll": "down", "ppl": "down", "delta_vs_baseline": "down", "gain_T1_to_T": "up"},
        },
        "fixed_depth": fixed_summary,
        "dmo_oracle": dmo_oracle,
        "policies": policies_out,
        "difficulty_quartiles_by_H1": quartiles,
        "drift_decomp_T4_to_Tmax": drift_decomp,
    }


@torch.no_grad()
def forward_adaptive_logits(
    model: torch.nn.Module,
    x: torch.Tensor,
    max_T: int,
    kl_tau: float = 0.0,
    ent_t1_tau: float = 0.0,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, dict[str, int]]:
    """Zero-parameter per-token adaptive halting logits for downstream lm_eval queries.

    When ent_t1_tau > 0, tokens with H(p_1) < ent_t1_tau exit at T=1.
    Remaining tokens halt at the first step t >= 2 where D_KL(p_t || p_{t-1}) < kl_tau (if kl_tau > 0),
    or run to max_T. If `valid_mask` (B, L) bool is provided, avg_T and exit_counts exclude right-padding.
    Returns (selected_logits_fp32, avg_T, exit_counts).
    """
    depths = tuple(range(1, max_T + 1))
    h_coda_dict = model.forward_multi_depth(x, depths=depths, compute_aux=False, return_core_states=False)
    w_head = model.lm_head.weight
    B, L = x.shape
    vm = valid_mask if valid_mask is not None else torch.ones((B, L), dtype=torch.bool, device=x.device)
    n_valid = max(1, int(vm.sum().item()))

    lg1 = F.linear(h_coda_dict[1], w_head).float()
    if max_T == 1:
        return lg1, 1.0, {"T1": n_valid}
    if kl_tau <= 0.0 and ent_t1_tau <= 0.0:
        lg_max = F.linear(h_coda_dict[max_T], w_head).float()
        return lg_max, float(max_T), {f"T{max_T}": n_valid}

    log_p_prev = F.log_softmax(lg1, dim=-1)
    p_prev = log_p_prev.exp()
    out_lg = lg1.clone()
    exit_step = torch.full((B, L), max_T, dtype=torch.int64, device=x.device)
    halted = torch.zeros((B, L), dtype=torch.bool, device=x.device)

    if ent_t1_tau > 0.0:
        ent1 = (-(p_prev * log_p_prev).sum(dim=-1)).clamp_min(0.0)
        halt1 = ent1 < ent_t1_tau
        halted = halt1
        exit_step = torch.where(halt1, torch.ones_like(exit_step), exit_step)

    for t in range(2, max_T + 1):
        if bool((halted | (~vm)).all().item()):
            break
        lg_t = F.linear(h_coda_dict[t], w_head).float()
        log_p_t = F.log_softmax(lg_t, dim=-1)
        p_t = log_p_t.exp()
        still_active = ~halted
        out_lg = torch.where(still_active.unsqueeze(-1), lg_t, out_lg)
        if kl_tau > 0.0 and t < max_T:
            kl_t = (p_t * (log_p_t - log_p_prev)).sum(dim=-1).clamp_min(0.0)
            newly_halted = still_active & (kl_t < kl_tau)
            exit_step = torch.where(newly_halted, torch.full_like(exit_step, t), exit_step)
            halted = halted | newly_halted
        log_p_prev = log_p_t

    valid_steps = exit_step[vm]
    avg_t = float(valid_steps.float().mean().item())
    cnts = torch.bincount(valid_steps - 1, minlength=max_T).cpu().tolist()
    hist = {f"T{i + 1}": int(cnts[i]) for i in range(max_T)}
    return out_lg, avg_t, hist


@torch.no_grad()
def eval_val_nll(
    model: torch.nn.Module,
    is_dense: bool,
    val_arr: np.memmap,
    seq_len: int,
    think_steps: int,
    n_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    losses = []
    t0 = time.perf_counter()
    for i in range(n_blocks):
        pos = (i * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        with amp:
            h = model(x, return_hidden_only=True) if is_dense else model(x, think_steps=think_steps, return_hidden_only=True)
            l = chunked_linear_cross_entropy_v4(h, model.lm_head.weight, y, chunk_size=1024)
        losses.append(float(l.item()))
    if device.type == "cuda":
        torch.cuda.synchronize()
    mean_nll = float(np.mean(losses))
    vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    kv_mb = None if is_dense else model.analytical_kv_mb(seq_len, think_steps)
    return {
        "nll": round(mean_nll, 4),
        "ppl": round(math.exp(min(20.0, mean_nll)), 2),
        "peak_vram_gb": vram,
        "analytical_kv_mb": kv_mb,
        "ms_per_block": round(1000.0 * (time.perf_counter() - t0) / max(1, n_blocks), 1),
    }


@torch.no_grad()
def score_loglikelihood_pairs_batched(
    logits_fn: Any,
    items: list[tuple[list[int], list[int]]],
    eot_id: int,
    device: torch.device,
    batch_size: int = 32,
    max_batch_tokens: int = 8192,
) -> list[tuple[float, bool]]:
    """Length-sorted strictly-causal right-padded batched loglikelihood scoring.

    Each item is `(x_seq, y_cont)` where `y_cont` aligns with the final `len(y_cont)` positions of `x_seq`.
    Because both short causal conv and causal attention are strictly backward-looking, right-padding
    has zero mathematical effect on logits at indices `< len(x_seq)`.
    """
    n = len(items)
    results: list[tuple[float, bool]] = [(0.0, True)] * n
    non_empty = [i for i, (xs, yc) in enumerate(items) if len(yc) > 0 and len(xs) > 0]
    non_empty.sort(key=lambda i: len(items[i][0]))

    idx_ptr = 0
    while idx_ptr < len(non_empty):
        batch_indices: list[int] = []
        max_l = 0
        while idx_ptr < len(non_empty) and len(batch_indices) < max(1, batch_size):
            cand = non_empty[idx_ptr]
            cand_l = len(items[cand][0])
            new_max = max(max_l, cand_l)
            if batch_indices and (len(batch_indices) + 1) * new_max > max_batch_tokens:
                break
            batch_indices.append(cand)
            max_l = new_max
            idx_ptr += 1

        B = len(batch_indices)
        x_pad = torch.full((B, max_l), eot_id, dtype=torch.long, device=device)
        valid_mask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
        lens: list[int] = []
        for bi, orig_i in enumerate(batch_indices):
            xs = items[orig_i][0]
            li = len(xs)
            lens.append(li)
            x_pad[bi, :li] = torch.tensor(xs, dtype=torch.long, device=device)
            valid_mask[bi, :li] = True

        lg_batch = logits_fn(x_pad, valid_mask)
        for bi, orig_i in enumerate(batch_indices):
            li = lens[bi]
            yc = items[orig_i][1]
            cl = len(yc)
            lg_i = lg_batch[bi, li - cl : li, :]
            y_t = torch.tensor(yc, dtype=torch.long, device=device)
            ll = float(F.log_softmax(lg_i, dim=-1).gather(-1, y_t.unsqueeze(-1)).sum().item())
            is_greedy = bool((lg_i.argmax(dim=-1) == y_t).all().item())
            results[orig_i] = (ll, is_greedy)
    return results


@torch.no_grad()
def generate_until_batched(
    logits_fn: Any,
    items: list[tuple[list[int], list[str], int]],
    tok_decode: Any,
    eot_id: int,
    max_len: int,
    device: torch.device,
    batch_size: int = 32,
    max_batch_tokens: int = 16384,
) -> list[str]:
    """Length-sorted strictly-causal right-padded cursor-batched greedy generation.

    Because every operator (causal conv1d + causal attention + RoPE) is strictly backward-looking,
    aligning each prompt at index 0 and advancing per-sample cursors `cur_lens[b]` produces the
    exact same greedy tokens as B=1 unbatched decoding with zero left-padding RoPE/mask drift.
    """
    n = len(items)
    if n == 0:
        return []
    results: list[str] = [""] * n

    norm_items: list[tuple[list[int], list[str], int]] = []
    for p_ids, untils, mt in items:
        mt_c = max(1, min(int(mt), max_len - 1))
        p_c = p_ids[-(max_len - mt_c) :] if p_ids else [eot_id]
        if not p_c:
            p_c = [eot_id]
        u_clean = [u for u in untils if isinstance(u, str) and len(u) > 0]
        norm_items.append((p_c, u_clean, mt_c))

    order = sorted(range(n), key=lambda i: len(norm_items[i][0]))
    ptr = 0
    while ptr < n:
        batch_idx: list[int] = []
        max_total = 0
        while ptr < n and len(batch_idx) < max(1, batch_size):
            cand = order[ptr]
            cand_tot = len(norm_items[cand][0]) + norm_items[cand][2]
            new_max = max(max_total, cand_tot)
            if batch_idx and (len(batch_idx) + 1) * new_max > max_batch_tokens:
                break
            batch_idx.append(cand)
            max_total = new_max
            ptr += 1

        B = len(batch_idx)
        x_buf = torch.full((B, max_total), eot_id, dtype=torch.long, device=device)
        cur_lens: list[int] = []
        gen_ids: list[list[int]] = []
        mts: list[int] = []
        untils_b: list[list[str]] = []
        for bi, orig_i in enumerate(batch_idx):
            p_c, u_c, mt_c = norm_items[orig_i]
            lp = len(p_c)
            x_buf[bi, :lp] = torch.tensor(p_c, dtype=torch.long, device=device)
            cur_lens.append(lp)
            gen_ids.append([])
            mts.append(mt_c)
            untils_b.append(u_c)

        active_orig = list(batch_idx)
        while active_orig:
            cur_max = max(cur_lens)
            x_in = x_buf[:, :cur_max]
            lens_t = torch.tensor(cur_lens, dtype=torch.long, device=device)
            vm = torch.arange(cur_max, device=device).unsqueeze(0) < lens_t.unsqueeze(1)
            lg = logits_fn(x_in, vm)
            row_idx = torch.arange(len(active_orig), device=device)
            next_toks = lg[row_idx, lens_t - 1].argmax(dim=-1).tolist()

            keep: list[int] = []
            for bi, orig_i in enumerate(active_orig):
                nt = int(next_toks[bi])
                gen_ids[bi].append(nt)
                txt = tok_decode(gen_ids[bi])
                hit_stop = any(u in txt for u in untils_b[bi])
                if hit_stop or len(gen_ids[bi]) >= mts[bi] or cur_lens[bi] >= max_total:
                    for u in untils_b[bi]:
                        if u in txt:
                            txt = txt.split(u)[0]
                    results[orig_i] = txt
                else:
                    x_buf[bi, cur_lens[bi]] = nt
                    cur_lens[bi] += 1
                    keep.append(bi)

            if len(keep) == len(active_orig):
                continue
            if not keep:
                break
            keep_t = torch.tensor(keep, dtype=torch.long, device=device)
            x_buf = x_buf.index_select(0, keep_t)
            active_orig = [active_orig[k] for k in keep]
            cur_lens = [cur_lens[k] for k in keep]
            gen_ids = [gen_ids[k] for k in keep]
            mts = [mts[k] for k in keep]
            untils_b = [untils_b[k] for k in keep]

    return results


def eval_lmeval_suite(
    model: torch.nn.Module,
    is_dense: bool,
    think_steps: int,
    tasks: list[str],
    max_len: int,
    limit: int | None,
    device: torch.device,
    adaptive_kl_tau: float = 0.0,
    adaptive_ent_t1: float = 0.0,
    eval_batch_size: int = 32,
    gen_batch_size: int = 32,
    max_gen_toks_cap: int = 512,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    import lm_eval
    import tiktoken
    from lm_eval.api.model import LM

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    use_adaptive = (not is_dense) and (think_steps > 1) and (adaptive_kl_tau > 0.0 or adaptive_ent_t1 > 0.0)
    adapt_tracker: dict[str, Any] = {"tokens": 0, "sum_T": 0.0, "exit_counts": {}}

    class _Wrapper(LM):
        def __init__(self):
            super().__init__()
            self._amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))

        @property
        def eot_token_id(self): return eot
        @property
        def max_length(self): return max_len
        @property
        def max_gen_toks(self): return max_gen_toks_cap
        @property
        def batch_size(self): return eval_batch_size
        @property
        def device(self): return device
        def tok_encode(self, string: str, **kwargs): return enc.encode_ordinary(string)
        def tok_decode(self, tokens, **kwargs): return enc.decode(tokens)

        @torch.no_grad()
        def _logits(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
            with self._amp:
                if is_dense:
                    return model(x).float()
                if use_adaptive:
                    lg, avg_t, hist = forward_adaptive_logits(
                        model, x, max_T=think_steps, kl_tau=adaptive_kl_tau, ent_t1_tau=adaptive_ent_t1, valid_mask=valid_mask
                    )
                    n_tok = int(valid_mask.sum().item()) if valid_mask is not None else int(x.numel())
                    adapt_tracker["tokens"] += n_tok
                    adapt_tracker["sum_T"] += avg_t * n_tok
                    for k, v in hist.items():
                        adapt_tracker["exit_counts"][k] = adapt_tracker["exit_counts"].get(k, 0) + v
                    return lg
                return model(x, think_steps=think_steps).float()

        @torch.no_grad()
        def loglikelihood(self, requests):
            items: list[tuple[list[int], list[int]]] = []
            for req in requests:
                ctx, cont = req.args
                c_ids = self.tok_encode(cont)
                if not c_ids:
                    items.append(([], []))
                    continue
                inp = ((self.tok_encode(ctx) if ctx else [eot]) + c_ids)[-max_len:]
                cl = min(len(c_ids), len(inp) - 1)
                items.append((inp[:-1], inp[-cl:]))
            return score_loglikelihood_pairs_batched(
                self._logits, items, eot_id=eot, device=device, batch_size=eval_batch_size, max_batch_tokens=8192
            )

        @torch.no_grad()
        def loglikelihood_rolling(self, requests):
            out = []
            for req in requests:
                (text,) = req.args
                ids = [eot] + self.tok_encode(text)[: max_len - 1]
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                y = torch.tensor(ids[1:], dtype=torch.long, device=device)
                lg = self._logits(x)[0]
                ll = float(F.log_softmax(lg, dim=-1).gather(-1, y.unsqueeze(-1)).sum().item())
                out.append((ll,))
            return out

        @torch.no_grad()
        def generate_until(self, requests):
            items: list[tuple[list[int], list[str], int]] = []
            for req in requests:
                ctx, gkw = req.args
                until = gkw.get("until", ["\n"])
                if isinstance(until, str):
                    until = [until]
                mt = min(int(gkw.get("max_gen_toks", max_gen_toks_cap)), max_gen_toks_cap)
                items.append((self.tok_encode(ctx), list(until), mt))
            if supports_kv_decode(model, is_dense=is_dense, use_adaptive=use_adaptive):
                return generate_until_kv_cached(
                    model,
                    is_dense=is_dense,
                    think_steps=think_steps,
                    items=items,
                    tok_decode=self.tok_decode,
                    eot_id=eot,
                    max_len=max_len,
                    device=device,
                    batch_size=gen_batch_size,
                    max_batch_tokens=max(16384, gen_batch_size * max_len),
                    use_adaptive=use_adaptive,
                    adaptive_kl_tau=adaptive_kl_tau,
                    adaptive_ent_t1=adaptive_ent_t1,
                    adapt_tracker=adapt_tracker if use_adaptive else None,
                )
            return generate_until_batched(
                self._logits,
                items,
                tok_decode=self.tok_decode,
                eot_id=eot,
                max_len=max_len,
                device=device,
                batch_size=gen_batch_size,
                max_batch_tokens=max(8192, gen_batch_size * max_len // 2),
            )

    res = lm_eval.simple_evaluate(
        model=_Wrapper(), tasks=tasks, limit=limit, log_samples=False, verbosity="ERROR",
    )
    adapt_summary = None
    if use_adaptive and adapt_tracker["tokens"] > 0:
        avg_t = adapt_tracker["sum_T"] / adapt_tracker["tokens"]
        adapt_summary = {
            "max_T": think_steps,
            "adaptive_kl_tau": adaptive_kl_tau,
            "adaptive_ent_t1": adaptive_ent_t1,
            "avg_T": round(avg_t, 3),
            "effective_layers": _effective_layers(model, avg_t),
            "tokens": int(adapt_tracker["tokens"]),
            "exit_counts": adapt_tracker["exit_counts"],
        }
    return res["results"], adapt_summary


def main() -> None:
    p = argparse.ArgumentParser(description="Unified FERN 125M Evaluation Harness")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--tasks", type=str, default="lambada_openai,hellaswag,piqa,winogrande,arc_easy,arc_challenge,mmlu,drop,gsm8k,bbh_fewshot,minerva_math500")
    p.add_argument("--lmeval-T", type=int, default=4)
    p.add_argument("--lmeval-batch-size", type=int, default=32, help="Batched loglikelihood size (length-sorted right-padded)")
    p.add_argument("--lmeval-gen-batch-size", type=int, default=32, help="Batched generate_until size (causal right-padded cursors)")
    p.add_argument("--lmeval-max-gen-toks", type=int, default=512, help="Max generation tokens cap for generate_until tasks")
    p.add_argument("--lmeval-limit", type=int, default=0, help="0 = full benchmark")
    p.add_argument("--adaptive-max-T", type=int, default=8, help="Max loop depth for zero-param adaptive val.bin Pareto sweep")
    p.add_argument("--adaptive-blocks", type=int, default=16, help="Number of non-overlapping val.bin blocks for adaptive sweep")
    p.add_argument("--adaptive-kl-tau", type=float, default=0.0, help="Optional zero-param KL halting threshold for lm_eval (0=fixed T)")
    p.add_argument("--adaptive-ent-t1", type=float, default=0.0, help="Optional Step-1 entropy fast-exit threshold for lm_eval (0=disabled)")
    p.add_argument("--skip-sweeps", action="store_true", help="Skip val.bin depth/length/adaptive sweeps (for fast lm_eval T/adaptive sweeps)")
    p.add_argument("--skip-adaptive", action="store_true")
    p.add_argument("--skip-lmeval", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    tr_args = blob["args"]
    arch = tr_args["arch"]
    scale = tr_args["scale"]
    is_dense = arch == "dense"

    model, preset = _train_mod.build_model(arch, scale, use_flex=(device.type == "cuda"), device=device)
    model.load_state_dict(blob["model"])
    model.eval()
    val_arr = np.memmap(Path(args.data_dir) / "val.bin", dtype=np.uint16, mode="r")

    t_list = (1, 4) if (args.smoke or is_dense) else (1, 2, 4, 8, 16, 32, 64)
    if is_dense:
        t_list = (1,)
    base_len = 128 if args.smoke else preset["seq_len"]
    len_list = (128, 256) if args.smoke else (2048, 4096, 8192)
    n_blk = 2 if args.smoke else 16

    ad_label = "off" if (is_dense or args.skip_adaptive or args.skip_sweeps) else f"1..{min(4, args.adaptive_max_T) if args.smoke else args.adaptive_max_T}"
    print(
        f"[EVAL START] arch={arch} scale={scale} reg={tr_args.get('reg')} "
        f"obs_window={base_len} n_blocks={n_blk} device={device.type} "
        f"lmeval_bs={args.lmeval_batch_size} lmeval_T={args.lmeval_T} adaptive={ad_label}",
        flush=True,
    )

    depth_sweep = None if args.skip_sweeps else {f"T{T}": eval_val_nll(model, is_dense, val_arr, base_len, T, n_blk, device) for T in t_list}
    len_sweep = None if args.skip_sweeps else {
        f"L{L}": eval_val_nll(model, is_dense, val_arr, L, 1 if is_dense else (4 if args.smoke else 16), max(2, n_blk // 4), device)
        for L in len_list
    }
    adaptive_res = None
    if not is_dense and not args.skip_adaptive and not args.skip_sweeps:
        ad_max_t = min(4, args.adaptive_max_T) if args.smoke else args.adaptive_max_T
        ad_blk = 2 if args.smoke else args.adaptive_blocks
        adaptive_res = eval_adaptive_depth(
            model, val_arr, base_len, max_T=ad_max_t, n_blocks=ad_blk, device=device
        )
        ref_t = adaptive_res["protocol"]["ref_T"]
        ref_key = f"T{ref_t}"
        oracle_key = f"nll_oracle_1_to_T{ad_max_t}"
        best_kl = min(adaptive_res["policies"]["kl_exit"], key=lambda r: r["nll"])
        best_ent = min(adaptive_res["policies"]["entropy_t1_then_kl"], key=lambda r: r["nll"])
        print(
            f"[ADAPTIVE] T1={adaptive_res['fixed_depth']['T1']['nll']:.4f} "
            f"{ref_key}={adaptive_res['fixed_depth'][ref_key]['nll']:.4f} "
            f"Oracle={adaptive_res['dmo_oracle'][oracle_key]:.4f} | "
            f"best_kl({best_kl['label']}): nll={best_kl['nll']:.4f} avgT={best_kl['avg_T']} "
            f"vs_rand={best_kl['delta_vs_random_matched']['mean']:+.5f} | "
            f"best_ent({best_ent['label']}): nll={best_ent['nll']:.4f} avgT={best_ent['avg_T']} "
            f"vs_rand={best_ent['delta_vs_random_matched']['mean']:+.5f} (NLL ↓)",
            flush=True,
        )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "arch": arch,
        "scale": scale,
        "reg": tr_args.get("reg"),
        "seen_tokens": blob.get("seen_tokens"),
        "lmeval_T": 1 if is_dense else args.lmeval_T,
        "depth_sweep": depth_sweep,
        "length_sweep": len_sweep,
        "adaptive_depth": adaptive_res,
        "lm_eval": None,
        "lm_eval_adaptive_stats": None,
    }
    if not args.skip_sweeps:
        # Crash-resilient checkpoint: persist sweeps & adaptive depth before starting lm_eval
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not args.skip_lmeval and not args.smoke:
        t_lm0 = time.perf_counter()
        tks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        lmeval_res, lmeval_adapt = eval_lmeval_suite(
            model, is_dense, 1 if is_dense else args.lmeval_T, tks, base_len,
            args.lmeval_limit if args.lmeval_limit > 0 else None, device,
            adaptive_kl_tau=args.adaptive_kl_tau, adaptive_ent_t1=args.adaptive_ent_t1,
            eval_batch_size=args.lmeval_batch_size,
            gen_batch_size=args.lmeval_gen_batch_size,
            max_gen_toks_cap=args.lmeval_max_gen_toks,
        )
        report["lm_eval"] = lmeval_res
        report["lm_eval_adaptive_stats"] = lmeval_adapt
        report["lm_eval_wall_sec"] = round(time.perf_counter() - t_lm0, 2)

    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    gc.collect()
    print(f"[EVAL DONE] arch={arch} scale={scale} wall_lmeval={report.get('lm_eval_wall_sec', 0)}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
