"""Extreme 2^n Stress Benchmark for 125M Looped & Dense Models.

Evaluates ANY 125M checkpoint (`fern`, `dense`, `ouro`, `huginn`) on byte-verified
`val.bin` shards across TWO power-of-two extrapolation axes:
  1) Axis L (2^11 -> 2^15 = 2048 .. 32768, 16x training length):
     Held-out NLL + 95% block-level CI + peak VRAM + exact BF16 KV MB at T=16 (T=1 for Dense).
  2) Axis T (2^0 -> 2^10 = 1 .. 1024, 256x training depth = 6,144 effective layers for FERN/Huginn,
     10,240 effective layers for Ouro):
     Single-pass `forward_multi_depth` held-out NLL + 95% CI + exact BF16 KV MB at L=2048.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _sub in ("scripts", "src"):
    _p = _HERE.parent / _sub
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_spec = importlib.util.spec_from_file_location("train_fern_mod", _HERE / "02_train_fern.py")
assert _spec is not None and _spec.loader is not None
_train_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train_mod)

from fern_v4 import chunked_linear_cross_entropy_v4  # noqa: E402

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 15: 2.131}


def _sha256_head(path: Path, n_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()[:16]


def _ci95(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    mean = float(arr.mean())
    if n <= 1:
        return {"mean": round(mean, 5), "ci95": [round(mean, 5), round(mean, 5)], "worst": round(mean, 5), "n_blocks": n}
    se = float(arr.std(ddof=1) / math.sqrt(n))
    half = _T95.get(n - 1, 1.96) * se
    return {
        "mean": round(mean, 5),
        "ci95": [round(mean - half, 5), round(mean + half, 5)],
        "worst": round(float(arr.max()), 5),
        "n_blocks": n,
    }


def _analytical_kv_mb(model: torch.nn.Module, is_dense: bool, seq_len: int, think_steps: int) -> float:
    if not is_dense and hasattr(model, "analytical_kv_mb"):
        return float(model.analytical_kv_mb(seq_len, think_steps))
    n_layers = len(getattr(model, "layers", ()))
    n_kv = int(getattr(model, "n_kv_heads", getattr(model, "n_heads", 12)))
    d_model = int(getattr(model, "d_model", 768))
    n_heads = int(getattr(model, "n_heads", 12))
    head_dim = d_model // n_heads
    per_tok_layer = 2 * n_kv * head_dim * 2  # BF16
    return round((n_layers * seq_len * per_tok_layer) / (1024.0 * 1024.0), 3)


@torch.no_grad()
def run_length_2n(
    model: torch.nn.Module,
    is_dense: bool,
    val_arr: np.memmap,
    lengths: list[int],
    think_steps: int,
    device: torch.device,
    smoke: bool = False,
) -> dict[str, Any]:
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    out: dict[str, Any] = {}
    t_eff = 1 if is_dense else think_steps
    for L in lengths:
        n_blocks = 2 if smoke else (8 if L <= 8192 else 4)
        span = L + 1
        if len(val_arr) < span:
            out[f"L{L}"] = {"skipped": True, "reason": "val_bin_too_short"}
            continue
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        losses: list[float] = []
        oom = False
        err_msg = None
        try:
            for b in range(n_blocks):
                pos = (b * L) % max(1, len(val_arr) - span)
                chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
                x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
                with amp:
                    h = model(x, return_hidden_only=True) if is_dense else model(x, think_steps=t_eff, return_hidden_only=True)
                    loss = chunked_linear_cross_entropy_v4(h, model.lm_head.weight, y, chunk_size=1024)
                losses.append(float(loss.item()))
                del x, y, h, loss
        except torch.cuda.OutOfMemoryError as exc:
            oom = True
            err_msg = str(exc)[:200]
            if device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        kv_mb = _analytical_kv_mb(model, is_dense, L, t_eff)
        if oom or not losses:
            out[f"L{L}"] = {"oom": True, "err": err_msg, "think_steps": t_eff, "analytical_kv_mb": kv_mb}
            print(f"  [LEN] L={L} T={t_eff} -> OOM (kv={kv_mb} MB)", flush=True)
            break
        stats = _ci95(losses)
        vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
        out[f"L{L}"] = {
            "seq_len": L,
            "think_steps": t_eff,
            "nll": stats["mean"],
            "ci95": stats["ci95"],
            "worst_block_nll": stats["worst"],
            "ppl": round(math.exp(min(20.0, stats["mean"])), 2),
            "n_blocks": stats["n_blocks"],
            "n_tokens": L * stats["n_blocks"],
            "peak_vram_gb": vram_gb,
            "analytical_kv_mb": kv_mb,
            "wall_sec": round(dt, 2),
        }
        print(
            f"  [LEN] L={L:5d} (2^{int(round(math.log2(L)))}) T={t_eff:2d} | nll={stats['mean']:.4f} "
            f"CI={stats['ci95']} | vram={vram_gb:.2f}GB | kv={kv_mb:.1f}MB | {dt:.1f}s",
            flush=True,
        )
    return out


@torch.no_grad()
def run_depth_2n(
    model: torch.nn.Module,
    is_dense: bool,
    val_arr: np.memmap,
    depths: list[int],
    seq_len: int,
    n_blocks: int,
    device: torch.device,
) -> dict[str, Any]:
    if is_dense:
        return {}
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    span = seq_len + 1
    max_t = max(depths)
    depth_tuple = tuple(depths)
    per_depth: dict[int, list[float]] = {t: [] for t in depths}
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for b in range(n_blocks):
        pos = (b * seq_len) % max(1, len(val_arr) - span)
        chunk = np.asarray(val_arr[pos : pos + span], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        y = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        with amp:
            h_dict = model.forward_multi_depth(x, depths=depth_tuple, compute_aux=False, return_core_states=False)
            for t in depths:
                loss = chunked_linear_cross_entropy_v4(h_dict[t], model.lm_head.weight, y, chunk_size=1024)
                val = float(loss.item())
                per_depth[t].append(val)
        del x, y, h_dict
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    out: dict[str, Any] = {"seq_len": seq_len, "n_blocks": n_blocks, "n_tokens": seq_len * n_blocks, "wall_sec": round(dt, 2), "peak_vram_gb": vram_gb, "by_depth": {}}
    for t in depths:
        vals = per_depth[t]
        finite_vals = [v for v in vals if math.isfinite(v)]
        kv_mb = _analytical_kv_mb(model, False, seq_len, t)
        if not finite_vals:
            out["by_depth"][f"T{t}"] = {"depth": t, "nll": float("nan"), "non_finite": True, "analytical_kv_mb": kv_mb}
            print(f"  [DEP] T={t:4d} (2^{int(round(math.log2(t))):2d}) | nll=NaN/Inf | kv={kv_mb:.1f}MB", flush=True)
        else:
            st = _ci95(finite_vals)
            out["by_depth"][f"T{t}"] = {
                "depth": t,
                "nll": st["mean"],
                "ci95": st["ci95"],
                "worst_block_nll": st["worst"],
                "ppl": round(math.exp(min(20.0, st["mean"])), 2),
                "analytical_kv_mb": kv_mb,
            }
            print(
                f"  [DEP] T={t:4d} (2^{int(round(math.log2(t))):2d}) | nll={st['mean']:.4f} "
                f"CI={st['ci95']} | kv={kv_mb:.1f}MB",
                flush=True,
            )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Extreme 2^n length & depth stress benchmark")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--lengths", type=str, default="2048,4096,8192,16384,32768")
    p.add_argument("--len-T", type=int, default=16)
    p.add_argument("--depths", type=str, default="1,2,4,8,16,32,64,128,256,512,1024")
    p.add_argument("--depth-seq-len", type=int, default=2048)
    p.add_argument("--depth-blocks", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    val_path = Path(args.val_bin)
    val_arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    val_sha = _sha256_head(val_path)

    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    tr_args = blob.get("args", {})
    arch = str(tr_args.get("arch", blob.get("arch", "fern")))
    scale = str(tr_args.get("scale", blob.get("scale", "125M")))
    reg = str(tr_args.get("reg", blob.get("reg", "none")))
    is_dense = arch == "dense"
    model, _ = _train_mod.build_model(arch, scale, use_flex=(device.type == "cuda"), device=device)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()

    lengths = [128, 256] if args.smoke else [int(x) for x in args.lengths.split(",") if x.strip()]
    depths = [1, 2, 4, 8] if args.smoke else [int(x) for x in args.depths.split(",") if x.strip()]
    d_seq = 128 if args.smoke else args.depth_seq_len
    d_blk = 2 if args.smoke else args.depth_blocks

    print(
        f"[2^n STRESS] arch={arch} scale={scale} val_sha1mb={val_sha} len(val)={len(val_arr)} "
        f"device={device} lengths={lengths} len_T={args.len_T} depths={depths}",
        flush=True,
    )
    t_all = time.perf_counter()
    res_len = run_length_2n(model, is_dense, val_arr, lengths, args.len_T, device, smoke=args.smoke)
    res_dep = run_depth_2n(model, is_dense, val_arr, depths, d_seq, d_blk, device)

    payload = {
        "ckpt": str(args.ckpt),
        "arch": arch,
        "scale": scale,
        "reg": reg,
        "seen_tokens": int(blob.get("seen_tokens", 0)),
        "val_bin": str(val_path),
        "val_sha256_1mb": val_sha,
        "length_2n_T": args.len_T if not is_dense else 1,
        "length_2n": res_len,
        "depth_2n": res_dep,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[2^n STRESS DONE] {out_path} ({payload['total_wall_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
