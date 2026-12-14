"""50M From-Scratch Main-Story Head-to-Head Arena: FERN-v5 Dual-Bank O(L) vs Dense / Frozen-KV / Full-KV LoopLM.

Strict parameter-matched (~50.4M total / ~24.6M non-emb, d=512, H=8, KV=4, V=50304, <0.5% diff) from-scratch
comparison under ONE unified FineWeb-Edu + FineMath-4plus + Controlled-Depth Reasoning stream (ZERO pretrained
weights, ZERO intermediate loop labels, ZERO step clocks, ZERO external halting gates):

  1) `dense_alibi_6l`     : 6L Dense Transformer with middle-2 `hybrid_damped_rope` ALiBi (fixed-depth wall).
  2) `fern_v42_frozen_kv` : 2P+2C+2D FERN-v4.2 pure `1.00x O(L)` Frozen-KV (isolates Bank 2 Live Draft).
  3) `looplm_full_kv`     : 2P+2C+2D Standard `O(T*L)` Full-KV LoopLM (Closing the Loop / Ouro rival; 6x–22x KV).
  4) `fern_v5_dualbank`   : [OURS — Track 3] 2P+2C+2D Dual-Bank `O(L)` Sliding Live Draft (`w_draft=256`,
                            0-homogeneous `x0` anchor + damped fixed-point contraction -> `1.04x O(L)` KV at L=2048
                            CONSTANT for all T=2..64!).

Full 50M Evaluation Suite (all reporting n, 95% CI, T=1..64 stability, exact KV MB, C0.1 causal swap):
  - FineWeb-Edu Val L512..L4096 (NLL ↓) & T=1,2,4,8,16,64 stability drift
  - Public Zero-Shot NLP (LAMBADA PPL, HellaSwag, PIQA, ARC-Easy, ARC-Challenge; n=200)
  - StateBench 4-Tier (ID L8 -> OOD L12*, L16* across T=1,4,8,16,32; n=128)
  - S_4 Group Prefix Frontier Speed m(T) (OOD L16* across T=1,4,8,16,32; n=128)
  - GSM-Infinite Symbolic Math (ID ops=4 -> OOD ops=6*, 8* across T=1,4,8,16; n=128)
  - C0.1 Causal Recurrence Swap on OOD StateBench D_4 L12*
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
_CAND_ROOTS = [_HERE.parent, _HERE / "experiments" / "20261204_s4_recurrent_lm_17m", _HERE.parent / "experiments" / "20261204_s4_recurrent_lm_17m"]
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
from data_pipeline import MemmapBlockSampler, TokenizerAdapter, prepare_fineweb_shards  # noqa: E402
from eval_frontier import (  # noqa: E402
    eval_fineweb_len_extrap,
    eval_fineweb_nll,
    eval_public_zero_shot,
    wilson_ci95,
)
from fern_v4 import chunked_linear_cross_entropy_v4, make_head_normalized_alibi_slopes  # noqa: E402
from fern_v5_dualbank import FERNv5DualBankLM  # noqa: E402
from optim_v4 import SemanticMuonV4  # noqa: E402
from s4_model import _join_heads, _split_heads  # noqa: E402


def _patch_dense_middle_alibi_v4(model: DenseMatchedLM, start_idx: int, count: int) -> None:
    for idx in range(start_idx, start_idx + count):
        lyr = model.layers[idx]
        alphas = make_head_normalized_alibi_slopes(int(lyr.n_heads)).to(lyr.wo.weight.device)
        lyr.register_buffer("_const_damp_alphas", alphas, persistent=True)

        def _damped_fwd(x: torch.Tensor, kv_cache=None, pos_offset=None, _lyr=lyr):
            d = x.size(-1)
            q_raw, k_raw, v_raw = _lyr.qkv(_lyr.norm_attn(x)).split((d, _lyr.kv_dim, _lyr.kv_dim), dim=-1)
            q = _split_heads(q_raw, _lyr.n_heads)
            k = _split_heads(k_raw, _lyr.n_kv_heads)
            v = _split_heads(v_raw, _lyr.n_kv_heads)
            offset = (0 if kv_cache is None else kv_cache[0].size(-2)) if pos_offset is None else pos_offset
            q = _lyr._rope(_lyr.q_norm(q), offset)
            k = _lyr._rope(_lyr.k_norm(k), offset)
            if kv_cache is not None:
                k = torch.cat((kv_cache[0], k), dim=-2)
                v = torch.cat((kv_cache[1], v), dim=-2)
            lq, lk = q.size(-2), k.size(-2)
            q_pos = torch.arange(lk - lq, lk, device=q.device)
            k_pos = torch.arange(lk, device=q.device)
            dist = (q_pos[:, None] - k_pos[None, :]).to(torch.float32)
            bias = -_lyr._const_damp_alphas[:, None, None] * dist[None, :, :]
            if lq > 1:
                bias = bias.masked_fill(k_pos[None, :] > q_pos[:, None], float("-inf"))
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0).to(q.dtype), enable_gqa=_lyr.enable_gqa)
            x = x + _lyr.wo(_join_heads(out))
            return x + _lyr.mlp(_lyr.norm_ff(x)), (k, v)

        lyr.forward = _damped_fwd  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Modular Controlled-Depth GSM-Infinite Symbolic Math (1-Token Exact Answers, Zero PAD!)
# ---------------------------------------------------------------------------
def build_gsm_mod_vocab(tok: TokenizerAdapter) -> dict[str, Any]:
    """Build exact 1-token GPT-2 vocabulary for modular multi-op arithmetic (mod 31, zero shortcuts, 3.2% chance)."""
    nums = [tok.encode(f" {i}") for i in range(31)]
    assert all(len(ids) == 1 for ids in nums), "Numbers 0..30 must be 1 token"
    vars_l = [tok.encode(f" {ch}") for ch in "abcdefghijkl"]
    assert all(len(ids) == 1 for ids in vars_l)

    def _one(s: str) -> int:
        ids = tok.encode(s)
        assert len(ids) == 1, f"{s!r} -> {ids}"
        return ids[0]

    return {
        "nums": np.array([ids[0] for ids in nums], dtype=np.int64),
        "vars": np.array([ids[0] for ids in vars_l], dtype=np.int64),
        "hdr": _one("Math"),
        "eq": _one(" ="),
        "plus": _one(" +"),
        "minus": _one(" -"),
        "semi": _one(";"),
        "q": _one(" ?"),
    }


def sample_gsm_mod_batch(
    mv: dict[str, Any],
    batch_size: int,
    n_ops: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-length zero-PAD multi-op modular arithmetic DAG (mod 31, uniform 3.2% chance, zero shortcuts!).

    Format: `Math v0 = c0 ; v1 = v0 +/- c1 ; ... ; vk = v_{k-1} +/- v_r ; ? vk =` -> target `val(vk) mod 31` (1 tok).
    Every sequence of depth `n_ops` has exact length `1 + 4 + 6*n_ops + 3 = 8 + 6*n_ops` (ZERO padding!).
    """
    M = 31
    seq_len = 8 + 6 * n_ops
    x = np.empty((batch_size, seq_len), dtype=np.int64)
    y = np.empty((batch_size, 1), dtype=np.int64)
    x[:, 0] = mv["hdr"]

    n_vars = len(mv["vars"])
    for b in range(batch_size):
        perm = rng.permutation(n_vars)
        vals = {}
        v0 = int(perm[0])
        c0 = int(rng.integers(0, M))
        vals[v0] = c0
        pos = 1
        x[b, pos : pos + 4] = [mv["vars"][v0], mv["eq"], mv["nums"][c0], mv["semi"]]
        pos += 4
        prev_v = v0
        used = [v0]
        for s in range(1, n_ops + 1):
            cur_v = int(perm[s % n_vars])
            is_add = bool(rng.integers(0, 2) == 0)
            op_tok = mv["plus"] if is_add else mv["minus"]
            # Mix constant ops and variable-variable DAG dependency ops (strictly other_v != prev_v to forbid x-x=0!)
            other_cands = [u for u in used if u != prev_v]
            if s >= 2 and other_cands and rng.random() < 0.5:
                other_v = other_cands[int(rng.integers(0, len(other_cands)))]
                rhs_tok = mv["vars"][other_v]
                rhs_val = vals[other_v]
            else:
                c_val = int(rng.integers(1, M))
                rhs_tok = mv["nums"][c_val]
                rhs_val = c_val
            vals[cur_v] = (vals[prev_v] + rhs_val) % M if is_add else (vals[prev_v] - rhs_val) % M
            x[b, pos : pos + 6] = [mv["vars"][cur_v], mv["eq"], mv["vars"][prev_v], op_tok, rhs_tok, mv["semi"]]
            pos += 6
            prev_v = cur_v
            if cur_v not in used:
                used.append(cur_v)
        x[b, pos : pos + 3] = [mv["q"], mv["vars"][prev_v], mv["eq"]]
        y[b, 0] = mv["nums"][vals[prev_v]]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def prepare_fineweb_plus_finemath_shards(
    data_dir: Path,
    tok: TokenizerAdapter,
    train_tokens: int,
    val_tokens: int,
    smoke: bool,
) -> tuple[Path, Path]:
    """Build leak-free 70% FineWeb-Edu + 30% FineMath-4plus training shard & pure FineWeb-Edu held-out val shard."""
    if smoke:
        return prepare_fineweb_shards(data_dir, tok, train_tokens=8192, val_tokens=4096, smoke=True)

    data_dir.mkdir(parents=True, exist_ok=True)
    tr_p = data_dir / f"fw70_fm30_train_gpt2_{train_tokens // 1_000_000}m.npy"
    va_p = data_dir / f"fineweb_val_gpt2_{val_tokens // 1_000_000}m.npy"
    if tr_p.exists() and va_p.exists():
        return tr_p, va_p

    # 1) Pure FineWeb-Edu val + 70% FineWeb-Edu train via proven leak-free helper
    fw_toks = int(0.70 * train_tokens)
    fm_toks = train_tokens - fw_toks
    fw_tr, fw_va = prepare_fineweb_shards(data_dir, tok, train_tokens=fw_toks, val_tokens=val_tokens, smoke=False)
    fw_arr = np.load(fw_tr, mmap_mode="r")

    # 2) 30% FineMath-4plus streaming
    from datasets import load_dataset

    print(f"[data] Streaming HuggingFaceTB/finemath (finemath-4plus) -> {fm_toks:,} tok...", flush=True)
    fm_arr = np.empty(fm_toks, dtype=np.uint16)
    pos = 0
    eos = tok.eos_id
    try:
        ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
        for ex in ds:
            ids = tok.encode(ex["text"])
            if not ids:
                continue
            ids.append(eos)
            take = min(len(ids), fm_toks - pos)
            fm_arr[pos : pos + take] = ids[:take]
            pos += take
            if pos >= fm_toks:
                break
    except Exception as exc:
        print(f"[data] FineMath stream fallback ({exc}) at {pos:,}/{fm_toks:,}", flush=True)
    if pos < fm_toks:
        rem = fm_toks - pos
        fm_arr[pos:] = fw_arr[:rem]

    # Interleave 512-token chunks cleanly so every memmap draw sees 70/30 FineWeb+FineMath balance
    blk = 512
    n_fw = (len(fw_arr) // blk)
    n_fm = (len(fm_arr) // blk)
    fw_b = np.array(fw_arr[: n_fw * blk], dtype=np.uint16).reshape(n_fw, blk)
    fm_b = np.array(fm_arr[: n_fm * blk], dtype=np.uint16).reshape(n_fm, blk)
    merged = np.concatenate((fw_b, fm_b), axis=0)
    rng = np.random.default_rng(2027)
    rng.shuffle(merged, axis=0)
    np.save(tr_p, merged.reshape(-1))
    print(f"[data] Saved 70/30 FineWeb+FineMath shard: {tr_p.name} ({merged.size:,} tok)", flush=True)
    return tr_p, fw_va


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_gsm_mod(
    model: nn.Module,
    is_dense: bool,
    mv: dict[str, Any],
    depths: tuple[int, ...],
    t_list: tuple[int, ...],
    device: torch.device,
    n_eval: int = 128,
) -> dict[str, Any]:
    model.eval()
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    out: dict[str, Any] = {}
    eff_ts = (1,) if is_dense else t_list
    for d in depths:
        rng = np.random.default_rng(93000 + d)
        batches = [sample_gsm_mod_batch(mv, min(64, n_eval), d, rng, device) for _ in range(max(1, n_eval // 64))]
        d_res: dict[str, Any] = {}
        for T in eff_ts:
            c = tot = 0
            for x, y in batches:
                with amp:
                    lg = model(x)[:, -1] if is_dense else model.forward_reasoning_tail(x, tail_k=1, think_steps=T, prompt_think_steps=1)[:, -1]
                c += int((lg.argmax(-1) == y[:, 0]).sum().item())
                tot += int(y.size(0))
            lo, hi = wilson_ci95(c, tot)
            d_res[f"T{T}"] = {"acc": round(c / tot, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": tot}
        out[f"ops{d}"] = d_res
    return out


@torch.no_grad()
def eval_c01_d4_l12(model: FERNv5DualBankLM, av: dict[str, Any], think_steps: int, device: torch.device, n_eval: int = 128) -> dict[str, Any]:
    orig_dtype = next(model.parameters()).dtype
    model.float().eval()
    rng = np.random.default_rng(85012)
    x, y = sample_statebench_batch(av, "solvable", n_eval, 12, rng, device)
    L = x.size(1)
    tail_pos = torch.full((n_eval, 1), L - 1, device=device, dtype=torch.long)
    x0, _, _, _ = model.encode_prelude(x)
    scales = [l.precompute_scales(torch.float32) for l in model.rec_layers]
    h1, kvs = model._first_pass_and_build_kvs(x0, None, scales)

    def _run(do_swap: bool) -> torch.Tensor:
        mid = max(1, (think_steps - 1) // 2)
        if model.kv_mode == "frozen_kv":
            cur = h1[:, -1:]
            x0_l = x0[:, -1:]
            for s in range(think_steps - 1):
                if do_swap and s == mid:
                    cur = torch.roll(cur, shifts=1, dims=0)
                cur = model._step_rec(cur, x0_l, kvs, scales, orig_pos=tail_pos)
            lg, _ = model._run_coda(torch.cat((h1[:, :-1], cur), dim=1))
            return lg[:, -1].argmax(-1) == y[:, 0]
        cur = h1
        for s in range(think_steps - 1):
            if do_swap and s == mid:
                cur = torch.roll(cur, shifts=1, dims=0)
            cur = model._step_rec(cur, x0, kvs, scales, orig_pos=None)
        lg, _ = model._run_coda(cur)
        return lg[:, -1].argmax(-1) == y[:, 0]

    lg1, _ = model._run_coda(h1)
    ok_t1 = lg1[:, -1].argmax(-1) == y[:, 0]
    ok_cl = _run(False)
    ok_sw = _run(True)
    gains = (~ok_t1) & ok_cl
    ng = int(gains.sum().item())
    if orig_dtype != torch.float32:
        model.to(dtype=orig_dtype)
    return {
        "n": n_eval,
        "T1_acc": round(float(ok_t1.float().mean().item()), 4),
        "clean_acc": round(float(ok_cl.float().mean().item()), 4),
        "swap_acc": round(float(ok_sw.float().mean().item()), 4),
        "swap_broke": f"{int((gains & (~ok_sw)).sum().item())}/{ng}",
    }


def build_50m_arm(arm: str, vocab_size: int, lr: float, device: torch.device, smoke: bool):
    d = 128 if smoke else 512
    h = 4 if smoke else 8
    kv_h = 2 if smoke else 4
    dff_dense = 256 if smoke else 2176
    dff_ext = 320 if smoke else 2560
    dff_core = 64 if smoke else 1280
    n_p = 1 if smoke else 2
    n_c = 2
    n_d = 1 if smoke else 2
    n_dense = 4 if smoke else 6

    if arm in ("dense_alibi_6l", "dense_alibi_4l"):
        m: nn.Module = DenseMatchedLM(
            vocab_size=vocab_size, d_model=d, n_heads=h, d_ff=dff_dense, conv_k=4, n_layers=n_dense, n_kv_heads=kv_h,
        ).to(device)
        _patch_dense_middle_alibi_v4(m, start_idx=n_p, count=n_c)
        opt = SemanticMuonV4(m, lr=lr, muon_lr_mult=2.0, weight_decay=0.05, wh_in_muon=False)
        return m, opt, True

    common = dict(
        vocab_size=vocab_size, d_model=d, n_heads=h, d_ff=dff_ext, core_d_ff=dff_core, conv_k=4,
        n_prelude=n_p, n_core_layers=n_c, n_coda=n_d, n_kv_heads=kv_h,
        core_pos_enc="hybrid_damped_rope", router_mode="dense_all",
        tbptt_steps=0, aux_obj="none",
    )
    if arm == "fern_v42_frozen_kv":
        m = FERNv5DualBankLM(kv_mode="frozen_kv", core_init_scale=3.0, init_wh_scale=0.25, **common).to(device)
    elif arm == "looplm_full_kv":
        m = FERNv5DualBankLM(kv_mode="full_kv_loop", core_init_scale=1.5, init_wh_scale=0.35, **common).to(device)
    elif arm == "fern_v5_dualbank":
        m = FERNv5DualBankLM(kv_mode="dual_bank_live", w_draft=256, core_init_scale=1.5, init_wh_scale=0.35, **common).to(device)
    elif arm == "v5_2p2c2d_ln2":
        m = FERNv5DualBankLM(kv_mode="dual_bank_live", w_draft=256, measure_norm=True, core_init_scale=1.5, init_wh_scale=0.35, **common).to(device)
    elif arm in ("v5_1p4c1d_ln2", "fullkv_1p4c1d"):
        # Balanced 1P + 4C + 1D (66% of non-emb params inside loop vs 22% in 2P+2C+2D; strictly <= Dense 24.78M!)
        common_4c = dict(
            vocab_size=vocab_size, d_model=d, n_heads=h, d_ff=dff_dense, core_d_ff=dff_dense if smoke else 2112, conv_k=4,
            n_prelude=1, n_core_layers=2 if smoke else 4, n_coda=1, n_kv_heads=kv_h,
            core_pos_enc="hybrid_damped_rope", router_mode="dense_all",
            tbptt_steps=0, aux_obj="none",
        )
        kv_m = "dual_bank_live" if arm == "v5_1p4c1d_ln2" else "full_kv_loop"
        m = FERNv5DualBankLM(
            kv_mode=kv_m, w_draft=256, measure_norm=(kv_m == "dual_bank_live"),
            core_init_scale=1.5, init_wh_scale=0.25, **common_4c,
        ).to(device)
    else:
        raise ValueError(f"Unknown arm={arm!r}")

    opt = SemanticMuonV4(m, lr=lr, muon_lr_mult=2.0, weight_decay=0.05, wh_in_muon=False)
    if m.core_wh is not None:
        wh_p = m.core_wh.weight
        for pg in opt.param_groups:
            pg["params"] = [p for p in pg["params"] if p is not wh_p]
        opt.add_param_group({
            "params": [wh_p], "lr": lr, "lr_mult": 1.0, "weight_decay": 0.003,
            "use_muon": False, "betas": (0.9, 0.95), "eps": 1e-8, "group_name": "adam_wh_mild",
        })
    return m, opt, False


def run_arm(
    arm: str,
    tr_p: Path,
    val_sampler: MemmapBlockSampler,
    seq_len: int,
    av: dict[str, Any],
    mv: dict[str, Any],
    tok: TokenizerAdapter,
    steps: int,
    lm_batch: int,
    reason_batch: int,
    lr: float,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    torch.manual_seed(42)
    random.seed(42)
    rng_py = random.Random(5042)
    rng_np = np.random.default_rng(5042)
    train_sampler = MemmapBlockSampler(tr_p, seq_len=seq_len, seed=42)

    model, opt, is_dense = build_50m_arm(arm, tok.vocab_size, lr, device, args.smoke)
    n_tot = sum(p.numel() for p in model.parameters())
    n_ne = n_tot - model.tok_emb.weight.numel()
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    warmup = max(2, min(200, steps // 10))
    log_every = steps if args.smoke else max(1, steps // 5)
    tiers = ("r_trivial", "aperiodic", "solvable", "nc1_a5")
    t0 = time.perf_counter()
    trace = []
    lm_toks = 0

    for step in range(1, steps + 1):
        if step <= warmup:
            sc = step / float(warmup)
        elif step <= int(0.75 * steps):
            sc = 1.0
        else:
            prog = (step - int(0.75 * steps)) / float(max(1, steps - int(0.75 * steps)))
            sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"] * sc

        model.train()
        opt.zero_grad(set_to_none=True)

        # 1) FineWeb-Edu (70%) + FineMath-4plus (30%) LM stream (multi-depth consistency for recurrent arms!)
        x_lm, y_lm = train_sampler.sample_batch(lm_batch, device)
        lm_toks += int(y_lm.numel())
        with amp:
            if is_dense:
                h_lm = model(x_lm, return_hidden_only=True)
                loss_lm = chunked_linear_cross_entropy_v4(h_lm, model.lm_head.weight, y_lm, chunk_size=1024)
            else:
                T_hi = int(rng_py.choice((2, 3, 4, 4)))
                hm = model.forward_multi_depth(x_lm, depths=(1, T_hi))
                l1 = chunked_linear_cross_entropy_v4(hm[1], model.lm_head.weight, y_lm, chunk_size=1024)
                lhi = chunked_linear_cross_entropy_v4(hm[T_hi], model.lm_head.weight, y_lm, chunk_size=1024)
                loss_lm = 0.75 * lhi + 0.25 * l1 + 0.05 * F.relu(lhi - l1.detach())
        loss_lm.backward()

        # 2) StateBench 4-Tier (train L in {2..8}, ZERO intermediate labels!)
        tier = tiers[(step - 1) % 4]
        L_sb = int(rng_np.choice((2, 3, 4, 5, 6, 8)))
        T_sb = math.ceil(L_sb / 2) + int(rng_py.randint(0, 2))
        x_sb, y_sb = sample_statebench_batch(av, tier, reason_batch, L_sb, rng_np, device)
        with amp:
            lg_sb = model(x_sb)[:, -1] if is_dense else model.forward_reasoning_tail(x_sb, tail_k=1, think_steps=T_sb, prompt_think_steps=1)[:, -1]
            loss_sb = F.cross_entropy(lg_sb.float(), y_sb[:, 0])
        (0.5 * loss_sb).backward()

        # 3) S_4 Group Prefix Products (train L=8, all positions supervised)
        T_gp = int(rng_py.choice((1, 2, 4, 6)))
        x_gp, y_gp = sample_group_prefix_batch(av, "S4", reason_batch, 8, rng_np, device)
        with amp:
            h_gp = model(x_gp, return_hidden_only=True) if is_dense else model(x_gp, think_steps=T_gp, return_hidden_only=True)
            loss_gp = chunked_linear_cross_entropy_v4(h_gp, model.lm_head.weight, y_gp, chunk_size=1024)
        (0.5 * loss_gp).backward()

        # 4) GSM-Infinite Modular Multi-Op Symbolic Math (train ops in {1..4}, ZERO intermediate steps!)
        op_d = int(rng_np.choice((1, 2, 3, 4)))
        T_gi = op_d + int(rng_py.randint(0, 2))
        x_gi, y_gi = sample_gsm_mod_batch(mv, max(8, reason_batch // 2), op_d, rng_np, device)
        with amp:
            lg_gi = model(x_gi)[:, -1] if is_dense else model.forward_reasoning_tail(x_gi, tail_k=1, think_steps=T_gi, prompt_think_steps=1)[:, -1]
            loss_gi = F.cross_entropy(lg_gi.float(), y_gi[:, 0])
        (0.5 * loss_gi).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % log_every == 0 or step == steps:
            n_m = 16 if args.smoke else 64
            fw4 = eval_fineweb_nll(model, val_sampler, think_steps=4, n_blocks=2 if args.smoke else 16, batch_size=2 if args.smoke else 8, device=device)
            sb_m = eval_statebench_4tier(model, is_dense, av, lengths=(8, 12), t_list=(1, 8), device=device, n_eval=n_m)
            gi_m = eval_gsm_mod(model, is_dense, mv, depths=(4, 8), t_list=(1, 8), device=device, n_eval=n_m)
            tk = "T1" if is_dense else "T8"
            row = {
                "step": step,
                "fw_T4": round(fw4["nll"], 4),
                "d4_L12": sb_m["solvable"]["L12"][tk]["acc"],
                "a5_L8": sb_m["nc1_a5"]["L8"][tk]["acc"],
                "gi_ops4": gi_m["ops4"][tk]["acc"],
                "gi_ops8": gi_m["ops8"][tk]["acc"],
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            trace.append(row)
            print(
                f"  [{arm:19s}] step {step:4d}/{steps} FW={row['fw_T4']:.4f} | "
                f"D4_L12*={100*row['d4_L12']:5.1f}% A5_L8={100*row['a5_L8']:5.1f}% | "
                f"GSMMod ops4={100*row['gi_ops4']:5.1f}% ops8*={100*row['gi_ops8']:5.1f}% wall={row['wall_s']:.1f}s",
                flush=True,
            )

    wall = round(time.perf_counter() - t0, 1)
    n_ev = 16 if args.smoke else 128
    fw_ts = (1, 4) if args.smoke else ((1,) if is_dense else (1, 2, 4, 8, 16, 64))
    fw_sweep = {
        f"T{T}": round(eval_fineweb_nll(model, val_sampler, think_steps=T, n_blocks=2 if args.smoke else 24, batch_size=2 if args.smoke else 8, device=device)["nll"], 4)
        for T in fw_ts
    }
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
        model, is_dense, av, "S4",
        seq_len=12 if args.smoke else 16,
        t_list=(1, 4) if args.smoke else (1, 4, 8, 16, 32),
        device=device, n_eval=n_ev,
    )
    gi_fin = eval_gsm_mod(
        model, is_dense, mv,
        depths=(4, 6) if args.smoke else (4, 6, 8),
        t_list=(1, 4) if args.smoke else (1, 4, 8, 16),
        device=device, n_eval=n_ev,
    )
    c01_d4 = None if is_dense else eval_c01_d4_l12(model, av, think_steps=4 if args.smoke else 8, device=device, n_eval=n_ev)

    zs_res = None
    if not args.smoke and not args.skip_public_zs:
        try:
            zs_res = eval_public_zero_shot(model, tok, think_steps=1 if is_dense else 4, max_examples=args.zs_max, device=device)
        except Exception as exc:
            zs_res = {"error": str(exc)}

    kv_info = {"L2048_T16_MB": None, "L2048_T64_MB": None}
    if not is_dense:
        kv_info = {
            "L2048_T16_MB": model.analytical_kv_mb(2048, 16),
            "L2048_T64_MB": model.analytical_kv_mb(2048, 64),
        }
    else:
        # Dense 4L BF16 KV at L=2048: 4 * 2048 * 2 * kv_h * head_dim * 2 bytes
        hd = model.d_model // model.n_heads
        kvh = model.n_kv_heads
        mb = round(len(model.layers) * 2048 * 2 * kvh * hd * 2 / (1024.0 * 1024.0), 3)
        kv_info = {"L2048_T16_MB": mb, "L2048_T64_MB": mb}

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm,
        "params_total": n_tot,
        "params_non_emb": n_ne,
        "lm_train_tokens": lm_toks,
        "wall_sec": wall,
        "kv_L2048": kv_info,
        "trace": trace,
        "fineweb_T_sweep": fw_sweep,
        "fineweb_len_extrap": fw_len,
        "public_zero_shot": zs_res,
        "statebench_4tier": sb_fin,
        "s4_prefix_frontier": gp_fin,
        "gsm_mod_extrap": gi_fin,
        "c01_d4_L12": c01_d4,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arms", type=str, default="dense_alibi_6l,fern_v5_dualbank")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lm-batch", type=int, default=16)
    p.add_argument("--reason-batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--zs-max", type=int, default=200)
    p.add_argument("--skip-public-zs", action="store_true")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--data-dir", type=str, default="/content/data_cache")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    tok = TokenizerAdapter("gpt2")
    av = build_acl_vocab(tok)
    mv = build_gsm_mod_vocab(tok)

    seq_len = 128 if args.smoke else 512
    steps = 4 if args.smoke else args.steps
    lm_b = 2 if args.smoke else args.lm_batch
    r_b = 8 if args.smoke else args.reason_batch

    tr_p, va_p = prepare_fineweb_plus_finemath_shards(
        out_dir / "_smoke_data" if args.smoke else Path(args.data_dir),
        tok, train_tokens=45_000_000, val_tokens=1_000_000, smoke=args.smoke,
    )
    val_sampler = MemmapBlockSampler(va_p, seq_len=seq_len, seed=99)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = out_dir / "fern_v5_50m_results.json"

    print(
        f"[50M-DualBank] device={device} arms={arms} steps={steps} L={seq_len} lm_b={lm_b} "
        f"(~{steps*lm_b*seq_len/1e6:.1f}M FW+FineMath tok)",
        flush=True,
    )
    results = []
    for a in arms:
        r = run_arm(a, tr_p, val_sampler, seq_len, av, mv, tok, steps, lm_b, r_b, args.lr, device, args)
        results.append(r)
        if not args.smoke:
            out_path.write_text(json.dumps({"config": vars(args), "results": results}, indent=2), encoding="utf-8")
            print(f"  [checkpoint saved] {out_path} ({len(results)}/{len(arms)} arms)", flush=True)

    print("\n=== 50M From-Scratch FERN-v5 Dual-Bank Summary ===", flush=True)
    for r in results:
        a = r["arm"]
        ft = r["fineweb_T_sweep"]
        fl = r["fineweb_len_extrap"]
        t4 = ft.get("T4", ft["T1"])
        t64 = ft.get("T64", t4)
        l4k = fl.get("L4096", fl.get("L256", {}))
        l4k_v = l4k.get("T4", l4k.get("T1", 0.0))
        tk = "T1" if a.startswith("dense_alibi") else ("T4" if args.smoke else "T8")
        d4_12 = 100.0 * r["statebench_4tier"]["solvable"]["L12"][tk]["acc"]
        s4_m95 = r["s4_prefix_frontier"][tk]["frontier_m95"]
        s4_mn = 100.0 * r["s4_prefix_frontier"][tk]["mean_pos_acc"]
        gi_k = "ops6" if args.smoke else "ops8"
        gi_8 = 100.0 * r["gsm_mod_extrap"][gi_k][tk]["acc"]
        sw = r["c01_d4_L12"]["swap_broke"] if r["c01_d4_L12"] else "dense"
        print(
            f"{a:19s} ({r['params_total']/1e6:4.1f}M/{r['params_non_emb']/1e6:4.1f}M) | "
            f"FW T4={t4:.3f} d64={t64-t4:+.3f} L4096={l4k_v:.3f} | "
            f"D4_L12*={d4_12:5.1f}% S4_m95={s4_m95:2d}({s4_mn:4.1f}%) GSMMod8*={gi_8:5.1f}% | "
            f"KV64={r['kv_L2048']['L2048_T64_MB']}MB sw={sw}",
            flush=True,
        )


if __name__ == "__main__":
    main()
