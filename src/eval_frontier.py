"""Frontier Evaluation Suite for S4-v5 Scaling (Zero-Shot Public Benchmarks + Zero-PAD Reasoning + Causal B->D + Efficiency).

Evaluates:
  1) Held-out FineWeb-Edu validation NLL & PPL across `think_steps` (including T=1..64 overthinking drift).
  2) Zero-Shot Public Frontier Benchmarks (LAMBADA, HellaSwag, PIQA, ARC-Easy, ARC-Challenge)
     with standard length-normalized log-likelihood scoring & 95% Wilson CIs.
  3) Zero-PAD exact length-grouped Zero-CoT Reasoning:
       - Python 2-line execution
       - Multi-op Arithmetic (2-op, 4-op)
       - Real-English Multi-Hop Depth Extrapolation (d=1, 2, 3, 4, 6, 8)
  4) Astra-Audit-Verified Independent-Permutation `B -> D` Latent Causal Intervention (S4 only).
  5) Exact Hardware Efficiency (KV-cache MB at L=2048 T=16/64, decode ms/tok, peak VRAM).
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .baselines import kv_cache_bytes_per_seq
    from .data_pipeline import (
        MemmapBlockSampler,
        TEST_ENTITIES,
        TokenizerAdapter,
        make_arith_sample,
        make_multichain_multihop_group,
        make_py3_shadow_sample,
    )
    from .s4_model import S4RecurrentLM, project_ball_safe
else:
    from baselines import kv_cache_bytes_per_seq
    from data_pipeline import (
        MemmapBlockSampler,
        TEST_ENTITIES,
        TokenizerAdapter,
        make_arith_sample,
        make_multichain_multihop_group,
        make_py3_shadow_sample,
    )
    from s4_model import S4RecurrentLM, project_ball_safe


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


@torch.no_grad()
def eval_fineweb_nll(
    model: nn.Module,
    val_sampler: MemmapBlockSampler,
    think_steps: int,
    n_blocks: int = 32,
    batch_size: int = 8,
    device: torch.device | None = None,
    use_bf16: bool = True,
) -> dict[str, float]:
    model.eval()
    dev = device or next(model.parameters()).device
    total_loss = 0.0
    total_tok = 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and dev.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    for x, y in val_sampler.iter_eval_blocks(n_blocks=n_blocks, batch_size=batch_size, device=dev):
        with amp_ctx:
            logits = model(x, think_steps=think_steps)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tok += int(y.numel())
    nll = total_loss / max(1, total_tok)
    return {"nll": nll, "ppl": float(math.exp(min(20.0, nll))), "tokens": total_tok}


@torch.no_grad()
def eval_fineweb_len_extrap(
    model: nn.Module,
    val_sampler: MemmapBlockSampler,
    lengths: tuple[int, ...] = (1024, 2048, 4096),
    think_steps_list: tuple[int, ...] = (1, 4),
    n_tokens: int = 32768,
    device: torch.device | None = None,
    use_bf16: bool = True,
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate FineWeb-Edu validation NLL across context lengths (e.g. L=1024 -> 2048 -> 4096)."""
    import numpy as np

    model.eval()
    dev = device or next(model.parameters()).device
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and dev.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    arr = val_sampler.arr
    n_avail = int(arr.shape[0])
    out: dict[str, dict[str, dict[str, float]]] = {}
    for seq_len in lengths:
        max_start = n_avail - seq_len - 1
        if max_start <= 0:
            continue
        n_blocks = max(1, n_tokens // seq_len)
        batch_size = max(1, min(8, 8192 // seq_len))
        stride = max(1, max_start // max(1, n_blocks))
        starts = [min(max_start - 1, i * stride) for i in range(n_blocks)]
        per_len: dict[str, dict[str, float]] = {}
        for t in think_steps_list:
            total_loss = 0.0
            total_tok = 0
            for i in range(0, len(starts), batch_size):
                chunk = starts[i : i + batch_size]
                x = torch.from_numpy(np.stack([arr[s : s + seq_len] for s in chunk]).astype(np.int64)).to(dev)
                y = torch.from_numpy(np.stack([arr[s + 1 : s + seq_len + 1] for s in chunk]).astype(np.int64)).to(dev)
                with amp_ctx:
                    logits = model(x, think_steps=t)
                    loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
                total_loss += float(loss.item())
                total_tok += int(y.numel())
            nll = total_loss / max(1, total_tok)
            per_len[f"T{t}"] = {"nll": nll, "ppl": float(math.exp(min(20.0, nll))), "tokens": total_tok}
        out[f"L{seq_len}"] = per_len
    return out


@torch.no_grad()
def eval_zero_pad_reasoning(
    model: nn.Module,
    tokenizer: TokenizerAdapter,
    samples: list[tuple[str, str]],
    think_steps: int,
    device: torch.device,
    use_bf16: bool = True,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Exact length-grouped zero-PAD greedy generation accuracy (no PAD tokens ever enter attention/conv)."""
    model.eval()
    groups: dict[int, list[tuple[list[int], list[int]]]] = defaultdict(list)
    for p_str, a_str in samples:
        p_ids = tokenizer.encode(p_str)
        a_ids = tokenizer.encode(a_str)
        if p_ids and a_ids:
            groups[len(p_ids)].append((p_ids, a_ids))

    correct = 0
    total = 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    for _, items in groups.items():
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            p_tensor = torch.tensor([c[0] for c in chunk], dtype=torch.long, device=device)
            max_new = max(len(c[1]) for c in chunk)
            with amp_ctx:
                if isinstance(model, S4RecurrentLM):
                    out = model.generate(
                        p_tensor,
                        max_new_tokens=max_new,
                        think_steps=think_steps,
                        use_cache=True,
                        prompt_think_steps=1 if think_steps > 0 else None,
                    )
                else:
                    out = model.generate(p_tensor, max_new_tokens=max_new, think_steps=think_steps, use_cache=True)
            gen = out[:, p_tensor.size(1) :].tolist()
            for pred_ids, (_, gold_ids) in zip(gen, chunk):
                if pred_ids[: len(gold_ids)] == gold_ids:
                    correct += 1
                total += 1
    lo, hi = wilson_ci95(correct, total)
    return {"acc": correct / max(1, total), "correct": correct, "n": total, "ci95": [lo, hi]}


@torch.no_grad()
def eval_multichain_reasoning(
    model: nn.Module,
    tokenizer: TokenizerAdapter,
    groups_of_chains: list[list[tuple[str, str]]],
    think_steps: int,
    device: torch.device,
    use_bf16: bool = True,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate 3-chain shuffled multi-hop graphs reporting both single-query `acc` and uncheatable `all3_exact`."""
    model.eval()
    by_len: dict[int, list[tuple[int, list[int], list[int]]]] = defaultdict(list)
    graph_hits = [0] * len(groups_of_chains)
    graph_counts = [0] * len(groups_of_chains)
    for g_idx, chain_queries in enumerate(groups_of_chains):
        for p_str, a_str in chain_queries:
            p_ids = tokenizer.encode(p_str)
            a_ids = tokenizer.encode(a_str)
            if p_ids and a_ids:
                by_len[len(p_ids)].append((g_idx, p_ids, a_ids))
                graph_counts[g_idx] += 1

    correct = 0
    total = 0
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    for _, items in by_len.items():
        for i in range(0, len(items), batch_size):
            chunk = items[i : i + batch_size]
            p_tensor = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=device)
            max_new = max(len(c[2]) for c in chunk)
            with amp_ctx:
                if isinstance(model, S4RecurrentLM):
                    out = model.generate(
                        p_tensor,
                        max_new_tokens=max_new,
                        think_steps=think_steps,
                        use_cache=True,
                        prompt_think_steps=1 if think_steps > 0 else None,
                    )
                else:
                    out = model.generate(p_tensor, max_new_tokens=max_new, think_steps=think_steps, use_cache=True)
            gen = out[:, p_tensor.size(1) :].tolist()
            for pred_ids, (g_idx, _, gold_ids) in zip(gen, chunk):
                if pred_ids[: len(gold_ids)] == gold_ids:
                    correct += 1
                    graph_hits[g_idx] += 1
                total += 1
    valid_graphs = sum(1 for c in graph_counts if c > 0)
    all3_ok = sum(1 for h, c in zip(graph_hits, graph_counts) if c > 0 and h == c)
    lo, hi = wilson_ci95(correct, total)
    lo3, hi3 = wilson_ci95(all3_ok, valid_graphs)
    return {
        "acc": correct / max(1, total),
        "correct": correct,
        "n": total,
        "ci95": [lo, hi],
        "all3_exact": all3_ok / max(1, valid_graphs),
        "all3_correct": all3_ok,
        "n_graphs": valid_graphs,
        "all3_ci95": [lo3, hi3],
    }


@torch.no_grad()
def _score_continuation_ll(
    model: nn.Module,
    prompt_ids: list[int],
    cont_ids: list[int],
    think_steps: int,
    device: torch.device,
    use_bf16: bool = True,
) -> tuple[float, bool]:
    """Return (sum_log_prob, exact_greedy_match) for `cont_ids` following `prompt_ids` (zero-PAD)."""
    if not prompt_ids or not cont_ids:
        return -1e9, False
    full = prompt_ids + cont_ids
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(cont_ids, dtype=torch.long, device=device)
    tail_k = len(cont_ids)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    with amp_ctx:
        # Always evaluate public zero-shot via exact in-distribution full-sequence path (matches LM training)
        logits = model(x, think_steps=think_steps)[0, -tail_k:].float()
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    exact = bool((logits.argmax(dim=-1) == y).all().item())
    return float(tok_lp.sum().item()), exact


@torch.no_grad()
def _score_continuations_batched(
    model: nn.Module,
    pairs: list[tuple[list[int], list[int]]],
    think_steps: int,
    device: torch.device,
    use_bf16: bool = True,
    batch_size: int = 32,
) -> list[tuple[float, bool]]:
    """Length-sorted causal right-padded batch scoring (~8-10x faster than B=1; exact parity with unbatched).

    Because all models (ShortConv + Causal Attention + Damped RoPE) are strictly causal, right-padding
    placed strictly AFTER each sequence's final token has mathematically 0.0 effect on scored positions.
    """
    n = len(pairs)
    results: list[tuple[float, bool]] = [(-1e9, False)] * n
    valid: list[tuple[int, list[int], list[int]]] = []
    for idx, (p_ids, c_ids) in enumerate(pairs):
        if p_ids and c_ids:
            valid.append((idx, p_ids + c_ids, c_ids))
    if not valid:
        return results

    # Sort by input sequence length so each bucket has near-uniform length (<15% pad overhead)
    valid.sort(key=lambda item: len(item[1]) - 1)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )
    bs = max(1, int(batch_size))
    for start in range(0, len(valid), bs):
        chunk = valid[start : start + bs]
        max_in_len = max(len(item[1]) - 1 for item in chunk)
        x = torch.zeros((len(chunk), max_in_len), dtype=torch.long, device=device)
        for row_i, (_, full_ids, _) in enumerate(chunk):
            seq_in = full_ids[:-1]
            x[row_i, : len(seq_in)] = torch.tensor(seq_in, dtype=torch.long, device=device)
        with amp_ctx:
            logits = model(x, think_steps=think_steps).float()
        for row_i, (orig_idx, full_ids, c_ids) in enumerate(chunk):
            in_len = len(full_ids) - 1
            tail_k = len(c_ids)
            row_lg = logits[row_i, in_len - tail_k : in_len]
            y = torch.tensor(c_ids, dtype=torch.long, device=device)
            logp = F.log_softmax(row_lg, dim=-1)
            tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            exact = bool((row_lg.argmax(dim=-1) == y).all().item())
            results[orig_idx] = (float(tok_lp.sum().item()), exact)
    return results


@torch.no_grad()
def eval_public_zero_shot(
    model: nn.Module,
    tokenizer: TokenizerAdapter,
    think_steps: int,
    device: torch.device,
    max_examples: int = 500,
    benchmarks: tuple[str, ...] = ("lambada", "piqa", "hellaswag", "arc_easy", "arc_challenge"),
    use_bf16: bool = True,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Lightweight built-in zero-shot public benchmark harness (length-sorted batched scoring)."""
    if tokenizer.mode == "smoke":
        return {"skipped": "smoke_tokenizer"}
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:
        return {"skipped": f"datasets_unavailable: {exc}"}

    model.eval()
    results: dict[str, Any] = {}

    def run_mc(name: str, items: list[tuple[str, list[str], int]]) -> dict[str, Any]:
        selected = items[:max_examples]
        flat_pairs: list[tuple[list[int], list[int]]] = []
        meta: list[tuple[int, int, int]] = []  # (item_idx, choice_idx, char_len)
        for item_idx, (ctx, choices, _gold) in enumerate(selected):
            p_ids = tokenizer.encode(ctx)
            if len(p_ids) > 900:
                p_ids = p_ids[-900:]
            for ch_idx, ch in enumerate(choices):
                ch_s = ch.strip()
                c_ids = tokenizer.encode(" " + ch_s)
                if not c_ids:
                    continue
                flat_pairs.append((p_ids, c_ids))
                meta.append((item_idx, ch_idx, max(1, len(ch_s))))
        scored = _score_continuations_batched(model, flat_pairs, think_steps, device, use_bf16=use_bf16, batch_size=batch_size)
        best_scores = [-1e18] * len(selected)
        best_choice = [-1] * len(selected)
        for (item_idx, ch_idx, ch_len), (ll, _) in zip(meta, scored):
            norm_ll = ll / ch_len  # byte/char-length normalized (standard lm-eval acc_norm)
            if norm_ll > best_scores[item_idx]:
                best_scores[item_idx] = norm_ll
                best_choice[item_idx] = ch_idx
        correct = sum(1 for item_idx, (_, _, gold) in enumerate(selected) if best_choice[item_idx] == gold)
        total = len(selected)
        lo, hi = wilson_ci95(correct, total)
        return {"acc_norm": correct / max(1, total), "correct": correct, "n": total, "ci95": [lo, hi]}

    if "lambada" in benchmarks:
        try:
            ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
            lam_pairs: list[tuple[list[int], list[int]]] = []
            for i, row in enumerate(ds):
                if i >= max_examples:
                    break
                text = row["text"].strip()
                sp = text.rfind(" ")
                if sp <= 0:
                    continue
                p_ids = tokenizer.encode(text[:sp])
                c_ids = tokenizer.encode(text[sp:])
                if not p_ids or not c_ids:
                    continue
                lam_pairs.append((p_ids[-900:], c_ids))
            scored = _score_continuations_batched(model, lam_pairs, think_steps, device, use_bf16=use_bf16, batch_size=batch_size)
            correct = sum(int(exact) for _, exact in scored)
            ll_sum = sum(ll for ll, _ in scored)
            tok_sum = sum(len(c_ids) for _, c_ids in lam_pairs)
            total = len(lam_pairs)
            lo, hi = wilson_ci95(correct, total)
            results["lambada"] = {
                "acc": correct / max(1, total),
                "ppl": float(math.exp(min(20.0, -ll_sum / max(1, tok_sum)))),
                "n": total,
                "ci95": [lo, hi],
            }
        except Exception as exc:
            results["lambada"] = {"error": str(exc)}

    if "piqa" in benchmarks:
        ds_piqa = None
        last_exc: Exception | None = None
        for repo_id, kw in (
            ("baber/piqa", {"split": "validation"}),
            ("lighteval/piqa", {"split": "validation"}),
            ("ybisk/piqa", {"split": "validation"}),
            ("ybisk/piqa", {"split": "validation", "trust_remote_code": True}),
        ):
            try:
                ds_piqa = load_dataset(repo_id, **kw)
                break
            except Exception as exc:
                last_exc = exc
        if ds_piqa is not None:
            try:
                items = [(f"Goal: {r['goal']}\nSolution:", [r["sol1"], r["sol2"]], int(r["label"])) for r in ds_piqa]
                results["piqa"] = run_mc("piqa", items)
            except Exception as exc:
                results["piqa"] = {"error": str(exc)}
        else:
            results["piqa"] = {"error": str(last_exc)}

    if "hellaswag" in benchmarks:
        try:
            ds = load_dataset("Rowan/hellaswag", split="validation")
            items = []
            for r in ds:
                lbl = r.get("label", "")
                if str(lbl).isdigit():
                    ctx = f"{r['activity_label']}: {r['ctx']}"
                    items.append((ctx, list(r["endings"]), int(lbl)))
            results["hellaswag"] = run_mc("hellaswag", items)
        except Exception as exc:
            results["hellaswag"] = {"error": str(exc)}

    for arc_key, cfg in (("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")):
        if arc_key in benchmarks:
            try:
                ds = load_dataset("allenai/ai2_arc", cfg, split="validation")
                items = []
                for r in ds:
                    labels = r["choices"]["label"]
                    texts = r["choices"]["text"]
                    if r["answerKey"] in labels:
                        gold = labels.index(r["answerKey"])
                        items.append((f"Question: {r['question']}\nAnswer:", list(texts), gold))
                results[arc_key] = run_mc(arc_key, items)
            except Exception as exc:
                results[arc_key] = {"error": str(exc)}

    print(
        f"[zs T={think_steps}] "
        + " ".join(
            f"{k}={v.get('acc', v.get('acc_norm', 'err')):.4f}" if isinstance(v.get("acc", v.get("acc_norm")), float) else f"{k}=err"
            for k, v in results.items()
        ),
        flush=True,
    )
    return results


@torch.no_grad()
def eval_indep_perm_b_to_d_causal_probe(
    model: S4RecurrentLM,
    tokenizer: TokenizerAdapter,
    device: torch.device,
    n_pairs: int = 64,
    seed: int = 777,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Astra-audit-verified position-free B -> D causal intervention on unseen English 2-hop graphs.

    Recipient graph: A -> B -> C; Donor graph: A2 -> D -> E (with D -> F added to recipient).
    Crucially, recipient and donor sentences are INDEPENDENTLY shuffled so slot-index shortcuts cannot work.
    """
    model.eval()
    rng = random.Random(seed)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    ctrl_ok = 0
    flip_s1_ok = 0
    mut_s1_ok = 0
    unpatched_mut_ok = 0
    eligible = 0
    total = 0

    for _ in range(n_pairs):
        A, B, C, D, F_node, A2, E = rng.sample(TEST_ENTITIES, 7)
        rec_edges = [(A, B), (B, C), (D, F_node)]
        don_edges = [(A2, D), (D, E), (B, C)]
        rng.shuffle(rec_edges)
        rng.shuffle(don_edges)
        rec_p = " ".join(f"From {u} you travel to {v}." for u, v in rec_edges) + f" Starting at {A}, the final destination is"
        don_p = " ".join(f"From {u} you travel to {v}." for u, v in don_edges) + f" Starting at {A2}, the final destination is"

        r_ids = tokenizer.encode(rec_p)
        d_ids = tokenizer.encode(don_p)
        c_tok = tokenizer.encode(" " + C)
        f_tok = tokenizer.encode(" " + F_node)
        if not r_ids or not d_ids or not c_tok or not f_tok:
            continue
        r_t = torch.tensor([r_ids], dtype=torch.long, device=device)
        d_t = torch.tensor([d_ids], dtype=torch.long, device=device)

        with amp_ctx:
            xr, _, _ = model.encode_prelude(r_t)
            xd, _, _ = model.encode_prelude(d_t)
            kvr = model._build_rec_kvs(xr)
            kvd = model._build_rec_kvs(xd)
            hr0, xr_b = model._init_rec_state(xr)
            hd0, xd_b = model._init_rec_state(xd[:, -1:])
            # Step 1 (full h1 prefix aligns with training/prompt_think_steps=1 in-distribution Coda input)
            hr1_full = model._step_rec(hr0, kvr, xr.dtype, x0_b=xr_b)
            hr1 = hr1_full[:, -1:]
            hd1 = model._step_rec(hd0, kvd, xd.dtype, x0_b=xd_b)
            # Step 2 normal vs patched (donor step-1 latent injected into recipient step-2)
            hr2_ctrl = model._step_rec(hr1, kvr, xr.dtype, x0_b=xr_b[:, -1:])
            hr2_patch = model._step_rec(hd1, kvr, xr.dtype, x0_b=xr_b[:, -1:])

            def first_tok(h_last: torch.Tensor) -> int:
                if len(model.coda) == 0:
                    logits = model.lm_head(model.out_norm(h_last.to(xr.dtype)))
                else:
                    logits, _ = model._run_coda(torch.cat((hr1_full[:, :-1].to(xr.dtype), h_last.to(xr.dtype)), dim=1))
                return int(logits[0, -1].argmax().item())

            pred_ctrl = first_tok(hr2_ctrl)
            pred_patch = first_tok(hr2_patch)

        total += 1
        if pred_ctrl == c_tok[0]:
            ctrl_ok += 1
            eligible += 1
            if pred_patch != c_tok[0]:
                flip_s1_ok += 1
            if pred_patch == f_tok[0]:
                mut_s1_ok += 1
        if pred_ctrl == f_tok[0]:
            unpatched_mut_ok += 1

    return {
        "n": total,
        "ctrl_acc": ctrl_ok / max(1, total),
        "eligible": eligible,
        "flip_s1_rate": flip_s1_ok / max(1, eligible),
        "mut_s1_rate": mut_s1_ok / max(1, eligible),
        "unpatched_mut_ctrl": unpatched_mut_ok / max(1, total),
    }


@torch.no_grad()
def benchmark_efficiency(
    model: nn.Module,
    device: torch.device,
    think_steps: int = 8,
    prompt_len: int = 256,
    gen_tokens: int = 32,
    use_bf16: bool = True,
) -> dict[str, float]:
    model.eval()
    x = torch.randint(2, min(1000, model.vocab_size), (1, prompt_len), device=device)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    gen_kw: dict[str, Any] = {"think_steps": think_steps, "use_cache": True}
    if isinstance(model, S4RecurrentLM) and think_steps > 0:
        gen_kw["prompt_think_steps"] = 1
    with amp_ctx:
        _ = model.generate(x, max_new_tokens=4, **gen_kw)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    # Separate prefill (1 token) from pure decode (gen_tokens additional tokens)
    t_p0 = time.perf_counter()
    with amp_ctx:
        _ = model.generate(x, max_new_tokens=1, **gen_kw)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_prefill = time.perf_counter() - t_p0

    t0 = time.perf_counter()
    with amp_ctx:
        _ = model.generate(x, max_new_tokens=1 + gen_tokens, **gen_kw)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_total = time.perf_counter() - t0
    dt_decode = max(1e-6, dt_total - dt_prefill)
    peak_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if device.type == "cuda" else 0.0
    return {
        "decode_ms_per_tok": 1000.0 * dt_decode / max(1, gen_tokens),
        "prefill_ms": 1000.0 * dt_prefill,
        "peak_infer_vram_mb": peak_mb,
        "kv_mb_L2048_T16": kv_cache_bytes_per_seq(model, 2048, 16, 2) / 1e6,
        "kv_mb_L2048_T64": kv_cache_bytes_per_seq(model, 2048, 64, 2) / 1e6,
    }


@torch.no_grad()
def eval_recurrence_health(
    model: S4RecurrentLM,
    val_sampler: MemmapBlockSampler,
    tokenizer: TokenizerAdapter,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """K-077 anti-self-deception telemetry: detects g_in->1 / z(t>=2)->0 single-step collapse."""
    model.eval()
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    core = model.rec_layers[0]
    out: dict[str, Any] = {}
    rng = random.Random(2026)
    py_ids = [tokenizer.encode(make_py3_shadow_sample(rng, split="test")[0]) for _ in range(8)]
    ml = max(len(z) for z in py_ids)
    x_py = torch.tensor([z + [0] * (ml - len(z)) for z in py_ids], dtype=torch.long, device=device)
    x_fw, _ = val_sampler.sample_batch(2, device=device)
    x_fw = x_fw[:, : min(128, x_fw.size(1))]

    for label, x in (("fineweb", x_fw), ("py3_shadow", x_py)):
        with amp_ctx:
            x0, _, _ = model.encode_prelude(x)
            kv = core.build_kv(x0)
            ht, x0_ref = model._init_rec_state(x0)
            h1_dn = lg1 = None
            stats: dict[str, Any] = {}
            if core.core_mode == "adapter":
                W = core.adapter.weight.float()
                d_m = model.d_model
                stats["adapter_wh_over_wx"] = round(float(W[:, :d_m].norm().item() / max(1e-8, W[:, d_m:].norm().item())), 4)
            elif core.core_mode == "res_adapter":
                W = core.adapt_h.weight.float()
                stats["adapter_wh_norm"] = round(float(W.norm().item()), 4)
                stats["adapter_wh_rms"] = round(float(W.square().mean().sqrt().item()), 5)
            if getattr(core, "core_pos_enc", "nope") == "hybrid_damped_rope":
                stats["damp_alphas"] = [round(float(a), 5) for a in core.get_damp_alphas(torch.float32).tolist()]
            for t in range(1, 9):
                if core.core_mode in ("adapter", "res_adapter"):
                    h_next = core.step(ht, kv, model.ball_rms, x0.dtype, x0_b=x0_ref)
                    g_mean = 0.0
                    z_mean = 1.0
                elif core.x0_gate is not None:
                    g_in = core.x0_gate_max * core.x0_gate(ht, x0_ref)
                    s = (1.0 - g_in) * ht + g_in * x0_ref
                    a = core.attn_cross(s, kv)
                    r = s + a
                    u = r + core.mlp(core.norm_ff(r))
                    g_mean = float(g_in.float().mean().item())
                    z = core.halt_gate(ht, a)
                    z_mean = float(z.float().mean().item())
                    h_next = project_ball_safe((1.0 - z) * ht + z * u, model.ball_rms)
                else:
                    a = core.attn_cross(ht, kv)
                    u = a + core.mlp(core.norm_ff(a))
                    g_mean = 0.0
                    z = core.halt_gate(ht, a)
                    z_mean = float(z.float().mean().item())
                    h_next = project_ball_safe((1.0 - z) * ht + z * u, model.ball_rms)
                step_n = (h_next - ht).float().norm(dim=-1)
                if t == 1:
                    h1_dn = step_n.clamp_min(1e-6)
                rel_step = float((step_n / h1_dn).mean().item())
                if t in (1, 2, 4, 8):
                    hc = h_next.to(x0.dtype)
                    logits_t, _, z_out_t = model._run_coda(hc, return_hidden=True)
                    lg = logits_t[:, -1, :].float()
                    if t == 1:
                        lg1 = F.log_softmax(lg, dim=-1)
                        kl = 0.0
                    else:
                        pt = F.log_softmax(lg, dim=-1)
                        kl = float(F.kl_div(lg1, pt.exp(), reduction="batchmean").item())
                    stats[f"T{t}"] = {
                        "g_in": round(g_mean, 4),
                        "z": round(z_mean, 4),
                        "rel_step": round(rel_step, 4),
                        "kl_vs_t1": round(kl, 5),
                    }
                ht = h_next
            stats["collapsed_to_t1"] = bool((core.core_mode == "gated" and stats["T4"]["g_in"] > 0.96) or stats["T4"]["kl_vs_t1"] < 0.002)
            out[label] = stats
    if model.aux_obj == "subspace_jepa":
        with amp_ctx:
            x0, _, _ = model.encode_prelude(x_fw)
            h_f, x0_r = model._init_rec_state(x0)
            kvs = model._build_rec_kvs(x0)
            for _ in range(4):
                h_f = model._step_rec(h_f, kvs, x0.dtype, x0_b=x0_r)
            _, _, z_f = model._run_coda(h_f.to(x0.dtype), return_hidden=True)
            src_h = z_f if model.aux_loc == "readout" else (x0 if model.aux_loc == "prelude" else h_f.to(x0.dtype))
            L = x0.size(1)
            H = min(8, max(2, L // 4))
            stride = max(1, min(16, (L - H) // 4))
            t_sub = F.avg_pool1d(x0[:, 1:].detach().transpose(1, 2), kernel_size=H, stride=stride).transpose(1, 2).float()
            n_pos = t_sub.size(1)
            k = F.normalize(t_sub * torch.rsqrt(t_sub.square().mean(dim=-1, keepdim=True) + 1e-6), dim=-1).reshape(-1, model.d_model)
            raw = model.jepa_fc2(F.silu(model.jepa_fc1(model.jepa_norm(src_h[:, : L - H : stride][:, :n_pos])))).float()
            A = raw.reshape(-1, model.jepa_rank, model.d_model)
            us = []
            for m in range(model.jepa_rank):
                v = A[:, m, :]
                for u_prev in us:
                    v = v - (v * u_prev).sum(dim=-1, keepdim=True) * u_prev
                v = v * torch.rsqrt(v.square().sum(dim=-1, keepdim=True) + 1e-6)
                us.append(v)
            U = torch.stack(us, dim=1)
            gram = torch.einsum("nrd,nsd->nrs", U, U)
            eye = torch.eye(model.jepa_rank, device=U.device).unsqueeze(0)
            ortho_err = float((gram - eye).abs().max().item())
            proj_pos = torch.einsum("nrd,nd->nr", U, k).square()
            pos_cos = float(torch.sqrt(proj_pos.sum(dim=1) + 1e-6).mean().item())
            axis_e = proj_pos.mean(dim=0)
            axis_frac = [round(float(x / max(1e-8, axis_e.sum().item())), 4) for x in axis_e]
            proj_all = torch.einsum("nrd,md->nrm", U, k).square().sum(dim=1)
            mask = ~torch.eye(U.size(0), dtype=torch.bool, device=U.device)
            neg_cos = float(torch.sqrt(proj_all[mask] + 1e-6).mean().item()) if U.size(0) > 1 else 0.0
            out["subspace_health"] = {
                "ortho_err": round(ortho_err, 6),
                "pos_cos": round(pos_cos, 4),
                "neg_cos": round(neg_cos, 4),
                "axis_energy_fracs": axis_frac,
            }
    return out


def run_full_eval_suite(
    model: nn.Module,
    tokenizer: TokenizerAdapter,
    val_sampler: MemmapBlockSampler,
    device: torch.device,
    arch_name: str,
    quick: bool = False,
    run_public_zs: bool = True,
    use_bf16: bool = True,
    zs_max_examples: int = 500,
) -> dict[str, Any]:
    """Run complete frontier evaluation battery and return JSON-serializable report."""
    report: dict[str, Any] = {}
    t_grid = [0, 1, 2, 4, 8] if quick else [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64]
    if arch_name == "dense":
        t_grid = [0]
    elif arch_name == "huginn":
        t_grid = [t for t in t_grid if t > 0]

    n_val_blocks = 8 if quick else 32
    fw_curve: dict[str, dict[str, float]] = {}
    for t in t_grid:
        fw_curve[f"T{t}"] = eval_fineweb_nll(model, val_sampler, think_steps=t, n_blocks=n_val_blocks, batch_size=4 if quick else 8, device=device, use_bf16=use_bf16)
    report["fineweb_val"] = fw_curve
    if not quick and arch_name != "dense":
        osc_pairs = [(7, 8), (15, 16), (31, 32), (63, 64)]
        osc_diffs = [
            abs(fw_curve[f"T{a}"]["nll"] - fw_curve[f"T{b}"]["nll"])
            for a, b in osc_pairs
            if f"T{a}" in fw_curve and f"T{b}" in fw_curve
        ]
        report["fineweb_odd_even_osc_max"] = max(osc_diffs) if osc_diffs else 0.0
    if not quick:
        len_ts = (0,) if arch_name == "dense" else (1, 4)
        len_extrap = eval_fineweb_len_extrap(
            model,
            val_sampler,
            lengths=(1024, 2048, 4096),
            think_steps_list=len_ts,
            n_tokens=32768,
            device=device,
            use_bf16=use_bf16,
        )
        if len_extrap:
            report["fineweb_len_extrap"] = len_extrap

    # Shortcut-free Zero-PAD Zero-CoT reasoning (Py3-Shadow, Arith2/4, 3-Chain Shuffled Multi-Hop d=2..16)
    rng = random.Random(2026)
    n_reason = 16 if quick else 128
    n_mh_graphs = 8 if quick else 48  # 48 graphs x 3 chains = 144 queries per depth
    py_samples = [make_py3_shadow_sample(rng, split="test") for _ in range(n_reason)]
    a2_samples = [make_arith_sample(rng, n_ops=2, split="test") for _ in range(n_reason)]
    a4_samples = [make_arith_sample(rng, n_ops=4, split="test") for _ in range(n_reason)]
    mh_depths = (2, 4) if quick else (2, 4, 6, 8, 12, 16)
    mh_groups = {
        d: [make_multichain_multihop_group(rng, hops=d, split="test", n_chains=3) for _ in range(n_mh_graphs)]
        for d in mh_depths
    }

    reason_t = [0] if arch_name == "dense" else ([1, 4, 8] if quick else [0, 1, 2, 4, 8, 12])
    if arch_name == "huginn":
        reason_t = [t for t in reason_t if t > 0]
    reason_out: dict[str, Any] = {"py3_shadow": {}, "arith2": {}, "arith4": {}, "multihop_3chain": {}}
    for t in reason_t:
        reason_out["py3_shadow"][f"T{t}"] = eval_zero_pad_reasoning(model, tokenizer, py_samples, t, device, use_bf16=use_bf16)
        reason_out["arith2"][f"T{t}"] = eval_zero_pad_reasoning(model, tokenizer, a2_samples, t, device, use_bf16=use_bf16)
        reason_out["arith4"][f"T{t}"] = eval_zero_pad_reasoning(model, tokenizer, a4_samples, t, device, use_bf16=use_bf16)
    for d in mh_depths:
        t_eval = 0 if arch_name == "dense" else min(18, max(2, d + 2))
        reason_out["multihop_3chain"][f"d{d}_T{t_eval}"] = eval_multichain_reasoning(
            model, tokenizer, mh_groups[d], t_eval, device, use_bf16=use_bf16
        )
    report["reasoning_zero_cot"] = reason_out

    if isinstance(model, S4RecurrentLM):
        report["causal_b_to_d"] = eval_indep_perm_b_to_d_causal_probe(model, tokenizer, device, n_pairs=16 if quick else 64, use_bf16=use_bf16)
        report["recurrence_health"] = eval_recurrence_health(model, val_sampler, tokenizer, device, use_bf16=use_bf16)

    if run_public_zs and not quick:
        zs_steps = [0] if arch_name == "dense" else [1, 4, 8]
        report["public_zero_shot"] = {
            f"T{t}": eval_public_zero_shot(model, tokenizer, think_steps=t, device=device, max_examples=zs_max_examples, use_bf16=use_bf16)
            for t in zs_steps
        }

    p_len = 64 if quick else 256
    g_tok = 8 if quick else 32
    if arch_name == "dense":
        report["efficiency"] = benchmark_efficiency(model, device, think_steps=0, prompt_len=p_len, gen_tokens=g_tok, use_bf16=use_bf16)
    else:
        eff_t8 = benchmark_efficiency(model, device, think_steps=8, prompt_len=p_len, gen_tokens=g_tok, use_bf16=use_bf16)
        eff_t4 = benchmark_efficiency(model, device, think_steps=4, prompt_len=p_len, gen_tokens=g_tok, use_bf16=use_bf16)
        eff_t1 = benchmark_efficiency(model, device, think_steps=1, prompt_len=p_len, gen_tokens=g_tok, use_bf16=use_bf16)
        eff_t8["decode_ms_per_tok_T1"] = eff_t1["decode_ms_per_tok"]
        eff_t8["decode_ms_per_tok_T4"] = eff_t4["decode_ms_per_tok"]
        eff_t8["decode_ms_per_tok_T8"] = eff_t8["decode_ms_per_tok"]
        report["efficiency"] = eff_t8
    return report
