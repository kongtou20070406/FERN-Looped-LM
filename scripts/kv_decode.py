"""Exact Batched Incremental KV-Cache Greedy Decoding for DenseMatchedLM & FERNv5DualBankLM.

Provides 50x-100x speedup on `lm-eval` `generate_until` benchmarks (DROP, GSM8K, BBH, MATH-500)
while preserving exact mathematical parity with uncached B=1 full-sequence `model(x, think_steps=T)`:
  - Batched right-padded prefill (exact causal equivalence for every prefix `0..L_b-1`)
  - Exact `CausalShortConv` per-sample state extraction (handles `L_b < conv_k - 1`)
  - Exact per-sample RoPE positions `cur_pos[b]` via `_apply_rope_nobreak`
  - Exact Bank-1 O(L) evidence cache + Bank-2 O(W) sliding live-draft cache with exact ALiBi + `-ln 2`
    overlap measure conservation and window eviction for `dist >= W`
  - Immediate active-batch compaction as finished samples hit `until` or `max_gen_toks`
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch.nn import functional as F

from baselines import DenseMatchedLM
from fern_v4 import _apply_rope_nobreak
from fern_v5_dualbank import FERNv5DualBankLM, _rms_norm_f32, _rms_val_f32
from s4_model import _join_heads, _split_heads


def supports_kv_decode(model: torch.nn.Module, is_dense: bool, use_adaptive: bool) -> bool:
    if is_dense and isinstance(model, DenseMatchedLM):
        return not use_adaptive
    if isinstance(model, FERNv5DualBankLM) and model.kv_mode in ("dual_bank_live", "frozen_kv"):
        # Supports both fixed-T and zero-parameter adaptive halting (exact forward_multi_depth parity)
        if type(model) is FERNv5DualBankLM and model.state_mix != "cum_norm":
            return True
    return False


def _extract_conv_cache(short_conv: Any, x_emb: torch.Tensor, lens: list[int]) -> torch.Tensor | None:
    """Extract exact per-sample `(B, k-1, d)` conv_cache ending at `L_b - 1` from right-padded embeddings."""
    if short_conv is None or short_conv.kernel_size <= 1 or short_conv.norm is None:
        return None
    k_m1 = short_conv.kernel_size - 1
    nx = short_conv.norm(x_emb)  # (B, max_L, d)
    B, _, d = nx.shape
    cache = torch.zeros((B, k_m1, d), dtype=nx.dtype, device=nx.device)
    for b, lb in enumerate(lens):
        take = min(lb, k_m1)
        if take > 0:
            cache[b, k_m1 - take :, :] = nx[b, lb - take : lb, :]
    return cache


def _std_layer_step_1tok(
    layer: Any,
    x: torch.Tensor,
    cur_pos: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    col_idx: int,
    valid_kv: torch.Tensor,
    key_pos: torch.Tensor,
) -> torch.Tensor:
    """Exact 1-token batched decode step for CausalQKNormRoPELayer with right-padded KV buffer."""
    d = x.size(-1)
    q_raw, k_raw, v_raw = layer.qkv(layer.norm_attn(x)).split((d, layer.kv_dim, layer.kv_dim), dim=-1)
    q = _apply_rope_nobreak(layer.q_norm(_split_heads(q_raw, layer.n_heads)), cur_pos, layer.rope_frequencies)
    k = _apply_rope_nobreak(layer.k_norm(_split_heads(k_raw, layer.n_kv_heads)), cur_pos, layer.rope_frequencies)
    v = _split_heads(v_raw, layer.n_kv_heads)
    k_buf[:, :, col_idx : col_idx + 1, :] = k.to(k_buf.dtype)
    v_buf[:, :, col_idx : col_idx + 1, :] = v.to(v_buf.dtype)
    k_sl = k_buf[:, :, : col_idx + 1, :].to(q.dtype)
    v_sl = v_buf[:, :, : col_idx + 1, :].to(q.dtype)
    alphas = getattr(layer, "_const_damp_alphas", None)
    if alphas is not None:
        dist = (cur_pos - key_pos[:, : col_idx + 1]).to(torch.float32)  # (B, S)
        bias = (-alphas[None, :, None] * dist[:, None, :]).unsqueeze(-2)  # (B, H, 1, S)
        bias = bias.masked_fill(~valid_kv[:, None, None, : col_idx + 1], float("-inf")).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k_sl, v_sl, attn_mask=bias, enable_gqa=layer.enable_gqa)
    else:
        mask = valid_kv[:, None, None, : col_idx + 1]
        out = F.scaled_dot_product_attention(q, k_sl, v_sl, attn_mask=mask, enable_gqa=layer.enable_gqa)
    x = x + layer.wo(_join_heads(out))
    return x + layer.mlp(layer.norm_ff(x))


def _dense_decode_batch(
    model: DenseMatchedLM,
    batch_items: list[tuple[list[int], list[str], int]],
    tok_decode: Any,
    eot_id: int,
    device: torch.device,
    amp_ctx: Any,
) -> list[str]:
    B = len(batch_items)
    lens = [len(p) for p, _, _ in batch_items]
    untils_b = [u for _, u, _ in batch_items]
    mts = [mt for _, _, mt in batch_items]
    max_lp = max(lens)
    max_mt = max(mts)
    max_tot = max_lp + max_mt

    x_pre = torch.full((B, max_lp), eot_id, dtype=torch.long, device=device)
    for bi, (p, _, _) in enumerate(batch_items):
        x_pre[bi, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

    valid_kv = torch.zeros((B, max_tot), dtype=torch.bool, device=device)
    key_pos = torch.zeros((B, max_tot), dtype=torch.int64, device=device)
    pos_ar = torch.arange(max_lp, dtype=torch.int64, device=device)
    for bi, lb in enumerate(lens):
        valid_kv[bi, :lb] = True
        key_pos[bi, :max_lp] = pos_ar

    # 1) Batched right-padded prefill
    with amp_ctx:
        emb = model.tok_emb(x_pre)
        conv_c = _extract_conv_cache(model.short_conv, emb, lens)
        x, _ = model.short_conv(emb)
        kv_bufs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in model.layers:
            x, (k_pre, v_pre) = layer(x)
            kb = torch.empty((B, k_pre.size(1), max_tot, k_pre.size(3)), dtype=k_pre.dtype, device=device)
            vb = torch.empty_like(kb)
            kb[:, :, :max_lp, :] = k_pre
            vb[:, :, :max_lp, :] = v_pre
            kv_bufs.append((kb, vb))
        z_out = model.out_norm(x)
        row_idx = torch.arange(B, device=device)
        last_pos = torch.tensor([lb - 1 for lb in lens], dtype=torch.long, device=device)
        lg0 = F.linear(z_out[row_idx, last_pos], model.lm_head.weight).float()

    next_toks = lg0.argmax(dim=-1).tolist()
    results = [""] * B
    active = list(range(B))
    gen_ids: list[list[int]] = [[] for _ in range(B)]
    cur_pos_list = list(lens)

    def _consume_and_compact(toks: list[int], col_state: dict[str, Any]) -> list[int] | None:
        keep_local: list[int] = []
        next_step_toks: list[int] = []
        for bi, orig_b in enumerate(col_state["active"]):
            nt = int(toks[bi])
            gen_ids[orig_b].append(nt)
            txt = tok_decode(gen_ids[orig_b])
            hit = any(u in txt for u in untils_b[orig_b])
            if hit or len(gen_ids[orig_b]) >= mts[orig_b]:
                for u in untils_b[orig_b]:
                    if u in txt:
                        txt = txt.split(u)[0]
                results[orig_b] = txt
            else:
                keep_local.append(bi)
                next_step_toks.append(nt)
        if not keep_local:
            col_state["active"] = []
            return None
        if len(keep_local) < len(col_state["active"]):
            kt = torch.tensor(keep_local, dtype=torch.long, device=device)
            col_state["active"] = [col_state["active"][k] for k in keep_local]
            col_state["cur_pos"] = [col_state["cur_pos"][k] for k in keep_local]
            if col_state["conv_c"] is not None:
                col_state["conv_c"] = col_state["conv_c"].index_select(0, kt)
            col_state["valid_kv"] = col_state["valid_kv"].index_select(0, kt)
            col_state["key_pos"] = col_state["key_pos"].index_select(0, kt)
            col_state["kv_bufs"] = [(kb.index_select(0, kt), vb.index_select(0, kt)) for kb, vb in col_state["kv_bufs"]]
        return next_step_toks

    st: dict[str, Any] = {
        "active": active,
        "cur_pos": cur_pos_list,
        "conv_c": conv_c,
        "valid_kv": valid_kv,
        "key_pos": key_pos,
        "kv_bufs": kv_bufs,
    }
    step_toks = _consume_and_compact(next_toks, st)
    col_idx = max_lp

    while step_toks is not None and col_idx < max_tot:
        b_cur = len(step_toks)
        inp = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
        pos_t = torch.tensor(st["cur_pos"], dtype=torch.int64, device=device).unsqueeze(1)  # (b_cur, 1)
        st["valid_kv"][:, col_idx] = True
        st["key_pos"][:, col_idx] = pos_t.squeeze(1)

        with amp_ctx:
            emb = model.tok_emb(inp)
            x, st["conv_c"] = model.short_conv(emb, st["conv_c"])
            for l_idx, layer in enumerate(model.layers):
                kb, vb = st["kv_bufs"][l_idx]
                x = _std_layer_step_1tok(layer, x, pos_t, kb, vb, col_idx, st["valid_kv"], st["key_pos"])
            z_out = model.out_norm(x[:, 0])
            lg = F.linear(z_out, model.lm_head.weight).float()

        st["cur_pos"] = [p + 1 for p in st["cur_pos"]]
        col_idx += 1
        step_toks = _consume_and_compact(lg.argmax(dim=-1).tolist(), st)

    return results


def _fern_core_pass1_1tok(
    layer: Any,
    h: torch.Tensor,
    cur_pos: torch.Tensor,
    scale: torch.Tensor,
    kb: torch.Tensor,
    vb: torch.Tensor,
    col_idx: int,
    valid_kv: torch.Tensor,
    key_pos: torch.Tensor,
) -> torch.Tensor:
    """Exact 1-token Pass-1 (t=1) Core layer writing into Bank-1 KV_E buffer."""
    hn = layer.norm_attn(h)
    q = layer.q_norm(_split_heads(layer.wq(hn), layer.n_heads))
    k_raw, v_raw = layer.wkv(hn).chunk(2, dim=-1)
    k = layer.k_norm(_split_heads(k_raw, layer.n_kv_heads))
    v = _split_heads(v_raw, layer.n_kv_heads)
    if layer.core_pos_enc != "nope":
        q = _apply_rope_nobreak(q, cur_pos, layer.rope_frequencies)
        k = _apply_rope_nobreak(k, cur_pos, layer.rope_frequencies)
    kb[:, :, col_idx : col_idx + 1, :] = k.to(kb.dtype)
    vb[:, :, col_idx : col_idx + 1, :] = v.to(vb.dtype)
    q_sc = q * scale.to(q.dtype)
    k_sl = kb[:, :, : col_idx + 1, :].to(q.dtype)
    v_sl = vb[:, :, : col_idx + 1, :].to(q.dtype)
    alphas = getattr(layer, "_const_damp_alphas", None)
    if alphas is not None:
        dist = (cur_pos - key_pos[:, : col_idx + 1]).to(torch.float32)  # (B, S)
        bias = (-alphas[None, :, None] * dist[:, None, :]).unsqueeze(-2)
        bias = bias.masked_fill(~valid_kv[:, None, None, : col_idx + 1], float("-inf")).to(q.dtype)
        out = F.scaled_dot_product_attention(q_sc, k_sl, v_sl, attn_mask=bias, enable_gqa=layer.enable_gqa)
    else:
        mask = valid_kv[:, None, None, : col_idx + 1]
        out = F.scaled_dot_product_attention(q_sc, k_sl, v_sl, attn_mask=mask, enable_gqa=layer.enable_gqa)
    h = h + layer.wo(_join_heads(out))
    return h + layer.mlp(layer.norm_ff(h))


def _fern_dualbank_layer_1tok(
    model: FERNv5DualBankLM,
    layer: Any,
    cur: torch.Tensor,
    cur_pos: torch.Tensor,
    scale: torch.Tensor,
    ke_buf: torch.Tensor,
    ve_buf: torch.Tensor,
    col_idx: int,
    valid_kv: torch.Tensor,
    key_pos: torch.Tensor,
    b2_k: torch.Tensor | None,
    b2_v: torch.Tensor | None,
    b2_pos: torch.Tensor | None,
    b2_valid: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Exact 1-token Dual-Bank (or Frozen-KV) Core layer for t >= 2 with O(W) sliding Bank-2 cache."""
    zn = layer.norm_attn(cur)
    q = layer.q_norm(_split_heads(layer.wq(zn), layer.n_heads))
    if layer.core_pos_enc != "nope":
        q = _apply_rope_nobreak(q, cur_pos, layer.rope_frequencies)
    q_sc = q * scale.to(q.dtype)
    ke = ke_buf[:, :, : col_idx + 1, :].to(q.dtype)
    ve = ve_buf[:, :, : col_idx + 1, :].to(q.dtype)
    alphas = getattr(layer, "_const_damp_alphas", None)
    cur_s = col_idx + 1
    dist_e = (cur_pos - key_pos[:, :cur_s]).to(torch.float32)  # (B, cur_s)
    ve_mask = valid_kv[:, :cur_s]

    if model.kv_mode == "frozen_kv":
        if alphas is not None:
            be = (-alphas[None, :, None] * dist_e[:, None, :]).unsqueeze(-2)
            be = be.masked_fill(~ve_mask[:, None, None, :], float("-inf")).to(q.dtype)
            out = F.scaled_dot_product_attention(q_sc, ke, ve, attn_mask=be, enable_gqa=layer.enable_gqa)
        else:
            out = F.scaled_dot_product_attention(q_sc, ke, ve, attn_mask=ve_mask[:, None, None, :], enable_gqa=layer.enable_gqa)
        cur = cur + layer.wo(_join_heads(out))
        return cur + layer.mlp(layer.norm_ff(cur)), b2_k, b2_v, b2_pos, b2_valid

    # Dual-Bank live: compute live (K, V) for this 1 token and append to O(W) sliding cache
    k_raw, v_raw = layer.wkv(zn).chunk(2, dim=-1)
    kl_new = layer.k_norm(_split_heads(k_raw, layer.n_kv_heads))
    vl_new = _split_heads(v_raw, layer.n_kv_heads)
    if layer.core_pos_enc != "nope":
        kl_new = _apply_rope_nobreak(kl_new, cur_pos, layer.rope_frequencies)

    assert b2_k is not None and b2_v is not None and b2_pos is not None and b2_valid is not None
    b2_k = torch.cat((b2_k, kl_new.to(b2_k.dtype)), dim=-2)
    b2_v = torch.cat((b2_v, vl_new.to(b2_v.dtype)), dim=-2)
    b2_pos = torch.cat((b2_pos, cur_pos), dim=-1)  # (B, W_cur)
    b2_valid = torch.cat((b2_valid, torch.ones((cur.size(0), 1), dtype=torch.bool, device=cur.device)), dim=-1)
    if model.w_draft > 0 and b2_k.size(-2) > model.w_draft:
        w = model.w_draft
        b2_k = b2_k[:, :, -w:, :]
        b2_v = b2_v[:, :, -w:, :]
        b2_pos = b2_pos[:, -w:]
        b2_valid = b2_valid[:, -w:]

    dist_z = (cur_pos - b2_pos).to(torch.float32)  # (B, W_cur)
    if model.w_draft > 0:
        w_f = float(model.w_draft)
        near_e = ve_mask & (dist_e >= 0.0) & (dist_e < w_f)
        vz_mask = b2_valid & (dist_z >= 0.0) & (dist_z < w_f)
    else:
        near_e = ve_mask
        vz_mask = b2_valid

    n_h = layer.n_heads
    if alphas is not None:
        be = -alphas[None, :, None] * dist_e[:, None, :]  # (B, H, cur_s)
        bz = -alphas[None, :, None] * dist_z[:, None, :]  # (B, H, W_cur)
    else:
        be = torch.zeros((cur.size(0), n_h, cur_s), dtype=torch.float32, device=cur.device)
        bz = torch.zeros((cur.size(0), n_h, b2_k.size(-2)), dtype=torch.float32, device=cur.device)

    if model.measure_norm:
        ln2 = -math.log(2.0)
        be = be + ln2 * near_e[:, None, :].to(torch.float32)
        bz = bz + ln2 * vz_mask[:, None, :].to(torch.float32)

    be = be.masked_fill(~ve_mask[:, None, :], float("-inf"))
    bz = bz.masked_fill(~vz_mask[:, None, :], float("-inf"))
    bias = torch.cat((be, bz), dim=-1).unsqueeze(-2).to(q.dtype)  # (B, H, 1, cur_s + W_cur)

    k_all = torch.cat((ke, b2_k.to(q.dtype)), dim=-2)
    v_all = torch.cat((ve, b2_v.to(q.dtype)), dim=-2)
    out = F.scaled_dot_product_attention(q_sc, k_all, v_all, attn_mask=bias, enable_gqa=layer.enable_gqa)
    cur = cur + layer.wo(_join_heads(out))
    return cur + layer.mlp(layer.norm_ff(cur)), b2_k, b2_v, b2_pos, b2_valid


def _select_adaptive_1tok_logits(
    lg_by_t: list[torch.Tensor],
    kl_tau: float,
    ent_t1_tau: float,
    adapt_tracker: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Exact 1-token adaptive halting across depths 1..max_T matching `forward_adaptive_logits`."""
    max_t = len(lg_by_t)
    B = lg_by_t[0].size(0)
    dev = lg_by_t[0].device
    lg1 = lg_by_t[0]
    if max_t == 1 or (kl_tau <= 0.0 and ent_t1_tau <= 0.0):
        if adapt_tracker is not None:
            adapt_tracker["tokens"] += B
            adapt_tracker["sum_T"] += float(max_t * B)
            k = f"T{max_t}"
            adapt_tracker["exit_counts"][k] = adapt_tracker["exit_counts"].get(k, 0) + B
        return lg_by_t[-1]

    log_p_prev = F.log_softmax(lg1, dim=-1)
    p_prev = log_p_prev.exp()
    out_lg = lg1.clone()
    exit_step = torch.full((B,), max_t, dtype=torch.int64, device=dev)
    halted = torch.zeros((B,), dtype=torch.bool, device=dev)

    if ent_t1_tau > 0.0:
        ent1 = (-(p_prev * log_p_prev).sum(dim=-1)).clamp_min(0.0)
        halt1 = ent1 < ent_t1_tau
        halted = halt1
        exit_step = torch.where(halt1, torch.ones_like(exit_step), exit_step)

    for t in range(2, max_t + 1):
        if bool(halted.all().item()):
            break
        lg_t = lg_by_t[t - 1]
        log_p_t = F.log_softmax(lg_t, dim=-1)
        p_t = log_p_t.exp()
        still_active = ~halted
        out_lg = torch.where(still_active.unsqueeze(-1), lg_t, out_lg)
        if kl_tau > 0.0 and t < max_t:
            kl_t = (p_t * (log_p_t - log_p_prev)).sum(dim=-1).clamp_min(0.0)
            newly_halted = still_active & (kl_t < kl_tau)
            exit_step = torch.where(newly_halted, torch.full_like(exit_step, t), exit_step)
            halted = halted | newly_halted
        log_p_prev = log_p_t

    if adapt_tracker is not None:
        adapt_tracker["tokens"] += B
        adapt_tracker["sum_T"] += float(exit_step.float().sum().item())
        cnts = torch.bincount(exit_step - 1, minlength=max_t).cpu().tolist()
        for i, c in enumerate(cnts):
            if c > 0:
                k = f"T{i + 1}"
                adapt_tracker["exit_counts"][k] = adapt_tracker["exit_counts"].get(k, 0) + int(c)
    return out_lg


def _fern_decode_batch(
    model: FERNv5DualBankLM,
    think_steps: int,
    batch_items: list[tuple[list[int], list[str], int]],
    tok_decode: Any,
    eot_id: int,
    device: torch.device,
    amp_ctx: Any,
    use_adaptive: bool = False,
    adaptive_kl_tau: float = 0.0,
    adaptive_ent_t1: float = 0.0,
    adapt_tracker: dict[str, Any] | None = None,
) -> list[str]:
    B = len(batch_items)
    lens = [len(p) for p, _, _ in batch_items]
    untils_b = [u for _, u, _ in batch_items]
    mts = [mt for _, _, mt in batch_items]
    max_lp = max(lens)
    max_mt = max(mts)
    max_tot = max_lp + max_mt
    n_extra = max(0, think_steps - 1)
    w_cap = model.w_draft if model.w_draft > 0 else max_tot

    x_pre = torch.full((B, max_lp), eot_id, dtype=torch.long, device=device)
    for bi, (p, _, _) in enumerate(batch_items):
        x_pre[bi, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

    valid_kv = torch.zeros((B, max_tot), dtype=torch.bool, device=device)
    key_pos = torch.zeros((B, max_tot), dtype=torch.int64, device=device)
    pos_ar = torch.arange(max_lp, dtype=torch.int64, device=device)
    for bi, lb in enumerate(lens):
        valid_kv[bi, :lb] = True
        key_pos[bi, :max_lp] = pos_ar

    # 1) Batched right-padded prefill capturing Prelude KV, Bank-1 KV_E, Bank-2 O(W) sliding KV, and Coda KV
    with amp_ctx:
        emb = model.tok_emb(x_pre)
        conv_c = _extract_conv_cache(model.short_conv, emb, lens)
        x = model.short_conv(emb)[0] if model.short_conv is not None else emb

        pre_bufs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in model.prelude:
            x, (kp, vp) = layer(x)
            kb = torch.empty((B, kp.size(1), max_tot, kp.size(3)), dtype=kp.dtype, device=device)
            vb = torch.empty_like(kb)
            kb[:, :, :max_lp, :] = kp
            vb[:, :, :max_lp, :] = vp
            pre_bufs.append((kb, vb))
        x0 = model.pre_core_norm(x) if model.pre_core_norm is not None else x

        scales = [l.precompute_scales(x0.dtype) for l in model.rec_layers]
        h1, kvs_pre = model._first_pass_and_build_kvs(x0, None, scales)
        rec_bufs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for ke_p, ve_p in kvs_pre:
            kb = torch.empty((B, ke_p.size(1), max_tot, ke_p.size(3)), dtype=ke_p.dtype, device=device)
            vb = torch.empty_like(kb)
            kb[:, :, :max_lp, :] = ke_p
            vb[:, :, :max_lp, :] = ve_p
            rec_bufs.append((kb, vb))

        # Capture exact O(W) Bank-2 live caches per loop step s=0..T-2 and layer idx
        b2_k_all: list[list[torch.Tensor | None]] = []
        b2_v_all: list[list[torch.Tensor | None]] = []
        b2_pos_all: list[list[torch.Tensor | None]] = []
        b2_val_all: list[list[torch.Tensor | None]] = []

        cur = h1
        core_states_pre: list[torch.Tensor] = [h1] if use_adaptive else []
        init_w = min(max_lp, w_cap)
        for _step_i in range(n_extra):
            if model.kv_mode == "frozen_kv":
                cur = model._step_rec(cur, x0, kvs_pre, scales, orig_pos=None)
                if use_adaptive:
                    core_states_pre.append(cur)
                b2_k_all.append([None] * len(model.rec_layers))
                b2_v_all.append([None] * len(model.rec_layers))
                b2_pos_all.append([None] * len(model.rec_layers))
                b2_val_all.append([None] * len(model.rec_layers))
                continue

            r0 = _rms_val_f32(x0).detach()
            u = _rms_norm_f32(cur)
            if model.wh_param == "free":
                cur = x0 + r0 * model.core_wh(u)
            else:
                cur = x0 + r0 * F.linear(u, model.effective_wh_matrix().to(u.dtype))

            s_bk: list[torch.Tensor | None] = []
            s_bv: list[torch.Tensor | None] = []
            s_bp: list[torch.Tensor | None] = []
            s_bm: list[torch.Tensor | None] = []
            for idx, layer in enumerate(model.rec_layers):
                zn = layer.norm_attn(cur)
                k_raw, v_raw = layer.wkv(zn).chunk(2, dim=-1)
                kl = layer.k_norm(_split_heads(k_raw, layer.n_kv_heads))
                vl = _split_heads(v_raw, layer.n_kv_heads)
                if layer.core_pos_enc != "nope":
                    kl = _apply_rope_nobreak(kl, pos_ar, layer.rope_frequencies)
                # Extract each sample's exact last `min(L_b, init_w)` live (K, V) tokens ending at L_b - 1
                bk = torch.zeros((B, kl.size(1), init_w, kl.size(3)), dtype=kl.dtype, device=device)
                bv = torch.zeros_like(bk)
                bp = torch.zeros((B, init_w), dtype=torch.int64, device=device)
                bm = torch.zeros((B, init_w), dtype=torch.bool, device=device)
                for bi, lb in enumerate(lens):
                    take = min(lb, init_w)
                    if take > 0:
                        bk[bi, :, init_w - take :, :] = kl[bi, :, lb - take : lb, :]
                        bv[bi, :, init_w - take :, :] = vl[bi, :, lb - take : lb, :]
                        bp[bi, init_w - take :] = torch.arange(lb - take, lb, dtype=torch.int64, device=device)
                        bm[bi, init_w - take :] = True
                s_bk.append(bk)
                s_bv.append(bv)
                s_bp.append(bp)
                s_bm.append(bm)
                cur = model._dual_bank_step_layer_dense(layer, idx, cur, kvs_pre[idx], scales[idx])
            if use_adaptive:
                core_states_pre.append(cur)
            b2_k_all.append(s_bk)
            b2_v_all.append(s_bv)
            b2_pos_all.append(s_bp)
            b2_val_all.append(s_bm)

        # Coda prefill (single depth for fixed-T, or per-depth 1..T for adaptive halting)
        row_idx = torch.arange(B, device=device)
        last_pos = torch.tensor([lb - 1 for lb in lens], dtype=torch.long, device=device)
        coda_targets = core_states_pre if use_adaptive else [cur]
        coda_bufs_list: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        lg0_list: list[torch.Tensor] = []
        for h_t in coda_targets:
            h_coda = h_t.to(x0.dtype)
            cb_t: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer in model.coda:
                h_coda, (kc, vc) = layer(h_coda)
                kb = torch.empty((B, kc.size(1), max_tot, kc.size(3)), dtype=kc.dtype, device=device)
                vb = torch.empty_like(kb)
                kb[:, :, :max_lp, :] = kc
                vb[:, :, :max_lp, :] = vc
                cb_t.append((kb, vb))
            coda_bufs_list.append(cb_t)
            z_out = model.out_norm(h_coda)
            lg0_list.append(F.linear(z_out[row_idx, last_pos], model.lm_head.weight).float())

        if use_adaptive:
            lg0 = _select_adaptive_1tok_logits(lg0_list, adaptive_kl_tau, adaptive_ent_t1, adapt_tracker)
        else:
            lg0 = lg0_list[0]

    results = [""] * B
    gen_ids: list[list[int]] = [[] for _ in range(B)]

    st: dict[str, Any] = {
        "active": list(range(B)),
        "cur_pos": list(lens),
        "conv_c": conv_c,
        "valid_kv": valid_kv,
        "key_pos": key_pos,
        "pre_bufs": pre_bufs,
        "rec_bufs": rec_bufs,
        "coda_bufs_list": coda_bufs_list,
        "b2_k": b2_k_all,
        "b2_v": b2_v_all,
        "b2_pos": b2_pos_all,
        "b2_val": b2_val_all,
    }

    def _consume_and_compact(toks: list[int]) -> list[int] | None:
        keep: list[int] = []
        nxt_list: list[int] = []
        for bi, orig_b in enumerate(st["active"]):
            nt = int(toks[bi])
            gen_ids[orig_b].append(nt)
            txt = tok_decode(gen_ids[orig_b])
            hit = any(u in txt for u in untils_b[orig_b])
            if hit or len(gen_ids[orig_b]) >= mts[orig_b]:
                for u in untils_b[orig_b]:
                    if u in txt:
                        txt = txt.split(u)[0]
                results[orig_b] = txt
            else:
                keep.append(bi)
                nxt_list.append(nt)
        if not keep:
            st["active"] = []
            return None
        if len(keep) < len(st["active"]):
            kt = torch.tensor(keep, dtype=torch.long, device=device)
            st["active"] = [st["active"][k] for k in keep]
            st["cur_pos"] = [st["cur_pos"][k] for k in keep]
            if st["conv_c"] is not None:
                st["conv_c"] = st["conv_c"].index_select(0, kt)
            st["valid_kv"] = st["valid_kv"].index_select(0, kt)
            st["key_pos"] = st["key_pos"].index_select(0, kt)
            for key in ("pre_bufs", "rec_bufs"):
                st[key] = [(kb.index_select(0, kt), vb.index_select(0, kt)) for kb, vb in st[key]]
            st["coda_bufs_list"] = [
                [(kb.index_select(0, kt), vb.index_select(0, kt)) for kb, vb in cb_t]
                for cb_t in st["coda_bufs_list"]
            ]
            for s in range(n_extra):
                st["b2_k"][s] = [None if t is None else t.index_select(0, kt) for t in st["b2_k"][s]]
                st["b2_v"][s] = [None if t is None else t.index_select(0, kt) for t in st["b2_v"][s]]
                st["b2_pos"][s] = [None if t is None else t.index_select(0, kt) for t in st["b2_pos"][s]]
                st["b2_val"][s] = [None if t is None else t.index_select(0, kt) for t in st["b2_val"][s]]
        return nxt_list

    step_toks = _consume_and_compact(lg0.argmax(dim=-1).tolist())
    col_idx = max_lp

    while step_toks is not None and col_idx < max_tot:
        inp = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
        pos_t = torch.tensor(st["cur_pos"], dtype=torch.int64, device=device).unsqueeze(1)
        st["valid_kv"][:, col_idx] = True
        st["key_pos"][:, col_idx] = pos_t.squeeze(1)

        with amp_ctx:
            emb = model.tok_emb(inp)
            if model.short_conv is not None:
                x, st["conv_c"] = model.short_conv(emb, st["conv_c"])
            else:
                x = emb
            for idx, layer in enumerate(model.prelude):
                kb, vb = st["pre_bufs"][idx]
                x = _std_layer_step_1tok(layer, x, pos_t, kb, vb, col_idx, st["valid_kv"], st["key_pos"])
            x0_new = model.pre_core_norm(x) if model.pre_core_norm is not None else x

            scales = [l.precompute_scales(x0_new.dtype) for l in model.rec_layers]
            h_cur = x0_new
            for idx, layer in enumerate(model.rec_layers):
                kb, vb = st["rec_bufs"][idx]
                h_cur = _fern_core_pass1_1tok(layer, h_cur, pos_t, scales[idx], kb, vb, col_idx, st["valid_kv"], st["key_pos"])
            if model.step_out_norm is not None:
                h_cur = model.step_out_norm(h_cur)

            step_states: list[torch.Tensor] = [h_cur] if use_adaptive else []
            for s in range(n_extra):
                if model.kv_mode == "frozen_kv":
                    h_cur = model._compose_core_entry(h_cur.to(x0_new.dtype), x0_new)
                else:
                    r0 = _rms_val_f32(x0_new).detach()
                    u = _rms_norm_f32(h_cur)
                    if model.wh_param == "free":
                        h_cur = x0_new + r0 * model.core_wh(u)
                    else:
                        h_cur = x0_new + r0 * F.linear(u, model.effective_wh_matrix().to(u.dtype))
                for idx, layer in enumerate(model.rec_layers):
                    kb, vb = st["rec_bufs"][idx]
                    h_cur, nbk, nbv, nbp, nbm = _fern_dualbank_layer_1tok(
                        model, layer, h_cur, pos_t, scales[idx], kb, vb, col_idx,
                        st["valid_kv"], st["key_pos"],
                        st["b2_k"][s][idx], st["b2_v"][s][idx], st["b2_pos"][s][idx], st["b2_val"][s][idx],
                    )
                    st["b2_k"][s][idx] = nbk
                    st["b2_v"][s][idx] = nbv
                    st["b2_pos"][s][idx] = nbp
                    st["b2_val"][s][idx] = nbm
                if model.step_out_norm is not None:
                    h_cur = model.step_out_norm(h_cur)
                if use_adaptive:
                    step_states.append(h_cur)

            coda_inputs = step_states if use_adaptive else [h_cur]
            lg_step_list: list[torch.Tensor] = []
            for ti, h_t in enumerate(coda_inputs):
                h_coda = h_t.to(x0_new.dtype)
                cb_t = st["coda_bufs_list"][ti]
                for idx, layer in enumerate(model.coda):
                    kb, vb = cb_t[idx]
                    h_coda = _std_layer_step_1tok(layer, h_coda, pos_t, kb, vb, col_idx, st["valid_kv"], st["key_pos"])
                z_out = model.out_norm(h_coda[:, 0])
                lg_step_list.append(F.linear(z_out, model.lm_head.weight).float())

            if use_adaptive:
                lg = _select_adaptive_1tok_logits(lg_step_list, adaptive_kl_tau, adaptive_ent_t1, adapt_tracker)
            else:
                lg = lg_step_list[0]

        st["cur_pos"] = [p + 1 for p in st["cur_pos"]]
        col_idx += 1
        step_toks = _consume_and_compact(lg.argmax(dim=-1).tolist())

    return results


@torch.no_grad()
def generate_until_kv_cached(
    model: torch.nn.Module,
    is_dense: bool,
    think_steps: int,
    items: list[tuple[list[int], list[str], int]],
    tok_decode: Any,
    eot_id: int,
    max_len: int,
    device: torch.device,
    batch_size: int = 32,
    max_batch_tokens: int = 16384,
    use_adaptive: bool = False,
    adaptive_kl_tau: float = 0.0,
    adaptive_ent_t1: float = 0.0,
    adapt_tracker: dict[str, Any] | None = None,
) -> list[str]:
    """Exact length-sorted batched KV-cached greedy decoding for DenseMatchedLM & FERNv5DualBankLM."""
    n = len(items)
    if n == 0:
        return []
    results = [""] * n

    norm_items: list[tuple[list[int], list[str], int]] = []
    for p_ids, untils, mt in items:
        mt_c = max(1, min(int(mt), max_len - 1))
        p_c = p_ids[-(max_len - mt_c) :] if p_ids else [eot_id]
        if not p_c:
            p_c = [eot_id]
        u_clean = [u for u in untils if isinstance(u, str) and len(u) > 0]
        norm_items.append((p_c, u_clean, mt_c))

    order = sorted(range(n), key=lambda i: len(norm_items[i][0]))
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    ptr = 0
    while ptr < n:
        batch_idx: list[int] = []
        max_tot = 0
        while ptr < n and len(batch_idx) < max(1, batch_size):
            cand = order[ptr]
            cand_tot = len(norm_items[cand][0]) + norm_items[cand][2]
            new_max = max(max_tot, cand_tot)
            if batch_idx and (len(batch_idx) + 1) * new_max > max_batch_tokens:
                break
            batch_idx.append(cand)
            max_tot = new_max
            ptr += 1

        b_items = [norm_items[i] for i in batch_idx]
        if is_dense:
            assert isinstance(model, DenseMatchedLM)
            b_res = _dense_decode_batch(model, b_items, tok_decode, eot_id, device, amp_ctx)
        else:
            assert isinstance(model, FERNv5DualBankLM)
            b_res = _fern_decode_batch(
                model, think_steps, b_items, tok_decode, eot_id, device, amp_ctx,
                use_adaptive=use_adaptive,
                adaptive_kl_tau=adaptive_kl_tau,
                adaptive_ent_t1=adaptive_ent_t1,
                adapt_tracker=adapt_tracker,
            )
        for orig_i, txt in zip(batch_idx, b_res):
            results[orig_i] = txt

    return results
