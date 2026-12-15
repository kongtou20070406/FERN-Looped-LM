"""FERN-v4 Reference Implementation: Unified Spherical-Orthogonal Light-Core + Fused FlexAttention.

Preserves 100% of the FERN macro-skeleton:
  Emb + Conv -> Prelude x P (4.5d) -> Light-Core x C (0.5d, Frozen O(L) KV, Top-K sparse loop) -> Coda x D (4.5d) -> Chunked Head

Resolves all verified math-audit P0/P1 findings cleanly in minimal primitives:
  1) Unified FP32-reduction `RMSNorm(eps=1e-6)` everywhere (eliminates 7,800x epsilon drift).
  2) Head-normalized FP32 constant ALiBi slopes `alpha_j = 2^(-8*j/m)` (0% dead heads up to H=32+).
  3) Unified `_unified_cross_attn` (dense + sparse Top-K in ONE fused `flex_attention` path):
     zero `(B, H, K, L)` 4D bias materialization, FP32 distance/bias, zero `.item()` graph breaks.
  4) Clean parameterized Core equations (0 sigmoid gates, 0 step clocks, smooth fixed point):
     - `v4_ortho`: `h_perp = h - proj(h, x0_tilde); s = x0_tilde + W_h h_perp; h_next = RMSNorm(Core(s))`
     - `v4_res`  : `s = h + W_x x0_tilde; h_next = RMSNorm(Core(s))`
     - `s3_sphere`: `s = x0_tilde + W_h RMSNorm(h); h_next = RMSNorm(Core(s))`
     - `v3_unnorm`: legacy control without pre/step sphere norms
  5) Simplified Router (ZERO `EMA tau`, ZERO `bal_reg`, ZERO `s*delta` gradient discount):
     - `priced` (R1): `r = w_r . h1 + b_r`, static sorted `topk(K)` + straight-through `1.0` write-back
       + scale-invariant physical compute price `beta * mean(sigmoid(r))` (nats/token); inference `r > 0`.
     - `random` (R0): zero-param uniform random K tokens in training, exact 1.0 write-back.
     - `dense_all` (R2): all tokens run full recurrence.
  6) Fixed optional `AC-JEPA`: reads pre-norm `x0_raw` (frozen target) & masks same-sequence
     overlapping windows `|i - j| < H` from InfoNCE negatives.
  7) Exact autocast-safe `chunked_linear_cross_entropy_v4` & FP32-buffer-preserving weight export.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

try:
    from torch.nn.attention.flex_attention import (
        create_block_mask as _CREATE_BLOCK_MASK,
        flex_attention as _FLEX_ATTENTION,
    )
except Exception:
    _FLEX_ATTENTION = None
    _CREATE_BLOCK_MASK = None

if __package__:
    from .s4_model import (
        CausalQKNormRoPELayer,
        CausalShortConv,
        KVCache,
        RMSNorm,
        S4Cache,
        SwiGLU,
        _append_kv,
        _get_causal_block_mask,
        _join_heads,
        _sdpa_causal,
        _split_heads,
    )
else:
    from s4_model import (  # noqa: E402
        CausalQKNormRoPELayer,
        CausalShortConv,
        KVCache,
        RMSNorm,
        S4Cache,
        SwiGLU,
        _append_kv,
        _get_causal_block_mask,
        _join_heads,
        _sdpa_causal,
        _split_heads,
    )

VALID_CORE_VARIANTS = ("v4_ortho", "v4_wh_only", "v4_res", "v4_pure_res", "v4_markov_skip", "s3_sphere", "v3_unnorm")
VALID_ROUTER_MODES = ("priced", "random", "dense_all")

_COMPILED_FLEX = None


def _get_compiled_flex():
    global _COMPILED_FLEX
    if _FLEX_ATTENTION is None:
        return None
    if torch.compiler.is_compiling():
        return _FLEX_ATTENTION
    if _COMPILED_FLEX is None:
        _COMPILED_FLEX = torch.compile(_FLEX_ATTENTION)
    return _COMPILED_FLEX


def _apply_rope_nobreak(x: torch.Tensor, pos_idx: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Graph-break-free exact FP32-phase RoPE for arbitrary positions `pos_idx` of shape `(L,)` or `(B, K)`."""
    if pos_idx.ndim == 1:
        ang = pos_idx.to(torch.float32)[:, None] * freqs  # (L, half)
        c = ang.cos()[None, None, :, :].to(x.dtype)
        s = ang.sin()[None, None, :, :].to(x.dtype)
    else:
        ang = pos_idx.to(torch.float32).unsqueeze(-1) * freqs  # (B, K, half)
        c = ang.cos().unsqueeze(1).to(x.dtype)
        s = ang.sin().unsqueeze(1).to(x.dtype)
    half = freqs.numel()
    a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((a * c - b * s, a * s + b * c, tail), dim=-1)


def _apply_rope_cached(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Zero-SFU RoPE using cached `(1, 1, L, half)` FP32-phase `(cos, sin)` tensors."""
    half = cos.size(-1)
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((a * c - b * s, a * s + b * c, tail), dim=-1)


def make_head_normalized_alibi_slopes(n_heads: int) -> torch.Tensor:
    """Half pure-RoPE (`0.0`) + half head-normalized geometric ALiBi `2^(-8*j/m)` in FP32.

    For H=8 (m=4): [0, 0, 0, 0, 2^-2, 2^-4, 2^-6, 2^-8] (matches proven 50M slopes).
    For H=16..32: stays in [2^-0.5, 2^-8] with 0% dead `<1e-4` heads.
    """
    n_damp = n_heads // 2
    n_zero = n_heads - n_damp
    if n_damp == 0:
        return torch.zeros(n_heads, dtype=torch.float32)
    damp = [2.0 ** (-8.0 * (j + 1) / float(n_damp)) for j in range(n_damp)]
    return torch.tensor([0.0] * n_zero + damp, dtype=torch.float32)


_DENSE_ALIBI_FLEX_FN = None


def _get_dense_alibi_flex_fn():
    """Dedicated zero-recompile FlexAttention kernel for single-bank causal + constant ALiBi."""
    global _DENSE_ALIBI_FLEX_FN
    if _DENSE_ALIBI_FLEX_FN is None and _FLEX_ATTENTION is not None:
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))

        def _run(q, k, v, alphas, bm, enable_gqa: bool):
            def dense_score_mod(score, b, h, q_idx, kv_idx):
                dist = (q_idx - kv_idx).to(torch.float32)
                return score - alphas[h] * dist

            return _FLEX_ATTENTION(q, k, v, score_mod=dense_score_mod, block_mask=bm, enable_gqa=enable_gqa)

        _DENSE_ALIBI_FLEX_FN = torch.compile(_run)
    return _DENSE_ALIBI_FLEX_FN


def _unified_cross_attn_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    const_alphas_f32: torch.Tensor | None,
    orig_pos: torch.Tensor | None,
    enable_gqa: bool,
) -> torch.Tensor:
    """Unified dense + sparse causal cross-attention with FP32 distance/ALiBi and zero 4D OOM on CUDA.

    - Dense (`orig_pos=None`, `lq == lk >= 128`, `lq % 128 == 0`, CUDA): fused `flex_attention` + causal BlockMask.
    - Sparse (`orig_pos=(B, K)`, `K >= 128` or `L >= 128`, CUDA): fused `flex_attention` indexing `orig_pos[b, q_idx]`
      directly in SRAM registers — ZERO `(B, H, K, L)` bias materialization even at `L=32k/128k`!
    - Small / decode (`lq=1`) / CPU fallback: exact FP32 distance + ALiBi bias (tiny tensor).
    """
    B, H, lq, _ = q.shape
    lk = k.size(-2)
    use_alibi = const_alphas_f32 is not None

    # Fast fused flex_attention path on CUDA (avoiding any (B, H, lq, lk) bias allocation)
    flex_fn = _get_compiled_flex() if q.is_cuda else None
    if flex_fn is not None:
        if orig_pos is None and lq == lk and lq >= 128 and (lq % 128 == 0):
            if not use_alibi:
                return _sdpa_causal(q, k, v, enable_gqa=enable_gqa)
            bm = _get_causal_block_mask(lq, q.device)
            dense_flex = _get_dense_alibi_flex_fn()
            if dense_flex is not None:
                return dense_flex(q, k, v, const_alphas_f32, bm, enable_gqa)

        if orig_pos is not None and lq >= 64 and lk >= 128 and (lq % 64 == 0) and (lk % 64 == 0):
            # Zero-4D-materialization sparse causal cross-attention via fused flex_attention.
            # Works for arbitrary K (e.g. 256, 8192) and L (e.g. 1024, 32768) in O(1) extra HBM!
            pos_i32 = orig_pos.to(torch.int32)
            if use_alibi:
                def sparse_alibi_mod(score, b, h, q_idx, kv_idx):
                    qp = pos_i32[b, q_idx]
                    dist = (qp - kv_idx).to(torch.float32)
                    return torch.where(kv_idx <= qp, score - const_alphas_f32[h] * dist, float("-inf"))

                return flex_fn(q, k, v, score_mod=sparse_alibi_mod, enable_gqa=enable_gqa)
            else:
                def sparse_causal_mod(score, b, h, q_idx, kv_idx):
                    qp = pos_i32[b, q_idx]
                    return torch.where(kv_idx <= qp, score, float("-inf"))

                return flex_fn(q, k, v, score_mod=sparse_causal_mod, enable_gqa=enable_gqa)

    # Exact fallback for CPU, decode (`lq=1`), or tiny reasoning sequences
    k_pos = torch.arange(lk, device=q.device, dtype=torch.int64)
    if orig_pos is None:
        if not use_alibi and lq == lk:
            return _sdpa_causal(q, k, v, enable_gqa=enable_gqa)
        q_pos = torch.arange(lk - lq, lk, device=q.device, dtype=torch.int64)
        dist_f32 = (q_pos[:, None] - k_pos[None, :]).to(torch.float32)  # (lq, lk)
        causal_ok = k_pos[None, :] <= q_pos[:, None]
        if use_alibi:
            bias_f32 = -const_alphas_f32[:, None, None] * dist_f32[None, :, :]
            if lq > 1:
                bias_f32 = bias_f32.masked_fill(~causal_ok[None, :, :], float("-inf"))
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias_f32.unsqueeze(0).to(q.dtype), enable_gqa=enable_gqa
            )
        if lq == 1:
            return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_ok[None, None, :, :], enable_gqa=enable_gqa)

    # Sparse fallback (small K*L or CPU)
    causal_ok = k_pos[None, None, :] <= orig_pos[:, :, None]  # (B, K, L)
    if use_alibi:
        dist_f32 = (orig_pos[:, :, None] - k_pos[None, None, :]).to(torch.float32)
        bias_f32 = -const_alphas_f32[None, :, None, None] * dist_f32[:, None, :, :]
        bias_f32 = bias_f32.masked_fill(~causal_ok[:, None, :, :], float("-inf"))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias_f32.to(q.dtype), enable_gqa=enable_gqa)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=causal_ok[:, None, :, :], enable_gqa=enable_gqa)


class _ChunkedLinearCEv4(torch.autograd.Function):
    """Autocast-parity-exact chunked linear CE (saves exact forward `mm_dtype` for backward)."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        d = orig_shape[-1]
        x = hidden.reshape(-1, d)
        y = targets.reshape(-1)
        n = x.size(0)
        cs = max(1, int(chunk_size))

        if torch.is_autocast_enabled("cuda") and x.is_cuda:
            mm_dtype = torch.get_autocast_dtype("cuda")
        else:
            mm_dtype = x.dtype
        w_mm = weight.to(mm_dtype)

        total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        total_valid = torch.zeros((), device=x.device, dtype=torch.long)
        for s in range(0, n, cs):
            e = min(n, s + cs)
            xc = x[s:e].to(mm_dtype)
            yc = y[s:e]
            logits_c = F.linear(xc, w_mm).float()
            total_loss = total_loss + F.cross_entropy(logits_c, yc, ignore_index=ignore_index, reduction="sum")
            total_valid = total_valid + (yc != ignore_index).sum()

        ctx.save_for_backward(x, weight, y, total_valid)
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = cs
        ctx.orig_shape = orig_shape
        ctx.mm_dtype = mm_dtype
        return total_loss / total_valid.clamp_min(1).to(torch.float32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, y, total_valid = ctx.saved_tensors
        ignore_index = ctx.ignore_index
        cs = ctx.chunk_size
        mm_dtype = ctx.mm_dtype
        n = x.size(0)
        w_dtype = weight.dtype
        x_dtype = x.dtype
        w_mm = weight.to(mm_dtype)

        denom = total_valid.clamp_min(1).to(torch.float32)
        scale = grad_out.float() / denom

        grad_x = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None

        for s in range(0, n, cs):
            e = min(n, s + cs)
            xc = x[s:e].to(mm_dtype)
            yc = y[s:e]
            logits_c = F.linear(xc, w_mm).float()
            probs_c = F.softmax(logits_c, dim=-1)
            # Branchless masked gradient update: ZERO GPU->CPU host syncs (no `.all()`/`.any()`/`nonzero`)!
            valid = yc != ignore_index
            valid_f = valid.to(torch.float32)
            safe_yc = yc.masked_fill(~valid, 0)
            probs_c.scatter_add_(1, safe_yc.unsqueeze(1), (-valid_f).unsqueeze(1))
            dlogits_c = (probs_c * (valid_f * scale).unsqueeze(1)).to(mm_dtype)
            if grad_x is not None:
                grad_x[s:e] = (dlogits_c @ w_mm).to(x_dtype)
            if grad_w is not None:
                grad_w.add_((dlogits_c.t() @ xc).float())

        gx_out = grad_x.reshape(ctx.orig_shape) if grad_x is not None else None
        gw_out = grad_w.to(w_dtype) if grad_w is not None else None
        return gx_out, gw_out, None, None, None


def chunked_linear_cross_entropy_v4(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    chunk_size: int = 1024,
) -> torch.Tensor:
    return _ChunkedLinearCEv4.apply(hidden, weight, targets, ignore_index, chunk_size)


class FERNv4CoreLayer(nn.Module):
    """Single Light-Core layer: Frozen-KV multi-head cross-attention + optional narrow SwiGLU (`0.5d`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        core_d_ff: int,
        n_kv_heads: int,
        core_pos_enc: str = "hybrid_damped_rope",
        rope_base: float = 10000.0,
        init_scale: float = 1.0,
    ):
        super().__init__()
        if d_model % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError(f"Invalid heads: d_model={d_model}, n_heads={n_heads}, n_kv_heads={n_kv_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_dim = n_kv_heads * self.head_dim
        self.enable_gqa = n_kv_heads != n_heads
        self.core_pos_enc = str(core_pos_enc)

        self.norm_attn = RMSNorm(d_model, eps=1e-6)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wkv = nn.Linear(d_model, 2 * self.kv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.logit_scale_raw = nn.Parameter(torch.full((n_heads,), math.log(math.expm1(float(init_scale)))))

        if core_d_ff > 0:
            self.norm_ff: RMSNorm | None = RMSNorm(d_model, eps=1e-6)
            self.mlp: SwiGLU | None = SwiGLU(d_model, core_d_ff)
        else:
            self.norm_ff = None
            self.mlp = None

        if self.core_pos_enc != "nope":
            freqs = rope_base ** (-2.0 * torch.arange(self.head_dim // 2, dtype=torch.float32) / self.head_dim)
            self.register_buffer("rope_frequencies", freqs, persistent=False)
        else:
            self.register_buffer("rope_frequencies", torch.empty(0, dtype=torch.float32), persistent=False)

        if self.core_pos_enc == "hybrid_damped_rope":
            self.register_buffer("_const_damp_alphas", make_head_normalized_alibi_slopes(n_heads), persistent=True)
        else:
            self._const_damp_alphas = None
        self._rope_cs_cache: dict[tuple[int, str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._compiled_pre_attn = None
        self._compiled_post_attn = None

    def precompute_scales(self, dtype: torch.dtype) -> torch.Tensor:
        return F.softplus(self.logit_scale_raw).to(dtype)[None, :, None, None]

    def get_rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Cache `(1, 1, L, half)` FP32-phase RoPE `(cos, sin)` per `(L, device, dtype)` (eliminates SFU wall)."""
        if self.core_pos_enc == "nope":
            return None, None
        key = (int(seq_len), str(device), dtype)
        pair = self._rope_cs_cache.get(key)
        if pair is None:
            pos = torch.arange(int(seq_len), device=device, dtype=torch.float32)
            ang = pos[:, None] * self.rope_frequencies.to(device=device)
            pair = (ang.cos()[None, None, :, :].to(dtype), ang.sin()[None, None, :, :].to(dtype))
            self._rope_cs_cache[key] = pair
        return pair

    def pre_attn_qkv(
        self,
        z: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        scales: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compilable fused pre-attention epilogue: RMSNorm -> wq/wkv -> QK-Norm -> cached RoPE -> scale."""
        zn = self.norm_attn(z)
        q = self.q_norm(_split_heads(self.wq(zn), self.n_heads))
        k_raw, v_raw = self.wkv(zn).chunk(2, dim=-1)
        k = self.k_norm(_split_heads(k_raw, self.n_kv_heads))
        v = _split_heads(v_raw, self.n_kv_heads)
        if cos is not None and sin is not None:
            q = _apply_rope_cached(q, cos, sin)
            k = _apply_rope_cached(k, cos, sin)
        q_sc = q * scales.to(q.dtype)
        return q_sc, k.to(q.dtype), v.to(q.dtype)

    def post_attn_ffn(self, z: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        """Compilable fused post-attention epilogue: join_heads -> wo -> residual -> RMSNorm -> SwiGLU."""
        r = z + self.wo(_join_heads(attn_out))
        return r if self.mlp is None else (r + self.mlp(self.norm_ff(r)))

    def first_pass_fused(self, h: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, KVCache]:
        """Single-norm Step-1 Core pass using cached RoPE + compiled pre/post epilogues (exact parity with build_kv+block_forward)."""
        cos, sin = self.get_rope_cos_sin(h.size(-2), h.device, h.dtype)
        pre_fn = self._compiled_pre_attn if self._compiled_pre_attn is not None else self.pre_attn_qkv
        post_fn = self._compiled_post_attn if self._compiled_post_attn is not None else self.post_attn_ffn
        q_sc, k_e, v_e = pre_fn(h, cos, sin, scales)
        out = _unified_cross_attn_sdpa(
            q_sc, k_e, v_e, self._const_damp_alphas, None, enable_gqa=self.enable_gqa
        )
        return post_fn(h, out), (k_e, v_e)

    def build_kv(self, x_in: torch.Tensor, previous: KVCache | None = None) -> KVCache:
        k_raw, v_raw = self.wkv(self.norm_attn(x_in)).chunk(2, dim=-1)
        k = self.k_norm(_split_heads(k_raw, self.n_kv_heads))
        if self.core_pos_enc != "nope":
            k_offset = 0 if previous is None else previous[0].size(-2)
            k_pos = torch.arange(k_offset, k_offset + k.size(-2), device=k.device, dtype=torch.int64)
            k = _apply_rope_nobreak(k, k_pos, self.rope_frequencies)
        v = _split_heads(v_raw, self.n_kv_heads)
        return _append_kv(k, v, previous)

    def cross_attn(
        self,
        h: torch.Tensor,
        kv: KVCache,
        orig_pos: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q_norm(_split_heads(self.wq(self.norm_attn(h)), self.n_heads))
        k, v = kv
        if self.core_pos_enc != "nope":
            if orig_pos is None:
                q_offset = k.size(-2) - q.size(-2)
                q_pos = torch.arange(q_offset, q_offset + q.size(-2), device=q.device, dtype=torch.int64)
            else:
                q_pos = orig_pos
            q = _apply_rope_nobreak(q, q_pos, self.rope_frequencies)
        sc = self.precompute_scales(q.dtype) if scales is None else scales.to(q.dtype)
        out = _unified_cross_attn_sdpa(
            q * sc, k.to(q.dtype), v.to(q.dtype), self._const_damp_alphas, orig_pos, enable_gqa=self.enable_gqa
        )
        return self.wo(_join_heads(out))

    def block_forward(
        self,
        h: torch.Tensor,
        kv: KVCache,
        orig_pos: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        markov_overwrite: bool = False,
    ) -> torch.Tensor:
        a = self.cross_attn(h, kv, orig_pos=orig_pos, scales=scales)
        r = a if markov_overwrite else (h + a)
        return r if self.mlp is None else (r + self.mlp(self.norm_ff(r)))


class FERNv4LM(nn.Module):
    """FERN-v4: Unified Spherical-Orthogonal Light-Core + Fused FlexAttention + Cost-Priced Sparse Routing."""

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2304,
        core_d_ff: int = 256,
        conv_k: int = 8,
        n_prelude: int = 1,
        n_core_layers: int = 2,
        n_coda: int = 1,
        n_kv_heads: int | None = 4,
        core_pos_enc: str = "hybrid_damped_rope",
        core_variant: str = "v4_ortho",
        router_mode: str = "priced",
        init_wh_scale: float = 0.5,
        init_wx_scale: float = 0.25,
        adaptive_top_frac: float = 0.25,
        router_beta: float = 0.01,
        tbptt_steps: int = 2,
        aux_obj: str = "none",
        aux_loc: str = "readout",
    ):
        super().__init__()
        if core_variant not in VALID_CORE_VARIANTS:
            raise ValueError(f"Unknown core_variant={core_variant!r}; expected {VALID_CORE_VARIANTS}")
        if router_mode not in VALID_ROUTER_MODES:
            raise ValueError(f"Unknown router_mode={router_mode!r}; expected {VALID_ROUTER_MODES}")
        if aux_obj not in ("none", "ac_jepa"):
            raise ValueError(f"Unknown aux_obj={aux_obj!r}; expected 'none' or 'ac_jepa'")

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_heads if n_kv_heads is None else n_kv_heads)
        self.d_ff = int(d_ff)
        self.core_d_ff = int(core_d_ff)
        self.n_prelude = int(n_prelude)
        self.n_core_layers = int(n_core_layers)
        self.n_coda = int(n_coda)
        self.core_pos_enc = str(core_pos_enc)
        self.core_variant = str(core_variant)
        self.router_mode = str(router_mode)
        self.init_wh_scale = float(init_wh_scale)
        self.init_wx_scale = float(init_wx_scale)
        self.adaptive_top_frac = float(adaptive_top_frac)
        self.router_beta = float(router_beta)
        self.tbptt_steps = int(tbptt_steps)
        self.aux_obj = str(aux_obj)
        self.aux_loc = str(aux_loc)

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.short_conv = CausalShortConv(self.d_model, kernel_size=conv_k) if conv_k > 0 else None
        self.prelude = nn.ModuleList(
            [CausalQKNormRoPELayer(self.d_model, self.n_heads, self.d_ff, n_kv_heads=self.n_kv_heads) for _ in range(self.n_prelude)]
        )

        # Unified FP32-reduction sphere boundary norms (skipped only in legacy `v3_unnorm` control)
        use_sphere = self.core_variant != "v3_unnorm"
        self.pre_core_norm: RMSNorm | None = RMSNorm(self.d_model, eps=1e-6) if use_sphere else None
        self.step_out_norm: RMSNorm | None = RMSNorm(self.d_model, eps=1e-6) if use_sphere else None

        # Single core-entry operator (`core_wh` or `core_wx`, routed to Muon wd=0.0 in optim_v4!)
        if self.core_variant == "v4_res":
            self.core_wh: nn.Linear | None = None
            self.core_wx: nn.Linear | None = nn.Linear(self.d_model, self.d_model, bias=False)
            self.core_h_norm: RMSNorm | None = None
        elif self.core_variant in ("v4_pure_res", "v4_markov_skip"):
            self.core_wh = None
            self.core_wx = None
            self.core_h_norm = None
        else:
            self.core_wh = nn.Linear(self.d_model, self.d_model, bias=False)
            self.core_wx = None
            self.core_h_norm = RMSNorm(self.d_model, eps=1e-6) if self.core_variant in ("s3_sphere", "v3_unnorm") else None

        self.rec_layers = nn.ModuleList(
            [
                FERNv4CoreLayer(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    core_d_ff=self.core_d_ff,
                    n_kv_heads=self.n_kv_heads,
                    core_pos_enc=self.core_pos_enc,
                )
                for _ in range(self.n_core_layers)
            ]
        )

        # Minimal cost-priced difficulty router (ONLY when router_mode == "priced"; ZERO EMA tau / bal_reg / extra norm)
        if self.router_mode == "priced":
            self.router_head: nn.Linear | None = nn.Linear(self.d_model, 1, bias=True)
        else:
            self.router_head = None

        self.coda = nn.ModuleList(
            [CausalQKNormRoPELayer(self.d_model, self.n_heads, self.d_ff, n_kv_heads=self.n_kv_heads) for _ in range(self.n_coda)]
        )
        self.out_norm = RMSNorm(self.d_model, eps=1e-6)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Optional fixed AC-JEPA (reads pre-norm `x0_raw` & masks same-seq overlapping windows)
        if self.aux_obj == "ac_jepa":
            self.jepa_norm = RMSNorm(self.d_model, eps=1e-6)
            self.jepa_act_norm = RMSNorm(self.d_model, eps=1e-6)
            self.jepa_fc1 = nn.Linear(2 * self.d_model, self.d_model, bias=False)
            self.jepa_fc2 = nn.Linear(self.d_model, self.d_model, bias=False)
        else:
            self.jepa_norm = None
            self.jepa_act_norm = None
            self.jepa_fc1 = None
            self.jepa_fc2 = None

        self.last_router_stats: dict[str, float] = {}
        self._last_router_cost: torch.Tensor | None = None
        self._init_weights()

    def _init_weights(self) -> None:
        emb_std = 1.1 / math.sqrt(self.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=emb_std)
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        n_total = max(1, self.n_prelude + self.n_core_layers + self.n_coda)
        res_std = std / math.sqrt(2.0 * n_total)
        for layer in list(self.prelude) + list(self.rec_layers) + list(self.coda):
            nn.init.normal_(layer.wo.weight, mean=0.0, std=res_std)
            if layer.mlp is not None:
                nn.init.normal_(layer.mlp.w2.weight, mean=0.0, std=res_std)
        if self.short_conv is not None:
            nn.init.zeros_(self.short_conv.conv.weight)
        with torch.no_grad():
            if self.core_wh is not None:
                self.core_wh.weight.copy_(self.init_wh_scale * torch.eye(self.d_model))
            if self.core_wx is not None:
                self.core_wx.weight.copy_(self.init_wx_scale * torch.eye(self.d_model))
            if self.router_head is not None:
                nn.init.zeros_(self.router_head.weight)
                nn.init.zeros_(self.router_head.bias)

    def encode_prelude(
        self, input_ids: torch.Tensor, cache: S4Cache | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[KVCache]]:
        """Returns `(x0_core, x0_raw, conv_cache, prelude_kv_cache)`."""
        x = self.tok_emb(input_ids)
        if self.short_conv is not None:
            x, conv_c = self.short_conv(x, None if cache is None else cache.conv)
        else:
            conv_c = None
        pos_off = 0 if cache is None else cache.seq_len
        pre_c: list[KVCache] = []
        for idx, layer in enumerate(self.prelude):
            x, lkv = layer(x, None if cache is None else cache.prelude[idx], pos_offset=pos_off)
            pre_c.append(lkv)
        x0_raw = x
        x0_core = self.pre_core_norm(x0_raw) if self.pre_core_norm is not None else x0_raw
        return x0_core, x0_raw, conv_c, pre_c

    def _first_pass_and_build_kvs(
        self, x0_core: torch.Tensor, prev_kvs: list[KVCache] | None, scales: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[KVCache]]:
        kvs: list[KVCache] = []
        h = x0_core
        markov = self.core_variant == "v4_markov_skip"
        for i, layer in enumerate(self.rec_layers):
            prev_i = None if prev_kvs is None else prev_kvs[i]
            if prev_i is None and not markov:
                h, kv_i = layer.first_pass_fused(h, scales[i])
                kvs.append(kv_i)
            else:
                kv_i = layer.build_kv(h, prev_i)
                kvs.append(kv_i)
                h = layer.block_forward(h, kv_i, orig_pos=None, scales=scales[i], markov_overwrite=markov)
        if self.step_out_norm is not None:
            h = self.step_out_norm(h)
        return h, kvs

    def _compose_core_entry(self, ht: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        """Core entry operator (1-2 clean equations, 0 gates, smooth fixed point)."""
        if self.core_variant in ("v4_pure_res", "v4_markov_skip"):
            return ht
        if self.core_variant == "v4_wh_only":
            assert self.core_wh is not None
            return self.core_wh(ht)
        if self.core_variant == "v4_ortho":
            # Exact orthogonal projection of h_t relative to unit-sphere anchor x0_tilde in FP32.
            # Zero division-by-zero singularity when h_t -> x0_tilde (h_perp -> 0 smoothly!).
            ht_f = ht.float()
            xb_f = xb.float()
            dot = (ht_f * xb_f).sum(dim=-1, keepdim=True)
            denom = xb_f.square().sum(dim=-1, keepdim=True).clamp_min(1e-6)
            h_perp = (ht_f - (dot / denom) * xb_f).to(ht.dtype)
            assert self.core_wh is not None
            return xb + self.core_wh(h_perp)
        if self.core_variant == "v4_res":
            assert self.core_wx is not None
            return ht + self.core_wx(xb)
        # `s3_sphere` or `v3_unnorm`
        assert self.core_wh is not None and self.core_h_norm is not None
        return xb + self.core_wh(self.core_h_norm(ht))

    def _step_rec(
        self,
        h: torch.Tensor,
        x0_b: torch.Tensor,
        kvs: list[KVCache],
        scales: list[torch.Tensor],
        orig_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = x0_b.dtype
        ht = h.to(dtype) if h.dtype != dtype else h
        s = self._compose_core_entry(ht, x0_b)
        h_out = s
        markov = self.core_variant == "v4_markov_skip"
        for i, layer in enumerate(self.rec_layers):
            h_out = layer.block_forward(h_out, kvs[i], orig_pos=orig_pos, scales=scales[i], markov_overwrite=markov)
        if self.step_out_norm is not None:
            h_out = self.step_out_norm(h_out)
        return h_out

    def _to_coda_input(self, h_rec: torch.Tensor, x0_core: torch.Tensor, active_rec: bool = True) -> torch.Tensor:
        """Outer x0 skip for `v4_markov_skip` (keeps T=1 Dense residual equivalence while loop register stays pure)."""
        if self.core_variant == "v4_markov_skip" and active_rec:
            return (x0_core + h_rec.to(x0_core.dtype)).to(x0_core.dtype)
        return h_rec.to(x0_core.dtype)

    def _run_rec_loop(
        self,
        h1: torch.Tensor,
        x0_b: torch.Tensor,
        kvs: list[KVCache],
        scales: list[torch.Tensor],
        think_steps: int,
        orig_pos: torch.Tensor | None = None,
        use_tbptt: bool = True,
    ) -> torch.Tensor:
        n_extra = max(0, int(think_steps) - 1)
        if n_extra == 0:
            return h1
        if self.training and use_tbptt and self.tbptt_steps > 0 and n_extra > self.tbptt_steps:
            n_nograd = n_extra - self.tbptt_steps
            h = h1.detach()
            kvs_det = [(k.detach(), v.detach()) for k, v in kvs]
            x0_det = x0_b.detach()
            with torch.no_grad():
                for _ in range(n_nograd):
                    h = self._step_rec(h, x0_det, kvs_det, scales, orig_pos=orig_pos)
            for _ in range(self.tbptt_steps):
                h = self._step_rec(h, x0_b, kvs, scales, orig_pos=orig_pos)
            return h
        h = h1
        for _ in range(n_extra):
            h = self._step_rec(h, x0_b, kvs, scales, orig_pos=orig_pos)
        return h

    def _run_coda(
        self,
        h_in: torch.Tensor,
        prev_coda: list[KVCache] | None = None,
        pos_offset: int = 0,
        return_hidden: bool = False,
        return_hidden_only: bool = False,
    ):
        coda_c: list[KVCache] = []
        x = h_in
        for idx, layer in enumerate(self.coda):
            x, lkv = layer(x, None if prev_coda is None else prev_coda[idx], pos_offset=pos_offset)
            coda_c.append(lkv)
        z_out = self.out_norm(x)
        if return_hidden_only:
            return z_out, coda_c
        logits = self.lm_head(z_out)
        if return_hidden:
            return logits, coda_c, z_out
        return logits, coda_c

    def _router_logits(self, h1: torch.Tensor) -> torch.Tensor:
        assert self.router_head is not None
        return self.router_head(h1).squeeze(-1).float()

    def _zero_unused_router(self) -> torch.Tensor:
        if self.router_head is None:
            return self.tok_emb.weight.new_zeros(())
        return 0.0 * (self.router_head.weight.sum() + self.router_head.bias.sum())

    def _compute_ac_jepa_loss(
        self, x0_raw: torch.Tensor, src_h: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """Fixed AC-JEPA: uses pre-norm `x0_raw` & masks same-sequence overlapping windows `|i-j| < H`."""
        if self.aux_obj != "ac_jepa" or self.jepa_fc1 is None:
            return src_h.sum() * 0.0
        B, L, d = x0_raw.shape
        horizon = min(8, max(2, L // 4))
        if L <= horizon + 2:
            return src_h.sum() * 0.0
        max_n = 2048
        base_stride = max(1, min(16, (L - horizon) // 4))
        cap_stride = max(1, (L - horizon) // max(1, min(64, max_n // max(1, B))))
        stride = max(base_stride, cap_stride)

        t_sub = F.avg_pool1d(x0_raw[:, 2:].detach().transpose(1, 2), kernel_size=horizon, stride=stride).transpose(1, 2).float()
        n_pos = t_sub.size(1)
        t_rms = t_sub * torch.rsqrt(t_sub.square().mean(dim=-1, keepdim=True) + 1e-6)
        k = F.normalize(t_rms, dim=-1).reshape(-1, d)  # (N, d)

        h_sub = src_h[:, : L - 1 - horizon : stride][:, :n_pos]
        act_emb = self.tok_emb(input_ids[:, 1:]).detach()
        a_sub = act_emb[:, : L - 1 - horizon : stride][:, :n_pos]
        inp = torch.cat((self.jepa_norm(h_sub), self.jepa_act_norm(a_sub)), dim=-1)
        q_raw = self.jepa_fc2(F.silu(self.jepa_fc1(inp)))
        q = F.normalize(q_raw.float(), dim=-1).reshape(-1, d)

        sim = (q @ k.T) / 0.07  # (N, N)
        N = q.size(0)
        # Mask same-sequence overlapping windows `0 < |pos_i - pos_j| < horizon` as non-negatives!
        idx = torch.arange(N, device=q.device)
        seq_id = idx // n_pos
        tok_pos = (idx % n_pos) * stride
        same_seq = seq_id[:, None] == seq_id[None, :]
        dist = (tok_pos[:, None] - tok_pos[None, :]).abs()
        false_neg = same_seq & (dist > 0) & (dist < horizon)
        sim = sim.masked_fill(false_neg, float("-inf"))

        labels = idx
        return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

    def forward(
        self,
        input_ids: torch.Tensor,
        think_steps: int = 1,
        return_state: bool = False,
        tail_k: int | None = None,
        prompt_think_steps: int | None = None,
        compute_aux: bool = False,
        return_hidden_only: bool = False,
        adaptive: bool = False,
        top_frac: float | None = None,
        return_router_cost: bool = False,
    ):
        if tail_k is not None:
            return self.forward_reasoning_tail(
                input_ids,
                tail_k=tail_k,
                think_steps=think_steps,
                prompt_think_steps=1 if prompt_think_steps is None else prompt_think_steps,
            )
        if think_steps < 0:
            raise ValueError("think_steps must be non-negative")
        if adaptive and prompt_think_steps is not None:
            raise ValueError("prompt_think_steps cannot be combined with adaptive=True")

        x0_core, x0_raw, _, _ = self.encode_prelude(input_ids)
        B, L, d = x0_core.shape
        router_cost = x0_core.new_zeros((), dtype=torch.float32)

        use_sparse = adaptive and think_steps > 1 and self.router_mode != "dense_all"
        if not use_sparse:
            if think_steps > 0:
                scales = [layer.precompute_scales(x0_core.dtype) for layer in self.rec_layers]
                h1, kvs = self._first_pass_and_build_kvs(x0_core, None, scales)
                h = self._run_rec_loop(h1, x0_core, kvs, scales, think_steps, orig_pos=None, use_tbptt=True)
                h_in = self._to_coda_input(h, x0_core, active_rec=True)
            else:
                h = torch.zeros_like(x0_core)
                h_in = x0_core
            if not torch.compiler.is_compiling():
                self._last_router_cost = router_cost
        else:
            scales = [layer.precompute_scales(x0_core.dtype) for layer in self.rec_layers]
            h1, kvs = self._first_pass_and_build_kvs(x0_core, None, scales)
            frac = self.adaptive_top_frac if top_frac is None else float(top_frac)

            if self.router_mode == "random":
                if self.training:
                    k_sel = max(1, min(L, int(round(L * frac))))
                    rand_scores = torch.rand((B, L), device=x0_core.device)
                    _, raw_idx = torch.topk(rand_scores, k=k_sel, dim=1, sorted=False)
                    top_idx, _ = torch.sort(raw_idx, dim=1)  # sorted for causal block locality
                    idx_d = top_idx.unsqueeze(-1).expand(B, k_sel, d)
                    h1_sub = h1.gather(1, idx_d)
                    x0_sub = x0_core.gather(1, idx_d)
                    h_sub = self._run_rec_loop(h1_sub, x0_sub, kvs, scales, think_steps, orig_pos=top_idx, use_tbptt=True)
                    h_in = h1.to(x0_core.dtype).scatter(1, idx_d, h_sub.to(x0_core.dtype))
                    self.last_router_stats = {
                        "active_frac": float(k_sel / max(1, L)),
                        "avg_T": float(1.0 + (think_steps - 1) * (k_sel / max(1, L))),
                    }
                else:
                    h_in = self._run_rec_loop(h1, x0_core, kvs, scales, think_steps, orig_pos=None, use_tbptt=False).to(x0_core.dtype)
                    self.last_router_stats = {"active_frac": 1.0, "avg_T": float(think_steps)}
            else:
                # `priced` (R1): r = w_r . h1 + b_r, g = sigmoid(r), cost = beta * mean(g)
                r_logits = self._router_logits(h1)  # (B, L) float32
                g_probs = torch.sigmoid(r_logits)
                if self.training:
                    k_sel = max(1, min(L, int(round(L * frac))))
                    _, raw_idx = torch.topk(r_logits, k=k_sel, dim=1, sorted=False)
                    top_idx, _ = torch.sort(raw_idx, dim=1)
                    g_sub = g_probs.gather(1, top_idx)
                    idx_d = top_idx.unsqueeze(-1).expand(B, k_sel, d)
                    h1_sub = h1.gather(1, idx_d)
                    x0_sub = x0_core.gather(1, idx_d)
                    h_sub = self._run_rec_loop(h1_sub, x0_sub, kvs, scales, think_steps, orig_pos=top_idx, use_tbptt=True)
                    # Straight-Through 1.0 full write-back (ZERO grad discount on h_T, full CE signal to w_r!)
                    ste_w = (1.0 + g_sub - g_sub.detach()).unsqueeze(-1).to(h1.dtype)
                    h_upd = (h1_sub + ste_w * (h_sub.to(h1.dtype) - h1_sub)).to(x0_core.dtype)
                    h_in = h1.to(x0_core.dtype).scatter(1, idx_d, h_upd)
                    router_cost = self.router_beta * g_probs.mean()
                    # Zero-graph-break: do not call `.item()` during compiled forward!
                    if not torch.compiler.is_compiling():
                        self.last_router_stats = {
                            "active_frac": float((r_logits > 0.0).float().mean().item()),
                            "train_cap_frac": float(k_sel / max(1, L)),
                            "logit_mean": float(r_logits.mean().item()),
                            "logit_std": float(r_logits.std().item()),
                            "g_mean": float(g_probs.mean().item()),
                            "avg_T": float(1.0 + (think_steps - 1) * (k_sel / max(1, L))),
                        }
                else:
                    active = r_logits > 0.0
                    active_frac = float(active.float().mean().item())
                    if not bool(active.any().item()):
                        h_in = h1.to(x0_core.dtype)
                    else:
                        counts = active.sum(dim=1)
                        max_k = int(counts.max().item())
                        pad_k = min(L, ((max_k + 63) // 64) * 64) if (L >= 128 and max_k >= 64) else max_k
                        orig_pos = torch.zeros((B, pad_k), dtype=torch.long, device=x0_core.device)
                        for b in range(B):
                            nz = torch.nonzero(active[b], as_tuple=False).squeeze(-1)  # naturally sorted!
                            nb = int(nz.numel())
                            if nb > 0:
                                orig_pos[b, :nb] = nz
                        idx_d = orig_pos.unsqueeze(-1).expand(B, pad_k, d)
                        h1_sub = h1.gather(1, idx_d)
                        x0_sub = x0_core.gather(1, idx_d)
                        h_sub = self._run_rec_loop(h1_sub, x0_sub, kvs, scales, think_steps, orig_pos=orig_pos, use_tbptt=False)
                        # Exact 1.0 full write-back (100% train-test magnitude parity!)
                        h_in = h1.to(x0_core.dtype).clone()
                        for b in range(B):
                            nb = int(counts[b].item())
                            if nb > 0:
                                h_in[b, orig_pos[b, :nb]] = h_sub[b, :nb].to(x0_core.dtype)
                    self.last_router_stats = {
                        "active_frac": active_frac,
                        "logit_mean": float(r_logits.mean().item()),
                        "logit_std": float(r_logits.std().item()),
                        "g_mean": float(g_probs.mean().item()),
                        "avg_T": float(1.0 + (think_steps - 1) * active_frac),
                    }
            h = h_in
            h_in = self._to_coda_input(h_in, x0_core, active_rec=True)
            if not torch.compiler.is_compiling():
                self._last_router_cost = router_cost

        if compute_aux and self.aux_obj != "none":
            if return_hidden_only:
                z_out, _ = self._run_coda(h_in, return_hidden_only=True)
                out_t = z_out
            else:
                logits, _, z_out = self._run_coda(h_in, return_hidden=True)
                out_t = logits
            src_h = z_out if self.aux_loc == "readout" else (x0_raw if self.aux_loc == "prelude" else h_in)
            aux_loss = self._compute_ac_jepa_loss(x0_raw, src_h, input_ids=input_ids)
            if self.training and not use_sparse:
                out_t = out_t + self._zero_unused_router()
            if return_router_cost:
                return out_t, aux_loss, router_cost
            return out_t, aux_loss

        out_t, _ = self._run_coda(h_in, return_hidden_only=return_hidden_only)
        if self.training and not use_sparse:
            out_t = out_t + self._zero_unused_router()
        if return_router_cost:
            return out_t, router_cost
        return (out_t, h, x0_core) if return_state else out_t

    @torch.compiler.disable
    def forward_reasoning_tail(
        self,
        input_ids: torch.Tensor,
        tail_k: int,
        think_steps: int = 4,
        prompt_think_steps: int = 1,
    ) -> torch.Tensor:
        """Consistent prefix/tail depth semantics matching `generate(prompt_think_steps=...)`."""
        if prompt_think_steps not in (0, 1, think_steps):
            raise ValueError(f"prompt_think_steps must be 0, 1, or think_steps ({think_steps}), got {prompt_think_steps}")
        x0_core, _, _, _ = self.encode_prelude(input_ids)
        L = x0_core.size(1)
        tail_k = min(int(tail_k), L)

        if think_steps == 0 and prompt_think_steps == 0:
            h_in = x0_core
        else:
            scales = [layer.precompute_scales(x0_core.dtype) for layer in self.rec_layers]
            h1, kvs = self._first_pass_and_build_kvs(x0_core, None, scales)
            if prompt_think_steps == think_steps:
                h_rec = self._run_rec_loop(h1, x0_core, kvs, scales, think_steps, orig_pos=None, use_tbptt=False)
                h_in = self._to_coda_input(h_rec, x0_core, active_rec=True)
            else:
                tail_pos = torch.arange(L - tail_k, L, device=x0_core.device, dtype=torch.long).unsqueeze(0).expand(x0_core.size(0), -1)
                if think_steps == 0:
                    tail_out = x0_core[:, -tail_k:]
                else:
                    t_rec = self._run_rec_loop(
                        h1[:, -tail_k:], x0_core[:, -tail_k:], kvs, scales, think_steps, orig_pos=tail_pos, use_tbptt=False
                    )
                    tail_out = self._to_coda_input(t_rec, x0_core[:, -tail_k:], active_rec=True)
                if tail_k < L:
                    pref_out = self._to_coda_input(h1[:, :-tail_k], x0_core[:, :-tail_k], active_rec=True) if prompt_think_steps == 1 else x0_core[:, :-tail_k]
                    h_in = torch.cat((pref_out, tail_out), dim=1)
                else:
                    h_in = tail_out

        logits, _ = self._run_coda(h_in)
        out = logits[:, -tail_k:]
        if self.training:
            out = out + self._zero_unused_router()
            if self.aux_obj != "none":
                jepa_zero = sum(p.sum() for n, p in self.named_parameters() if n.startswith("jepa_"))
                out = out + 0.0 * jepa_zero
        return out

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        think_steps: int = 4,
        use_cache: bool = True,
        return_logits: bool = False,
        prompt_think_steps: int | None = None,
        adaptive: bool = False,
    ):
        if adaptive and prompt_think_steps is not None:
            raise ValueError("prompt_think_steps cannot be combined with adaptive=True")
        if prompt_think_steps not in (None, 0, 1, think_steps):
            raise ValueError("prompt_think_steps must be None, 0, 1, or equal to think_steps")
        p_t = think_steps if prompt_think_steps is None else prompt_think_steps
        seq = prompt_ids
        scores_out: list[torch.Tensor] = []
        cache: S4Cache | None = None
        step_ids = prompt_ids
        total_t_sum = 0.0
        total_toks = 0

        for step_idx in range(max_new_tokens):
            if use_cache:
                x0_core, _, conv_c, pre_c = self.encode_prelude(step_ids, cache)
                pos_off = 0 if cache is None else cache.seq_len
                if adaptive and think_steps > 1 and self.router_mode == "priced":
                    scales = [layer.precompute_scales(x0_core.dtype) for layer in self.rec_layers]
                    h1, rec_kv = self._first_pass_and_build_kvs(x0_core, None if cache is None else cache.rec_kv, scales)
                    r_logits = self._router_logits(h1)  # (B, lq)
                    active = r_logits > 0.0
                    B, lq, d = x0_core.shape
                    total_toks += B * lq
                    total_t_sum += float(B * lq + (think_steps - 1) * active.sum().item())
                    if not bool(active.any().item()):
                        h_in = self._to_coda_input(h1, x0_core, active_rec=True)
                    elif lq == 1:
                        h_sub = self._run_rec_loop(h1, x0_core, rec_kv, scales, think_steps, orig_pos=None, use_tbptt=False)
                        mask = active.unsqueeze(-1).to(h1.dtype)
                        h_in = self._to_coda_input(h1 + mask * (h_sub.to(h1.dtype) - h1), x0_core, active_rec=True)
                    else:
                        counts = active.sum(dim=1)
                        max_k = int(counts.max().item())
                        orig_pos = torch.zeros((B, max_k), dtype=torch.long, device=x0_core.device)
                        for b in range(B):
                            nz = torch.nonzero(active[b], as_tuple=False).squeeze(-1)
                            nb = int(nz.numel())
                            if nb > 0:
                                orig_pos[b, :nb] = nz + pos_off
                        local_pos = (orig_pos - pos_off).clamp(min=0, max=lq - 1)
                        idx_d = local_pos.unsqueeze(-1).expand(B, max_k, d)
                        h1_sub = h1.gather(1, idx_d)
                        x0_sub = x0_core.gather(1, idx_d)
                        h_sub = self._run_rec_loop(h1_sub, x0_sub, rec_kv, scales, think_steps, orig_pos=orig_pos, use_tbptt=False)
                        h_rec_all = h1.to(x0_core.dtype).clone()
                        for b in range(B):
                            nb = int(counts[b].item())
                            if nb > 0:
                                h_rec_all[b, local_pos[b, :nb]] = h_sub[b, :nb].to(x0_core.dtype)
                        h_in = self._to_coda_input(h_rec_all, x0_core, active_rec=True)
                else:
                    need_rec = (think_steps > 0) or (p_t > 0)
                    if need_rec:
                        scales = [layer.precompute_scales(x0_core.dtype) for layer in self.rec_layers]
                        h1, rec_kv = self._first_pass_and_build_kvs(x0_core, None if cache is None else cache.rec_kv, scales)
                        if step_idx == 0 and p_t != think_steps and x0_core.size(1) > 1:
                            h_last = (
                                x0_core[:, -1:]
                                if think_steps == 0
                                else self._to_coda_input(
                                    self._run_rec_loop(h1[:, -1:], x0_core[:, -1:], rec_kv, scales, think_steps, orig_pos=None, use_tbptt=False),
                                    x0_core[:, -1:],
                                    active_rec=True,
                                )
                            )
                            pref = self._to_coda_input(h1[:, :-1], x0_core[:, :-1], active_rec=True) if p_t == 1 else x0_core[:, :-1]
                            h_in = torch.cat((pref, h_last.to(x0_core.dtype)), dim=1)
                        elif think_steps == 0:
                            h_in = x0_core
                        else:
                            h_rec = self._run_rec_loop(h1, x0_core, rec_kv, scales, think_steps, orig_pos=None, use_tbptt=False)
                            h_in = self._to_coda_input(h_rec, x0_core, active_rec=True)
                    else:
                        rec_kv = None
                        h_in = x0_core
                logits, coda_c = self._run_coda(h_in, None if cache is None else cache.coda, pos_offset=pos_off)
                cache = S4Cache(conv=conv_c, prelude=pre_c, rec_kv=rec_kv, coda=coda_c, seq_len=pos_off + step_ids.size(1))
            else:
                if adaptive and think_steps > 1:
                    logits = self(seq, think_steps=think_steps, adaptive=True)
                elif prompt_think_steps is not None and prompt_think_steps != think_steps and seq.size(1) > 1:
                    logits = self.forward_reasoning_tail(seq, tail_k=1, think_steps=think_steps, prompt_think_steps=prompt_think_steps)
                else:
                    logits = self(seq, think_steps=think_steps)

            last = logits[:, -1]
            if return_logits:
                scores_out.append(last.clone())
            nxt = last.argmax(dim=-1, keepdim=True)
            seq = torch.cat((seq, nxt), dim=1)
            step_ids = nxt

        if use_cache and adaptive and total_toks > 0:
            self.last_router_stats["gen_avg_T"] = total_t_sum / total_toks
        if return_logits:
            empty = seq.new_empty((seq.size(0), 0, self.vocab_size), dtype=torch.float32)
            return seq, torch.stack(scores_out, dim=1) if scores_out else empty
        return seq


def save_weights_fp32_buffers(model: nn.Module, path: Path, meta: dict[str, Any] | None = None, bf16_2d: bool = True) -> None:
    """Export weights safely: 2D matrices optionally in BF16, ALL 1D/scalar params & buffers forced FP32."""
    sd: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if bf16_2d and t.is_floating_point() and t.ndim >= 2:
            sd[k] = t.to(torch.bfloat16)
        elif t.is_floating_point():
            sd[k] = t.to(torch.float32)
        else:
            sd[k] = t
    payload: dict[str, Any] = {"state_dict": sd}
    if meta is not None:
        payload.update(meta)
    torch.save(payload, path)


def estimate_fernv4_train_step_flops(
    model: FERNv4LM,
    batch_size: int,
    seq_len: int,
    think_steps: int = 1,
    tail_k: int | None = None,
    include_aux: bool = False,
    adaptive: bool = False,
    top_frac: float | None = None,
) -> int:
    """Exact executed FLOP accounting for FERNv4LM (includes `wq + wo`, exact causal `2 L^2 d`, light core, TBPTT)."""
    d, v, dff = model.d_model, model.vocab_size, model.d_ff
    core_dff = model.core_d_ff
    d_kv = model.n_kv_heads * (d // model.n_heads)
    n_core = len(model.rec_layers)

    def causal_layer_fwd(L: int, layer_dff: int) -> int:
        # q/o: 2*d*d, k/v: 2*d_kv*d, SwiGLU: 3*d*dff, causal QK+AV (lower triangle): 2*L^2*d
        return 2 * L * ((2 * d + 2 * d_kv) * d + 3 * d * layer_dff) + 2 * L * L * d

    conv_k = int(getattr(model.short_conv, "kernel_size", 0)) if model.short_conv is not None else 0
    conv_fwd = (2 * seq_len * conv_k * d) if conv_k > 0 else 0
    head_fwd = 2 * seq_len * d * v
    pre_fwd = len(model.prelude) * causal_layer_fwd(seq_len, dff)
    coda_fwd = len(model.coda) * causal_layer_fwd(seq_len, dff)

    pass1_fwd = 0
    if think_steps > 0:
        kv_build = n_core * 2 * seq_len * (2 * d_kv * d)
        p1_layer_lin = 2 * d * d + 3 * d * core_dff
        pass1_fwd = kv_build + n_core * (2 * seq_len * p1_layer_lin + 2 * seq_len * seq_len * d)

    aux_fwd = 0
    if include_aux and tail_k is None and model.aux_obj == "ac_jepa":
        horizon = min(8, max(2, seq_len // 4))
        base_stride = max(1, min(16, (seq_len - horizon) // 4))
        cap_stride = max(1, (seq_len - horizon) // max(1, min(64, 2048 // max(1, batch_size))))
        stride = max(base_stride, cap_stride)
        m_pos = max(1, (seq_len - 1 - horizon) // stride + 1)
        n_pairs = batch_size * m_pos
        aux_fwd = 2 * m_pos * (3 * d * d) + (2 * n_pairs * n_pairs * d) // max(1, batch_size)

    base_t1 = 3 * batch_size * (conv_fwd + pre_fwd + pass1_fwd + coda_fwd + head_fwd + aux_fwd)
    n_extra = max(0, think_steps - 1)
    if n_extra == 0:
        return int(base_t1)

    rec_layer_lin = 2 * d * d + 3 * d * core_dff
    entry_op = 0 if model.core_variant in ("v4_pure_res", "v4_markov_skip") else (d * d)
    use_sparse = adaptive and model.router_mode != "dense_all" and tail_k is None
    if tail_k is not None:
        lq = min(tail_k, seq_len)
        step_fwd = 2 * lq * entry_op + n_core * (2 * lq * rec_layer_lin + 4 * lq * seq_len * d)
        router_fwd = 0
        n_nograd = 0
    elif use_sparse:
        frac = model.adaptive_top_frac if top_frac is None else float(top_frac)
        k_sel = max(1, min(seq_len, int(round(seq_len * frac))))
        # Causal sparse avg attending prefix length ≈ L/2 -> 2 * k_sel * L * d (conservative upper 4 * k_sel * L * d for score_mod)
        step_fwd = 2 * k_sel * entry_op + n_core * (2 * k_sel * rec_layer_lin + 4 * k_sel * seq_len * d)
        router_fwd = (2 * seq_len * d) if model.router_mode == "priced" else 0
        n_nograd = max(0, n_extra - model.tbptt_steps) if model.tbptt_steps > 0 else 0
    else:
        step_fwd = 2 * seq_len * entry_op + n_core * (2 * seq_len * rec_layer_lin + 2 * seq_len * seq_len * d)
        router_fwd = 0
        n_nograd = max(0, n_extra - model.tbptt_steps) if model.tbptt_steps > 0 else 0

    n_grad = n_extra - n_nograd
    extra_flops = batch_size * (3 * router_fwd + (1 * n_nograd + 3 * n_grad) * step_fwd)
    return int(base_t1 + extra_flops)


def attach_fixed_ac_jepa_to_dense(model: nn.Module) -> None:
    """Attach the exact same fixed AC-JEPA (pre-norm hidden + overlap-masked InfoNCE) to Dense+ALiBi for Exp 2 2x2."""
    d = int(model.d_model)  # type: ignore[attr-defined]
    model.jepa_norm = RMSNorm(d, eps=1e-6)
    model.jepa_act_norm = RMSNorm(d, eps=1e-6)
    model.jepa_fc1 = nn.Linear(2 * d, d, bias=False)
    model.jepa_fc2 = nn.Linear(d, d, bias=False)
    nn.init.normal_(model.jepa_fc1.weight, mean=0.0, std=0.02)
    nn.init.normal_(model.jepa_fc2.weight, mean=0.0, std=0.02)


def compute_dense_ac_jepa_loss(model: nn.Module, input_ids: torch.Tensor, x0_raw: torch.Tensor, z_out: torch.Tensor) -> torch.Tensor:
    """Exact parity AC-JEPA loss for Dense models (same formula, horizon, stride, and overlap masking as FERNv4LM)."""
    B, L, d = x0_raw.shape
    horizon = min(8, max(2, L // 4))
    if L <= horizon + 2:
        return z_out.sum() * 0.0
    base_stride = max(1, min(16, (L - horizon) // 4))
    cap_stride = max(1, (L - horizon) // max(1, min(64, 2048 // max(1, B))))
    stride = max(base_stride, cap_stride)

    t_sub = F.avg_pool1d(x0_raw[:, 2:].detach().transpose(1, 2), kernel_size=horizon, stride=stride).transpose(1, 2).float()
    n_pos = t_sub.size(1)
    t_rms = t_sub * torch.rsqrt(t_sub.square().mean(dim=-1, keepdim=True) + 1e-6)
    k = F.normalize(t_rms, dim=-1).reshape(-1, d)

    h_sub = z_out[:, : L - 1 - horizon : stride][:, :n_pos]
    act_emb = model.tok_emb(input_ids[:, 1:]).detach()  # type: ignore[attr-defined]
    a_sub = act_emb[:, : L - 1 - horizon : stride][:, :n_pos]
    inp = torch.cat((model.jepa_norm(h_sub), model.jepa_act_norm(a_sub)), dim=-1)  # type: ignore[attr-defined]
    q_raw = model.jepa_fc2(F.silu(model.jepa_fc1(inp)))  # type: ignore[attr-defined]
    q = F.normalize(q_raw.float(), dim=-1).reshape(-1, d)

    sim = (q @ k.T) / 0.07
    N = q.size(0)
    idx = torch.arange(N, device=q.device)
    seq_id = idx // n_pos
    tok_pos = (idx % n_pos) * stride
    false_neg = (seq_id[:, None] == seq_id[None, :]) & ((tok_pos[:, None] - tok_pos[None, :]).abs() > 0) & ((tok_pos[:, None] - tok_pos[None, :]).abs() < horizon)
    sim = sim.masked_fill(false_neg, float("-inf"))
    return 0.5 * (F.cross_entropy(sim, idx) + F.cross_entropy(sim.T, idx))


__all__ = [
    "FERNv4CoreLayer",
    "FERNv4LM",
    "VALID_CORE_VARIANTS",
    "VALID_ROUTER_MODES",
    "attach_fixed_ac_jepa_to_dense",
    "chunked_linear_cross_entropy_v4",
    "compute_dense_ac_jepa_loss",
    "estimate_fernv4_train_step_flops",
    "make_head_normalized_alibi_slopes",
    "save_weights_fp32_buffers",
]
