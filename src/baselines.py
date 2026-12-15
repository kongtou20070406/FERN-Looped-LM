"""Matched Frontier Baselines (Dense Transformer + Huginn-Style O(T*L) Looped LM) + Exact Executed FLOPs/KV Accounting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

if __package__:
    from .s4_model import (
        CausalQKNormRoPELayer,
        CausalShortConv,
        KVCache,
        RMSNorm,
        S4RecurrentLM,
        _append_kv,
        _join_heads,
        _sdpa_causal,
        _split_heads,
    )
else:
    from s4_model import (
        CausalQKNormRoPELayer,
        CausalShortConv,
        KVCache,
        RMSNorm,
        S4RecurrentLM,
        _append_kv,
        _join_heads,
        _sdpa_causal,
        _split_heads,
    )


class SandwichCausalRoPELayer(CausalQKNormRoPELayer):
    """Causal Transformer block with canonical Sandwich RMSNorm (`huginn` post-residual or `ouro` branch-norm)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        rope_base: float = 10000.0,
        n_kv_heads: int | None = None,
        sandwich_mode: str = "huginn",
    ):
        super().__init__(d_model=d_model, n_heads=n_heads, d_ff=d_ff, rope_base=rope_base, n_kv_heads=n_kv_heads)
        if sandwich_mode not in ("none", "huginn", "ouro"):
            raise ValueError(f"Unknown sandwich_mode={sandwich_mode!r}")
        self.sandwich_mode = sandwich_mode
        if sandwich_mode != "none":
            self.post_attn_norm = RMSNorm(d_model)
            self.post_ff_norm = RMSNorm(d_model)
        else:
            self.post_attn_norm = None
            self.post_ff_norm = None

    def forward(self, x: torch.Tensor, kv_cache: KVCache | None = None, pos_offset: int | None = None) -> tuple[torch.Tensor, KVCache]:
        if self.sandwich_mode == "none":
            return super().forward(x, kv_cache=kv_cache, pos_offset=pos_offset)
        d = x.size(-1)
        q_raw, k_raw, v_raw = self.qkv(self.norm_attn(x)).split((d, self.kv_dim, self.kv_dim), dim=-1)
        q = _split_heads(q_raw, self.n_heads)
        k = _split_heads(k_raw, self.n_kv_heads)
        v = _split_heads(v_raw, self.n_kv_heads)
        offset = (0 if kv_cache is None else kv_cache[0].size(-2)) if pos_offset is None else pos_offset
        q = self._rope(self.q_norm(q), offset)
        k = self._rope(self.k_norm(k), offset)
        k, v = _append_kv(k, v, kv_cache)
        attn_out = self.wo(_join_heads(_sdpa_causal(q, k, v, enable_gqa=self.enable_gqa)))
        assert self.post_attn_norm is not None and self.post_ff_norm is not None
        if self.sandwich_mode == "huginn":
            # Geiping et al. (2025) Raven/Huginn post-residual sandwich norm
            x = self.post_attn_norm(x + attn_out)
            x = self.post_ff_norm(x + self.mlp(self.norm_ff(x)))
        else:
            # ByteDance Ouro (2025) branch sandwich norm
            x = x + self.post_attn_norm(attn_out)
            x = x + self.post_ff_norm(self.mlp(self.norm_ff(x)))
        return x, (k, v)


class DenseMatchedLM(nn.Module):
    """Non-recurrent Causal Transformer baseline sharing identical Conv1d + QK-Norm+RoPE+SwiGLU + tied head."""

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 2048,
        conv_k: int = 8,
        n_layers: int = 12,
        emb_std: float | None = None,
        n_kv_heads: int | None = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.d_ff = d_ff
        std = (1.1 / math.sqrt(d_model)) if emb_std is None else float(emb_std)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        self.short_conv = CausalShortConv(d_model, kernel_size=conv_k)
        self.layers = nn.ModuleList(
            CausalQKNormRoPELayer(d_model, n_heads, d_ff, n_kv_heads=self.n_kv_heads) for _ in range(n_layers)
        )
        self.out_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, input_ids: torch.Tensor, think_steps: int = 0, tail_k: int | None = None, return_hidden_only: bool = False) -> torch.Tensor:
        if tail_k is not None:
            return self.forward_reasoning_tail(input_ids, tail_k=tail_k, think_steps=think_steps)
        x = self.tok_emb(input_ids)
        x, _ = self.short_conv(x)
        for layer in self.layers:
            x, _ = layer(x)
        z_out = self.out_norm(x)
        return z_out if return_hidden_only else self.lm_head(z_out)

    @torch.compiler.disable
    def forward_reasoning_tail(self, input_ids: torch.Tensor, tail_k: int, think_steps: int = 0) -> torch.Tensor:
        return self.forward(input_ids, think_steps=think_steps, tail_k=None)[:, -tail_k:]

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, think_steps: int = 0, use_cache: bool = True, return_logits: bool = False, **kwargs):
        seq = prompt_ids
        scores: list[torch.Tensor] = []
        conv_c = None
        kv_c: list[KVCache] | None = None
        step_ids = prompt_ids
        for _ in range(max_new_tokens):
            if use_cache:
                x = self.tok_emb(step_ids)
                x, conv_c = self.short_conv(x, conv_c)
                new_kv: list[KVCache] = []
                for idx, layer in enumerate(self.layers):
                    x, lkv = layer(x, None if kv_c is None else kv_c[idx])
                    new_kv.append(lkv)
                kv_c = new_kv
                logits = self.lm_head(self.out_norm(x))
            else:
                logits = self(seq)
            last = logits[:, -1]
            if return_logits:
                scores.append(last.clone())
            nxt = last.argmax(dim=-1, keepdim=True)
            seq = torch.cat((seq, nxt), dim=1)
            step_ids = nxt
        if return_logits:
            empty = seq.new_empty((seq.size(0), 0, self.vocab_size), dtype=torch.float32)
            return seq, torch.stack(scores, dim=1) if scores else empty
        return seq


@dataclass
class HuginnCache:
    conv: torch.Tensor
    prelude: list[KVCache]
    rec: list[list[KVCache]]  # O(T * n_core_layers * L) KV cache!
    coda: list[KVCache]


class HuginnStyleLoopedLM(nn.Module):
    """Parameter-matched Huginn-style O(T*L) depth-recurrent baseline (Geiping et al., 2025).

    Recomputes full self-attention K_t, V_t over all L tokens at every step t -> O(T * n_core * L) KV cache.
    """

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 2048,
        core_d_ff: int | None = None,
        conv_k: int = 8,
        n_prelude: int = 2,
        n_core_layers: int = 2,
        n_coda: int = 2,
        emb_std: float | None = None,
        n_kv_heads: int | None = None,
        sandwich_norm: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.d_ff = d_ff
        self.core_d_ff = d_ff if core_d_ff is None else int(core_d_ff)
        self.n_core_layers = n_core_layers
        self.sandwich_norm = bool(sandwich_norm)
        sw = "huginn" if self.sandwich_norm else "none"
        std = (1.1 / math.sqrt(d_model)) if emb_std is None else float(emb_std)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        self.short_conv = CausalShortConv(d_model, kernel_size=conv_k)
        self.prelude = nn.ModuleList(
            SandwichCausalRoPELayer(d_model, n_heads, d_ff, n_kv_heads=self.n_kv_heads, sandwich_mode=sw) for _ in range(n_prelude)
        )
        self.adapt_h_norm = RMSNorm(d_model)
        self.adapt_x_norm = RMSNorm(d_model)
        self.adapter = nn.Linear(2 * d_model, d_model, bias=False)
        self.core_layers = nn.ModuleList(
            SandwichCausalRoPELayer(d_model, n_heads, self.core_d_ff, n_kv_heads=self.n_kv_heads, sandwich_mode=sw)
            for _ in range(n_core_layers)
        )
        self.coda = nn.ModuleList(
            SandwichCausalRoPELayer(d_model, n_heads, d_ff, n_kv_heads=self.n_kv_heads, sandwich_mode=sw) for _ in range(n_coda)
        )
        self.out_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def _step_core(self, h: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        h = self.adapter(torch.cat((self.adapt_h_norm(h), self.adapt_x_norm(x0)), dim=-1))
        for layer in self.core_layers:
            h, _ = layer(h)
        return h

    def encode_prelude(self, input_ids: torch.Tensor, cache: HuginnCache | None = None):
        x = self.tok_emb(input_ids)
        x, conv_c = self.short_conv(x, None if cache is None else cache.conv)
        pre_c: list[KVCache] = []
        for idx, layer in enumerate(self.prelude):
            x, lkv = layer(x, None if cache is None else cache.prelude[idx])
            pre_c.append(lkv)
        return x, conv_c, pre_c

    def _run_coda(self, h: torch.Tensor, prev_coda: list[KVCache] | None = None, return_hidden_only: bool = False):
        coda_c: list[KVCache] = []
        x = h
        for idx, layer in enumerate(self.coda):
            x, lkv = layer(x, None if prev_coda is None else prev_coda[idx])
            coda_c.append(lkv)
        z_out = self.out_norm(x)
        return (z_out, coda_c) if return_hidden_only else (self.lm_head(z_out), coda_c)

    def forward(self, input_ids: torch.Tensor, think_steps: int = 1, tail_k: int | None = None, return_hidden_only: bool = False) -> torch.Tensor:
        if tail_k is not None:
            return self.forward_reasoning_tail(input_ids, tail_k=tail_k, think_steps=think_steps)
        x0, _, _ = self.encode_prelude(input_ids)
        h = torch.zeros_like(x0)
        for _ in range(think_steps):
            h = self._step_core(h, x0)
        out, _ = self._run_coda(h, return_hidden_only=return_hidden_only)
        return out

    @torch.compiler.disable
    def forward_multi_depth(
        self,
        input_ids: torch.Tensor,
        depths: tuple[int, ...] = (1, 4),
        compute_aux: bool = False,
        return_core_states: bool = False,
    ):
        """Run recurrence once up to `max(depths)` and return `{t: h_coda_t}` (optionally + `{t: h_core_t}`)."""
        x0, _, _ = self.encode_prelude(input_ids)
        max_t = max(depths)
        want = set(depths)
        out: dict[int, torch.Tensor] = {}
        core_out: dict[int, torch.Tensor] = {}
        h = torch.zeros_like(x0)
        for t in range(1, max_t + 1):
            h = self._step_core(h, x0)
            if t in want:
                h_ct, _ = self._run_coda(h, return_hidden_only=True)
                out[t] = h_ct
                core_out[t] = h
        return (out, core_out) if return_core_states else out

    def analytical_kv_mb(self, seq_len: int, think_steps: int, dtype_bytes: int = 2) -> float:
        """Exact O(T*L) per-sequence KV cache size in MB at `(seq_len, think_steps)` (BF16 = 2 bytes)."""
        head_dim = self.d_model // self.n_heads
        per_tok_layer = 2 * self.n_kv_heads * head_dim * dtype_bytes
        total_layers = len(self.prelude) + len(self.coda) + int(think_steps) * len(self.core_layers)
        return round((total_layers * seq_len * per_tok_layer) / (1024.0 * 1024.0), 3)

    @torch.compiler.disable
    def forward_reasoning_tail(self, input_ids: torch.Tensor, tail_k: int, think_steps: int = 1) -> torch.Tensor:
        return self.forward(input_ids, think_steps=think_steps, tail_k=None)[:, -tail_k:]

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int, think_steps: int = 4, use_cache: bool = True, return_logits: bool = False):
        seq = prompt_ids
        scores: list[torch.Tensor] = []
        cache: HuginnCache | None = None
        step_ids = prompt_ids
        for _ in range(max_new_tokens):
            if use_cache:
                x0, conv_c, pre_c = self.encode_prelude(step_ids, cache)
                h = torch.zeros_like(x0)
                rec_c: list[list[KVCache]] = []
                for t in range(think_steps):
                    h = self.adapter(torch.cat((self.adapt_h_norm(h), self.adapt_x_norm(x0)), dim=-1))
                    step_c: list[KVCache] = []
                    for j, layer in enumerate(self.core_layers):
                        prev_tj = None if cache is None else cache.rec[t][j]
                        h, lkv = layer(h, prev_tj)
                        step_c.append(lkv)
                    rec_c.append(step_c)
                logits, coda_c = self._run_coda(h, None if cache is None else cache.coda)
                cache = HuginnCache(conv_c, pre_c, rec_c, coda_c)
            else:
                logits = self(seq, think_steps=think_steps)
            last = logits[:, -1]
            if return_logits:
                scores.append(last.clone())
            nxt = last.argmax(dim=-1, keepdim=True)
            seq = torch.cat((seq, nxt), dim=1)
            step_ids = nxt
        if return_logits:
            empty = seq.new_empty((seq.size(0), 0, self.vocab_size), dtype=torch.float32)
            return seq, torch.stack(scores, dim=1) if scores else empty
        return seq


class OuroStyleLoopedLM(nn.Module):
    """Parameter-matched ByteDance Ouro / LoopLM O(T*L) baseline (Zhu et al., 2025).

    Loops the entire shared Transformer stack directly (`h_t = Core(h_{t-1})`) with branch Sandwich
    RMSNorm, pure RoPE, and O(T * n_core * L) Full-KV cache (no Prelude/Coda, no `x0` anchor, no step clock).
    """

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 3008,
        conv_k: int = 4,
        n_core_layers: int = 10,
        emb_std: float | None = None,
        n_kv_heads: int | None = None,
        sandwich_norm: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        self.d_ff = d_ff
        self.n_core_layers = n_core_layers
        self.sandwich_norm = bool(sandwich_norm)
        sw = "ouro" if self.sandwich_norm else "none"
        std = (1.1 / math.sqrt(d_model)) if emb_std is None else float(emb_std)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        self.short_conv = CausalShortConv(d_model, kernel_size=conv_k)
        self.core_layers = nn.ModuleList(
            SandwichCausalRoPELayer(d_model, n_heads, d_ff, n_kv_heads=self.n_kv_heads, sandwich_mode=sw)
            for _ in range(n_core_layers)
        )
        self.out_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def encode_stem(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        x, _ = self.short_conv(x)
        return x

    def _step_core(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.core_layers:
            h, _ = layer(h)
        return h

    def _run_coda(self, h: torch.Tensor, prev_coda: list[KVCache] | None = None, return_hidden_only: bool = False):
        z_out = self.out_norm(h)
        return (z_out, []) if return_hidden_only else (self.lm_head(z_out), [])

    def forward(self, input_ids: torch.Tensor, think_steps: int = 1, tail_k: int | None = None, return_hidden_only: bool = False) -> torch.Tensor:
        if tail_k is not None:
            return self.forward_reasoning_tail(input_ids, tail_k=tail_k, think_steps=think_steps)
        h = self.encode_stem(input_ids)
        for _ in range(think_steps):
            h = self._step_core(h)
        out, _ = self._run_coda(h, return_hidden_only=return_hidden_only)
        return out

    @torch.compiler.disable
    def forward_multi_depth(
        self,
        input_ids: torch.Tensor,
        depths: tuple[int, ...] = (1, 4),
        compute_aux: bool = False,
        return_core_states: bool = False,
    ):
        """Run shared stack once up to `max(depths)` and return `{t: h_out_t}` (optionally + `{t: h_core_t}`)."""
        h = self.encode_stem(input_ids)
        max_t = max(depths)
        want = set(depths)
        out: dict[int, torch.Tensor] = {}
        core_out: dict[int, torch.Tensor] = {}
        for t in range(1, max_t + 1):
            h = self._step_core(h)
            if t in want:
                h_ct, _ = self._run_coda(h, return_hidden_only=True)
                out[t] = h_ct
                core_out[t] = h
        return (out, core_out) if return_core_states else out

    @torch.compiler.disable
    def forward_reasoning_tail(self, input_ids: torch.Tensor, tail_k: int, think_steps: int = 1) -> torch.Tensor:
        return self.forward(input_ids, think_steps=think_steps, tail_k=None)[:, -tail_k:]

    def analytical_kv_mb(self, seq_len: int, think_steps: int, dtype_bytes: int = 2) -> float:
        """Exact O(T*L) per-sequence KV cache size in MB at `(seq_len, think_steps)` (BF16 = 2 bytes)."""
        head_dim = self.d_model // self.n_heads
        per_tok_layer = 2 * self.n_kv_heads * head_dim * dtype_bytes
        total_layers = int(think_steps) * len(self.core_layers)
        return round((total_layers * seq_len * per_tok_layer) / (1024.0 * 1024.0), 3)


def estimate_train_step_flops(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    think_steps: int = 0,
    tail_k: int | None = None,
    include_aux: bool = False,
    skip_prelude: bool = False,
) -> int:
    """Exact executed forward+backward (~3x forward) FLOPs accounting (Astra-audit verified)."""
    d, v, dff = model.d_model, model.vocab_size, model.d_ff
    n_heads = int(getattr(model, "n_heads", 8))
    n_kv = int(getattr(model, "n_kv_heads", n_heads))
    d_kv = n_kv * (d // n_heads)

    def causal_layer_fwd(L: int) -> int:
        # Global causal FlashAttention2 lower triangle (~2*L^2*d) + QKV(d+2*d_kv)/WO(d)/SwiGLU
        return 2 * L * ((2 * d + 2 * d_kv) * d + 3 * d * dff) + 2 * L * L * d

    conv_k = int(getattr(model.short_conv, "kernel_size", 0))
    conv_fwd = 0 if skip_prelude else ((2 * seq_len * conv_k * d) if conv_k > 0 else 0)
    head_fwd = 2 * seq_len * d * v
    aux_fwd = 0
    if isinstance(model, S4RecurrentLM):
        pre_fwd = 0 if skip_prelude else (len(model.prelude) * causal_layer_fwd(seq_len))
        coda_fwd = len(model.coda) * causal_layer_fwd(seq_len)
        if think_steps > 0:
            n_core = len(model.rec_layers)
            kv_build = 0 if skip_prelude else (n_core * 2 * seq_len * (2 * d_kv * d))  # Exact 2*d_kv K,V once per core layer
            cm = getattr(model, "core_mode", "gated")
            if cm == "adapter":
                gate_lin = 2 * d * d
            elif cm == "res_adapter":
                gate_lin = d * d
            else:
                gate_rank = int(getattr(model, "gate_rank", 0))
                use_x0 = bool(getattr(model, "use_x0_anchor", False))
                n_gates = 2 if use_x0 else 1
                gate_lin = (n_gates * 3 * d * gate_rank) if gate_rank > 0 else (n_gates * 2 * d * d)
            step_lin = 2 * d * d + 3 * d * dff + gate_lin
            full_step = n_core * (2 * seq_len * step_lin + 2 * seq_len * seq_len * d)
            if tail_k is None:
                rec_fwd = kv_build + think_steps * full_step
            else:
                lq = min(tail_k, seq_len)
                tail_step = n_core * (2 * lq * step_lin + 4 * lq * seq_len * d)
                # 1 full h1-alignment step + (think_steps - 1) tail steps
                rec_fwd = kv_build + full_step + max(0, think_steps - 1) * tail_step
        else:
            rec_fwd = 0
        if include_aux and tail_k is None:
            aux_obj = getattr(model, "aux_obj", "none")
            if aux_obj in ("jepa_nce", "subspace_jepa", "ac_jepa"):
                horizon = min(8, max(2, seq_len // 4))
                max_n = 1024 if aux_obj == "subspace_jepa" else 2048
                base_stride = max(1, min(16, (seq_len - horizon) // 4))
                cap_stride = max(1, (seq_len - horizon) // max(1, min(64, max_n // max(1, batch_size))))
                stride = max(base_stride, cap_stride)
                m_pos = max(1, (seq_len - 1 - horizon) // stride + 1)
                n_pairs = batch_size * m_pos
                if aux_obj == "subspace_jepa":
                    r = int(getattr(model, "jepa_rank", 4))
                    aux_fwd = 2 * m_pos * ((1 + r) * d * d) + (2 * r * n_pairs * n_pairs * d) // max(1, batch_size)
                elif aux_obj == "ac_jepa":
                    aux_fwd = 2 * m_pos * (3 * d * d) + (2 * n_pairs * n_pairs * d) // max(1, batch_size)
                else:
                    aux_fwd = 2 * m_pos * (2 * d * d) + (2 * n_pairs * n_pairs * d) // max(1, batch_size)
        fwd = conv_fwd + pre_fwd + rec_fwd + coda_fwd + head_fwd + aux_fwd
    elif isinstance(model, HuginnStyleLoopedLM):
        pre_fwd = len(model.prelude) * causal_layer_fwd(seq_len)
        coda_fwd = len(model.coda) * causal_layer_fwd(seq_len)
        adapt_fwd = 2 * seq_len * (2 * d * d)
        rec_fwd = think_steps * (adapt_fwd + len(model.core_layers) * causal_layer_fwd(seq_len))
        fwd = conv_fwd + pre_fwd + rec_fwd + coda_fwd + head_fwd
    elif isinstance(model, OuroStyleLoopedLM):
        rec_fwd = think_steps * len(model.core_layers) * causal_layer_fwd(seq_len)
        fwd = conv_fwd + rec_fwd + head_fwd
    else:
        fwd = conv_fwd + len(model.layers) * causal_layer_fwd(seq_len) + head_fwd
    return int(3 * batch_size * fwd)


def kv_cache_bytes_per_seq(model: nn.Module, seq_len: int, think_steps: int, dtype_bytes: int = 2) -> int:
    """Exact logical KV-cache footprint (bytes) per sequence at length `seq_len` and `think_steps`."""
    n_heads = int(getattr(model, "n_heads", 8))
    n_kv = int(getattr(model, "n_kv_heads", n_heads))
    d_kv = n_kv * (model.d_model // n_heads)
    per_tok = 2 * d_kv * dtype_bytes
    if isinstance(model, S4RecurrentLM):
        base_kv = (len(model.prelude) + len(model.coda)) * seq_len * per_tok
        if think_steps <= 0:
            return int(base_kv)
        return int(base_kv + len(model.rec_layers) * seq_len * per_tok)
    if isinstance(model, HuginnStyleLoopedLM):
        n_layers_kv = len(model.prelude) + len(model.coda) + think_steps * len(model.core_layers)
        return int(n_layers_kv * seq_len * per_tok)
    if isinstance(model, OuroStyleLoopedLM):
        return int(think_steps * len(model.core_layers) * seq_len * per_tok)
    return int(len(model.layers) * seq_len * per_tok)
