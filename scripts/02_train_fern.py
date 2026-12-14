"""Single-GPU & torchrun DDP Trainer for FERN 125M (and smoke tests).

Features:
  - Matched architectures (`fern`, `dense`, `ouro`, `huginn`, `frozen_kv`, `full_kv`, `step_clocked`, `no_ln2`).
  - Semantic-Boundary Muon + AdamW optimizer in BF16.
  - Block-level `torch.compile` (`--compile`), optional `--grad-ckpt`, and atomic checkpointing (`--save-every-steps`).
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
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as grad_ckpt

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
_CAND_ROOTS = [_REPO_ROOT, _HERE, _REPO_ROOT / "experiments" / "20261204_s4_recurrent_lm_17m"]
for _root in _CAND_ROOTS:
    if _root.is_dir() and str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    for _sub in (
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

try:
    import gpuhub  # type: ignore
except ImportError:
    gpuhub = None

from baselines import DenseMatchedLM, HuginnStyleLoopedLM, OuroStyleLoopedLM  # noqa: E402
from fern_v4 import chunked_linear_cross_entropy_v4  # noqa: E402
from fern_v5_dualbank import FERNv5DualBankLM  # noqa: E402
from optim_v4 import SemanticMuonV4  # noqa: E402
from run_resreg_50m import resreg_loss  # noqa: E402

SCALE_PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "vocab": 50304, "d_model": 128, "n_heads": 4, "n_kv_heads": 2,
        "n_prelude": 1, "n_core": 2, "n_coda": 1, "d_ff": 256, "core_d_ff": 192,
        "dense_layers": 4, "dense_d_ff": 256, "ouro_layers": 4, "ouro_d_ff": 256,
        "lr": 1.0e-3, "seq_len": 128, "micro_batch": 2, "grad_accum": 1, "total_tokens": 1024,
    },
    "125M": {
        "vocab": 50304, "d_model": 768, "n_heads": 12, "n_kv_heads": 4,
        "n_prelude": 2, "n_core": 6, "n_coda": 2, "d_ff": 3072, "core_d_ff": 2944,
        "dense_layers": 12, "dense_d_ff": 2432, "ouro_layers": 10, "ouro_d_ff": 3008,
        "lr": 6.0e-4, "seq_len": 2048, "micro_batch": 16, "grad_accum": 8, "total_tokens": 2_000_000_000,
    },
}


class StepClockedFERN(FERNv5DualBankLM):
    """Controlled ablation adding an explicit learned step-clock embedding to FERN Dual-Bank."""

    def __init__(self, *args, max_clock_steps: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_clock = nn.Embedding(max_clock_steps, self.d_model)
        nn.init.normal_(self.step_clock.weight, std=0.02)
        self._cur_clock_step = 0

    def _step_rec_at(
        self, step_idx: int, h: torch.Tensor, x0: torch.Tensor, kvs: Any, scales: Any, orig_pos: Any = None
    ) -> torch.Tensor:
        idx = min(int(step_idx), self.step_clock.num_embeddings - 1)
        clock = self.step_clock.weight[idx].to(dtype=h.dtype).view(1, 1, -1)
        return super()._step_rec(h + clock, x0, kvs, scales, orig_pos=orig_pos)

    def _step_rec(self, h: torch.Tensor, x0: torch.Tensor, kvs: Any, scales: Any, orig_pos: Any = None) -> torch.Tensor:
        idx = self._cur_clock_step
        self._cur_clock_step += 1
        return self._step_rec_at(idx, h, x0, kvs, scales, orig_pos=orig_pos)

    def forward(self, *args, **kwargs):
        self._cur_clock_step = 0
        return super().forward(*args, **kwargs)

    def forward_multi_depth(self, *args, **kwargs):
        self._cur_clock_step = 0
        return super().forward_multi_depth(*args, **kwargs)


def build_model(arch: str, scale: str, use_flex: bool, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    c = dict(SCALE_PRESETS[scale])
    if arch == "dense":
        m: nn.Module = DenseMatchedLM(
            vocab_size=c["vocab"], d_model=c["d_model"], n_heads=c["n_heads"],
            n_kv_heads=c["n_kv_heads"], d_ff=c["dense_d_ff"], conv_k=4, n_layers=c["dense_layers"],
        )
    elif arch == "huginn":
        m = HuginnStyleLoopedLM(
            vocab_size=c["vocab"], d_model=c["d_model"], n_heads=c["n_heads"],
            n_kv_heads=c["n_kv_heads"], d_ff=c["d_ff"], core_d_ff=c["core_d_ff"], conv_k=4,
            n_prelude=c["n_prelude"], n_core_layers=c["n_core"], n_coda=c["n_coda"],
            sandwich_norm=True,
        )
    elif arch == "ouro":
        m = OuroStyleLoopedLM(
            vocab_size=c["vocab"], d_model=c["d_model"], n_heads=c["n_heads"],
            n_kv_heads=c["n_kv_heads"], d_ff=c["ouro_d_ff"], conv_k=4,
            n_core_layers=c["ouro_layers"], sandwich_norm=True,
        )
    else:
        kv_map = {
            "fern": "dual_bank_live",
            "fern_no_ln2": "dual_bank_live",
            "step_clocked": "dual_bank_live",
            "frozen_kv": "frozen_kv",
            "full_kv": "full_kv_loop",
        }
        if arch not in kv_map:
            raise ValueError(f"Unknown arch={arch!r}")
        cls = StepClockedFERN if arch == "step_clocked" else FERNv5DualBankLM
        m = cls(
            kv_mode=kv_map[arch], w_draft=256, measure_norm=(arch != "fern_no_ln2"), use_flex_dual_bank=use_flex,
            jepa_dim=None, vocab_size=c["vocab"], d_model=c["d_model"], n_heads=c["n_heads"],
            n_kv_heads=c["n_kv_heads"], d_ff=c["d_ff"], core_d_ff=c["core_d_ff"], conv_k=4,
            n_prelude=c["n_prelude"], n_core_layers=c["n_core"], n_coda=c["n_coda"],
            core_pos_enc="hybrid_damped_rope", router_mode="dense_all", tbptt_steps=0,
            aux_obj="none", core_init_scale=1.5, init_wh_scale=0.25,
        )
    return m.to(device), c


def build_optimizer(model: nn.Module, lr: float) -> SemanticMuonV4:
    opt = SemanticMuonV4(model, lr=lr, muon_lr_mult=2.0, weight_decay=0.05, wh_in_muon=False)
    wh = getattr(model, "core_wh", None)
    if wh is not None:
        wh_p = wh.weight
        for pg in opt.param_groups:
            pg["params"] = [p for p in pg["params"] if p is not wh_p]
        opt.add_param_group(
            {
                "params": [wh_p], "lr": lr, "lr_mult": 1.0, "weight_decay": 0.003,
                "use_muon": False, "betas": (0.9, 0.95), "eps": 1e-8, "group_name": "adam_wh_mild",
            }
        )
    return opt


def _clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip torch.compile `._orig_mod.` markers so eval/export checkpoints load cleanly without compile."""
    return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in sd.items()}


class _PortableModelState:
    """State-dict adapter so gpuhub checkpoints load cleanly whether `--compile` is enabled or not."""

    def __init__(self, raw_model: nn.Module):
        self.raw = raw_model

    def state_dict(self) -> dict[str, torch.Tensor]:
        return _clean_state_dict(self.raw.state_dict())

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        clean_in = _clean_state_dict(sd)
        target_keys = list(self.raw.state_dict().keys())
        remapped = {k: clean_in[k.replace("._orig_mod.", ".").replace("_orig_mod.", "")] for k in target_keys}
        self.raw.load_state_dict(remapped)


class _TrainStepModule(nn.Module):
    """DDP-wrappable forward+loss module so NCCL gradient AllReduce fires on every synchronized microstep."""

    def __init__(self, raw_model: nn.Module, arch: str, reg: str, lam: float):
        super().__init__()
        self.raw = raw_model
        self.arch = arch
        self.reg = reg
        self.lam = lam

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        think_steps: int,
        use_grad_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return forward_loss(self.raw, self.arch, self.reg, self.lam, x, y, think_steps, use_grad_ckpt)


class StageShardSampler:
    """Deterministic sequential + rank-sharded sampler over uint16 stage1.bin & stage2.bin."""

    def __init__(self, data_dir: Path, seq_len: int, rank: int, world_size: int):
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.s1 = np.memmap(data_dir / "stage1.bin", dtype=np.uint16, mode="r")
        self.s2 = np.memmap(data_dir / "stage2.bin", dtype=np.uint16, mode="r")

    def sample(self, stage: int, batch_size: int, step_idx: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        arr = self.s1 if stage == 1 else self.s2
        span = self.seq_len + 1
        max_start = len(arr) - span
        assert max_start > 0, f"Shard too short ({len(arr)}) for seq_len={self.seq_len}"
        stride = batch_size * self.world_size
        base = (step_idx * stride + self.rank * batch_size) * self.seq_len
        xs, ys = [], []
        for i in range(batch_size):
            pos = (base + i * self.seq_len) % max_start
            chunk = np.asarray(arr[pos : pos + span], dtype=np.int64)
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        xt = torch.from_numpy(np.stack(xs))
        yt = torch.from_numpy(np.stack(ys))
        if device.type == "cuda":
            xt = xt.pin_memory()
            yt = yt.pin_memory()
        return xt.to(device, non_blocking=True), yt.to(device, non_blocking=True)


def _atomic_save(blob: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _compile_blocks(model: nn.Module) -> None:
    """Compile inner transformer blocks while keeping outer loop control eager (zero Dynamo churn)."""
    if hasattr(model, "prelude"):
        for i, blk in enumerate(model.prelude):
            model.prelude[i] = torch.compile(blk)
    if hasattr(model, "coda"):
        for i, blk in enumerate(model.coda):
            model.coda[i] = torch.compile(blk)
    if hasattr(model, "rec_layers"):
        # Fuse full Core pre-attn (RMSNorm+QKV+QKNorm+cached RoPE+scale) & post-attn (wo+res+RMSNorm+SwiGLU)
        # around the fused Triton FlexAttention kernel while preserving 100% identical state_dict keys.
        for blk in model.rec_layers:
            if hasattr(blk, "pre_attn_qkv") and hasattr(blk, "post_attn_ffn"):
                blk._compiled_pre_attn = torch.compile(blk.pre_attn_qkv)
                blk._compiled_post_attn = torch.compile(blk.post_attn_ffn)
            elif hasattr(blk, "mlp"):
                blk.mlp = torch.compile(blk.mlp)
    if hasattr(model, "core_layers"):
        for i, blk in enumerate(model.core_layers):
            model.core_layers[i] = torch.compile(blk)
    if hasattr(model, "layers"):
        for i, blk in enumerate(model.layers):
            model.layers[i] = torch.compile(blk)


def _fern_entry_state(raw_model: nn.Module, ht: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
    """Exact entry operator matching `FERNv5DualBankLM._step_rec` for per-layer checkpointing."""
    if raw_model.kv_mode == "frozen_kv":
        ht_c = ht.to(xb.dtype) if ht.dtype != xb.dtype else ht
        return raw_model._compose_core_entry(ht_c, xb)
    if getattr(raw_model, "state_mix", "anchor") == "cum_norm":
        return raw_model._compose_core_entry(ht, xb)
    from fern_v5_dualbank import _rms_norm_f32, _rms_val_f32

    r0 = _rms_val_f32(xb).detach()
    u = _rms_norm_f32(ht)
    if getattr(raw_model, "wh_param", "free") == "free":
        return xb + r0 * raw_model.core_wh(u)
    w_eff = raw_model.effective_wh_matrix().to(u.dtype)
    return xb + r0 * F.linear(u, w_eff)


def _forward_fern_ckpt(
    raw_model: nn.Module, x: torch.Tensor, think_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-layer activation checkpointing for FERN (Prelude + Step 1 + Rec steps + Coda).

    Mathematically identical to uncheckpointed forward/backward while cutting peak activation
    activation memory across repeated core passes so multi-step unrolling fits comfortably on a single GPU.
    ~17 GB @ MB=16), enabling full MB=16 training on 40 GB A100 GPUs.
    """
    # 1) Prelude (per-layer ckpt)
    h_pre = raw_model.tok_emb(x)
    if raw_model.short_conv is not None:
        h_pre, _ = raw_model.short_conv(h_pre, None)
    for lyr in raw_model.prelude:
        h_pre, _ = grad_ckpt(lyr, h_pre, use_reentrant=False)
    x0 = raw_model.pre_core_norm(h_pre) if raw_model.pre_core_norm is not None else h_pre

    scales = [l.precompute_scales(x0.dtype) for l in raw_model.rec_layers]
    markov = getattr(raw_model, "core_variant", "") == "v4_markov_skip"

    # 2) Core Step 1 + Bank 1 KV build (per-layer ckpt; returns k_i, v_i as explicit grad outputs)
    kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
    h1 = x0
    for i, layer in enumerate(raw_model.rec_layers):
        sc_i = scales[i]

        def _first_blk(h_in: torch.Tensor, _l=layer, _sc=sc_i) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if not markov and hasattr(_l, "first_pass_fused"):
                h_o, kv_i = _l.first_pass_fused(h_in, _sc)
            else:
                kv_i = _l.build_kv(h_in, None)
                h_o = _l.block_forward(h_in, kv_i, orig_pos=None, scales=_sc, markov_overwrite=markov)
            return h_o, kv_i[0], kv_i[1]

        h1, k_i, v_i = grad_ckpt(_first_blk, h1, use_reentrant=False)
        kvs.append((k_i, v_i))
    if getattr(raw_model, "step_out_norm", None) is not None:
        h1 = raw_model.step_out_norm(h1)

    # 3) Core Steps 2..T (per-layer ckpt instead of 12-layer whole-step ckpt)
    cur = h1
    is_step_clk = isinstance(raw_model, StepClockedFERN)
    is_frozen = raw_model.kv_mode == "frozen_kv"
    for s_i in range(think_steps - 1):
        h_in_step = cur
        if is_step_clk:
            idx_c = min(int(s_i), raw_model.step_clock.num_embeddings - 1)
            clock = raw_model.step_clock.weight[idx_c].to(dtype=cur.dtype).view(1, 1, -1)
            h_in_step = cur + clock
        s_cur = _fern_entry_state(raw_model, h_in_step, x0)
        for i, layer in enumerate(raw_model.rec_layers):
            ke, ve = kvs[i]
            sc_i = scales[i]
            if is_frozen:
                def _rec_frozen(z_in: torch.Tensor, k_e: torch.Tensor, v_e: torch.Tensor, _l=layer, _sc=sc_i) -> torch.Tensor:
                    return _l.block_forward(z_in, (k_e, v_e), orig_pos=None, scales=_sc, markov_overwrite=markov)

                s_cur = grad_ckpt(_rec_frozen, s_cur, ke, ve, use_reentrant=False)
            else:
                def _rec_dual(z_in: torch.Tensor, k_e: torch.Tensor, v_e: torch.Tensor, _l=layer, _i=i, _sc=sc_i) -> torch.Tensor:
                    return raw_model._dual_bank_step_layer_dense(_l, _i, z_in, (k_e, v_e), _sc)

                s_cur = grad_ckpt(_rec_dual, s_cur, ke, ve, use_reentrant=False)
        if is_frozen and getattr(raw_model, "step_out_norm", None) is not None:
            s_cur = raw_model.step_out_norm(s_cur)
        cur = s_cur

    # 4) Coda (per-layer ckpt)
    z_c = cur
    for lyr in raw_model.coda:
        z_c, _ = grad_ckpt(lyr, z_c, use_reentrant=False)
    z_hi = raw_model.out_norm(z_c)
    return h1, cur, z_hi


def _touch_unused_recurrent_params(raw_model: nn.Module, loss: torch.Tensor) -> torch.Tensor:
    """Zero-value, zero-gradient parameter touch so DDP can run with `find_unused_parameters=False` on all T steps."""
    zero = loss.new_zeros(())
    for attr in ("core_wh", "core_h_norm", "core_wx", "step_clock", "adapt_h", "router_head"):
        mod = getattr(raw_model, attr, None)
        if mod is not None:
            for p in mod.parameters():
                if p.requires_grad:
                    zero = zero + 0.0 * p.sum()
    return loss + zero


def forward_loss(
    raw_model: nn.Module,
    arch: str,
    reg: str,
    lam: float,
    x: torch.Tensor,
    y: torch.Tensor,
    think_steps: int,
    use_grad_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if arch == "dense":
        if use_grad_ckpt and torch.is_grad_enabled():
            h = raw_model.tok_emb(x)
            h, _ = raw_model.short_conv(h)
            for lyr in raw_model.layers:
                h, _ = grad_ckpt(lyr, h, use_reentrant=False)
            h = raw_model.out_norm(h)
        else:
            h = raw_model(x, return_hidden_only=True)
        loss = chunked_linear_cross_entropy_v4(h, raw_model.lm_head.weight, y, chunk_size=4096)
        return loss, loss.detach()

    if arch in ("huginn", "ouro"):
        if arch == "huginn":
            x0, _, _ = raw_model.encode_prelude(x)
            cur = torch.zeros_like(x0)
            h1 = None
            for step_i in range(think_steps):
                if use_grad_ckpt and (cur.requires_grad or x0.requires_grad):
                    cur = grad_ckpt(raw_model._step_core, cur, x0, use_reentrant=False)
                else:
                    cur = raw_model._step_core(cur, x0)
                if step_i == 0:
                    h1 = cur
        else:
            cur = raw_model.encode_stem(x)
            h1 = None
            for step_i in range(think_steps):
                if use_grad_ckpt and cur.requires_grad:
                    cur = grad_ckpt(raw_model._step_core, cur, use_reentrant=False)
                else:
                    cur = raw_model._step_core(cur)
                if step_i == 0:
                    h1 = cur
        assert h1 is not None
        z_hi, _ = raw_model._run_coda(cur, return_hidden_only=True)
        l_ntp = chunked_linear_cross_entropy_v4(z_hi, raw_model.lm_head.weight, y, chunk_size=4096)
        loss = l_ntp
        if think_steps > 1:
            with torch.no_grad():
                z1_ng, _ = raw_model._run_coda(h1.detach(), return_hidden_only=True)
                l1_det = chunked_linear_cross_entropy_v4(z1_ng, raw_model.lm_head.weight, y, chunk_size=4096)
            loss = loss + 0.05 * F.relu(l_ntp - l1_det)
        if torch.is_grad_enabled():
            loss = _touch_unused_recurrent_params(raw_model, loss)
        return loss, l_ntp.detach()

    if isinstance(raw_model, StepClockedFERN):
        raw_model._cur_clock_step = 0
    if use_grad_ckpt and torch.is_grad_enabled():
        h1, cur, z_hi = _forward_fern_ckpt(raw_model, x, think_steps)
    else:
        x0, _, _, _ = raw_model.encode_prelude(x)
        scales = [l.precompute_scales(x0.dtype) for l in raw_model.rec_layers]
        h1, kvs = raw_model._first_pass_and_build_kvs(x0, None, scales)
        cur = h1
        for s_i in range(think_steps - 1):
            if isinstance(raw_model, StepClockedFERN):
                cur = raw_model._step_rec_at(s_i, cur, x0, kvs, scales, orig_pos=None)
            else:
                cur = raw_model._step_rec(cur, x0, kvs, scales, orig_pos=None)
        z_hi, _ = raw_model._run_coda(cur, return_hidden_only=True)
    l_ntp = chunked_linear_cross_entropy_v4(z_hi, raw_model.lm_head.weight, y, chunk_size=4096)

    loss = l_ntp
    if think_steps > 1:
        with torch.no_grad():
            z1_ng, _ = raw_model._run_coda(h1.detach(), return_hidden_only=True)
            l1_det = chunked_linear_cross_entropy_v4(z1_ng, raw_model.lm_head.weight, y, chunk_size=4096)
        loss = loss + 0.05 * F.relu(l_ntp - l1_det)
    if reg == "resreg" and lam > 0.0:
        l_reg = resreg_loss(h1, hT=(cur if think_steps > 1 else None), mode="resreg_pure", base_w=0.5, innov_w=0.5)
        loss = loss + lam * l_reg
    if torch.is_grad_enabled():
        loss = _touch_unused_recurrent_params(raw_model, loss)
    return loss, l_ntp.detach()


def _gpu_peak_tflops() -> float:
    if not torch.cuda.is_available():
        return 1.0
    n = torch.cuda.get_device_name(0).upper()
    if "H200" in n or "H100" in n: return 989.0
    if "A100" in n: return 312.0
    if "A6000" in n: return 155.0
    if "L4" in n or "G4" in n: return 242.0
    return 250.0


def run_mfu_bench(args: argparse.Namespace, device: torch.device, rank: int, world_size: int, ddp: bool) -> None:
    """Fast synthetic-data multi-GPU MFU & VRAM benchmark for 125M."""
    peak_tf = _gpu_peak_tflops() * world_size
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    t_sched = [1] * 13 + [2] * 4 + [4] * 3
    results = []

    configs = [
        ("125M", "dense", True, 16, False, 1),
        ("125M", "fern", True, 16, True, 2),
        ("125M", "fern", True, 16, False, 4),
    ]
    for scale, arch, do_comp, B, do_ckpt, ckpt_min_t in configs:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        try:
            raw_m, c = build_model(arch, scale, use_flex=(device.type == "cuda"), device=device)
            if do_comp and device.type == "cuda":
                _compile_blocks(raw_m)
            step_mod: nn.Module = _TrainStepModule(raw_m, arch, "none", 0.0)
            m: nn.Module = DDP(step_mod, device_ids=[device.index], find_unused_parameters=False) if ddp else step_mod
            opt = build_optimizer(raw_m, c["lr"])
            L = c["seq_len"]
            xb = torch.randint(1, 50000, (B, L), device=device)
            yb = torch.randint(1, 50000, (B, L), device=device)
            tot_p = sum(p.numel() for p in raw_m.parameters())
            core_p = sum(p.numel() for p in raw_m.rec_layers.parameters()) if arch != "dense" else 0
            # warmup
            for Tw in ((1, 1) if arch == "dense" else (1, 2, 4)):
                opt.zero_grad(set_to_none=True)
                with amp:
                    loss, _ = m(xb, yb, Tw, do_ckpt and (Tw >= ckpt_min_t))
                loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            seq = [1] * 10 if arch == "dense" else t_sched
            fl_tot = 0.0
            for Ts in seq:
                opt.zero_grad(set_to_none=True)
                with amp:
                    loss, _ = m(xb, yb, Ts, do_ckpt and (Ts >= ckpt_min_t))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_m.parameters(), 1.0)
                opt.step()
                toks = B * L * world_size
                if arch == "dense":
                    fl_tot += toks * (6.0 * tot_p + 6.0 * c["dense_layers"] * L * c["d_model"])
                else:
                    ex = Ts - 1
                    nt = c["n_prelude"] + c["n_core"] + c["n_coda"]
                    fl_tot += toks * (6.0 * (tot_p + ex * core_p) + 6.0 * (nt * L + ex * c["n_core"] * (L + 256)) * c["d_model"])
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = (len(seq) * B * L * world_size) / dt
            tf = (fl_tot / dt) / 1e12
            mfu = 100.0 * tf / peak_tf
            vram = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
            target_b = 2.0 if (scale == "125M" and arch != "dense") else (2.5 if scale == "125M" else (12.0 if arch != "dense" else 15.7))
            hrs = round((target_b * 1e9 / tps) / 3600.0, 2)
            row = {
                "scale": scale, "arch": arch, "compile": do_comp, "B": B, "grad_ckpt": do_ckpt, "ckpt_min_T": ckpt_min_t,
                "world": world_size, "tok_per_sec": round(tps, 1), "tflops": round(tf, 1),
                "mfu_pct": round(mfu, 1), "vram_gb": vram, "est_hours_full": hrs,
            }
            results.append(row)
            if rank == 0:
                print(
                    f"  [MFU {scale} {arch:5s} comp={int(do_comp)} B={B:2d} ckpt={int(do_ckpt)}(T>={ckpt_min_t})] "
                    f"{tps:9,.0f} tok/s | {tf:5.1f} TFLOPS ({mfu:4.1f}% MFU) | VRAM={vram:5.2f}GB | est({target_b}B)={hrs:.2f}h",
                    flush=True,
                )
            del raw_m, m, opt
        except Exception as exc:
            if rank == 0:
                print(f"  [FAIL {scale} {arch} comp={int(do_comp)} B={B} ckpt={int(do_ckpt)}(T>={ckpt_min_t})] {exc}", flush=True)
            results.append({"scale": scale, "arch": arch, "compile": do_comp, "B": B, "grad_ckpt": do_ckpt, "ckpt_min_T": ckpt_min_t, "error": str(exc)[:200]})
    if rank == 0:
        out_p = Path(args.out_dir) / "mfu_bench.json"
        _atomic_write_json({"gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", "world": world_size, "results": results}, out_p)
        print(f"[MFU BENCH DONE] saved -> {out_p}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="FERN 125M Trainer")
    p.add_argument("--scale", choices=("smoke", "125M"), default="125M")
    p.add_argument("--arch", choices=("fern", "fern_no_ln2", "dense", "frozen_kv", "full_kv", "step_clocked", "huginn", "ouro"), default="fern")
    p.add_argument("--reg", choices=("none", "resreg"), default="none")
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--total-tokens", type=int, default=0)
    p.add_argument("--stage1-frac", type=float, default=0.80)
    p.add_argument("--milestone-tokens", type=int, default=0)
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--grad-accum", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every-min", type=float, default=5.0, help="gpuhub atomic checkpoint cadence in minutes")
    p.add_argument("--save-every-steps", type=int, default=500, help="Standalone (non-gpuhub) atomic ckpt_latest.pt cadence in steps (0=disable)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--ckpt-min-T", type=int, default=1, help="Enable per-layer grad_ckpt only when T_step >= ckpt_min_T (e.g., 2 on A100-40G MB=8, 4 on A100-80G MB=16)")
    p.add_argument("--resume", type=str, default="", help="Optional manual checkpoint path outside gpuhub")
    p.add_argument("--bench-mfu", action="store_true", help="Run synthetic MFU/VRAM calibration suite and exit")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ and not args.cpu
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size = 0, 1
        device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if args.bench_mfu:
        run_mfu_bench(args, device, rank, world_size, ddp)
        if ddp:
            dist.destroy_process_group()
        return

    assert args.data_dir, "--data-dir is required unless --bench-mfu is set"
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    rng_t = random.Random(9000 + args.seed)  # identical T_step across all DDP ranks

    raw_model, preset = build_model(args.arch, args.scale, use_flex=(device.type == "cuda"), device=device)
    if args.compile and device.type == "cuda":
        _compile_blocks(raw_model)

    seq_len = args.seq_len or preset["seq_len"]
    micro_batch = args.micro_batch or preset["micro_batch"]
    grad_accum = args.grad_accum or preset["grad_accum"]
    lr = args.lr or preset["lr"]
    total_tokens = args.total_tokens or preset["total_tokens"]
    tokens_per_step = micro_batch * seq_len * grad_accum * world_size
    total_steps = max(1, math.ceil(total_tokens / tokens_per_step))
    stage1_steps = int(round(total_steps * args.stage1_frac))

    opt = build_optimizer(raw_model, lr=lr)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Preemption / window-close / --drill state management via gpuhub.py (falls back cleanly if absent)
    extra_state: dict[str, Any] = {"seen_tokens": 0, "milestone_saved": False, "rng_t_state": rng_t.getstate(), "log": []}
    portable_model = _PortableModelState(raw_model)
    if gpuhub is not None and not args.resume:
        gh_state = gpuhub.resume(model=portable_model, optimizer=opt, extra=extra_state, every_min=args.save_every_min)
        if gh_state.resumed and "rng_t_state" in gh_state.extra:
            rng_t.setstate(gh_state.extra["rng_t_state"])
        start_step = gh_state.step
        gpuhub.progress(start_step)
    else:
        gh_state = None
        start_step = 0
        if args.resume:
            blob = torch.load(args.resume, map_location=device, weights_only=False)
            portable_model.load_state_dict(blob["model"])
            if "opt" in blob:
                opt.load_state_dict(blob["opt"])
            start_step = int(blob["step"])
            extra_state["seen_tokens"] = int(blob["seen_tokens"])
            extra_state["milestone_saved"] = bool(blob.get("milestone_saved", False))
            if "rng_t_state" in blob:
                rng_t.setstate(blob["rng_t_state"])

    step_mod: nn.Module = _TrainStepModule(raw_model, args.arch, args.reg, args.lam)
    model: nn.Module = (
        DDP(step_mod, device_ids=[device.index], find_unused_parameters=False) if ddp else step_mod
    )
    sampler = StageShardSampler(Path(args.data_dir), seq_len=seq_len, rank=rank, world_size=world_size)
    tot_params = sum(p.numel() for p in raw_model.parameters())
    non_emb = tot_params - raw_model.tok_emb.weight.numel()

    if rank == 0:
        print(
            f"[FERN-TRAIN] scale={args.scale} arch={args.arch} reg={args.reg}(lam={args.lam}) "
            f"params={tot_params/1e6:.2f}M (non_emb={non_emb/1e6:.2f}M) world={world_size} "
            f"B={micro_batch}x{grad_accum} L={seq_len} tok/step={tokens_per_step:,} "
            f"steps={start_step}/{total_steps:,} compile={args.compile} ckpt={args.grad_ckpt}",
            flush=True,
        )

    t_pool = (1,) * 13 + (2,) * 4 + (4,) * 3
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    t0 = time.perf_counter()
    start_tokens = int(extra_state["seen_tokens"])
    step_iter = gh_state.steps(total_steps) if gh_state is not None else range(start_step, total_steps)

    for step0 in step_iter:
        step = step0 + 1
        frac = step / float(total_steps)
        if frac < 0.02:
            lr_mult = max(0.05, frac / 0.02)
        elif frac <= args.stage1_frac:
            lr_mult = 1.0
        else:
            prog = (frac - args.stage1_frac) / max(1e-6, 1.0 - args.stage1_frac)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"] * lr_mult

        stage = 1 if step <= stage1_steps else 2
        T_step = 1 if args.arch == "dense" else int(rng_t.choice(t_pool))
        model.train()
        opt.zero_grad(set_to_none=True)
        ntp_acc = torch.zeros((), device=device, dtype=torch.float32)
        use_ckpt_step = bool(args.grad_ckpt and (T_step >= args.ckpt_min_T))

        for micro in range(grad_accum):
            xm, ym = sampler.sample(stage, micro_batch, step0 * grad_accum + micro, device)
            sync_ctx = model.no_sync() if (ddp and micro < grad_accum - 1) else torch.enable_grad()
            with sync_ctx, amp:
                loss, l_ntp_t = model(xm, ym, T_step, use_ckpt_step)
                (loss / float(grad_accum)).backward()
            ntp_acc = ntp_acc + l_ntp_t.float() / float(grad_accum)

        gnorm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt.step()
        extra_state["seen_tokens"] = int(extra_state["seen_tokens"]) + tokens_per_step
        extra_state["rng_t_state"] = rng_t.getstate()
        seen_tokens = int(extra_state["seen_tokens"])

        need_log = (rank == 0 and (step % args.log_every == 0 or step == 1 or step == total_steps))
        if gpuhub is not None or need_log:
            ntp_sum = float(ntp_acc.item())
        else:
            ntp_sum = 0.0

        if gpuhub is not None:
            gpuhub.progress(step, loss=ntp_sum)

        if need_log:
            gnorm = float(gnorm_t.item())
            dt = max(1e-3, time.perf_counter() - t0)
            tps = max(0, seen_tokens - start_tokens) / dt
            row = {
                "step": step, "stage": stage, "T": T_step, "tokens": seen_tokens,
                "ntp_loss": round(ntp_sum, 4), "gnorm": round(gnorm, 3),
                "lr": round(lr * lr_mult, 6), "tok_per_sec": round(tps, 1),
            }
            extra_state["log"].append(row)
            print(
                f"  step {step:6d}/{total_steps} [S{stage} T={T_step}] tok={seen_tokens/1e6:7.2f}M "
                f"ntp={ntp_sum:.4f} gnorm={gnorm:.2f} tps={tps:,.0f}",
                flush=True,
            )
            _atomic_write_json(
                {"args": vars(args), "total_params": tot_params, "non_emb_params": non_emb,
                 "seen_tokens": seen_tokens, "log": extra_state["log"][-200:]},
                out_dir / "train_summary.json",
            )

        if rank == 0 and gpuhub is None and args.save_every_steps > 0 and (step % args.save_every_steps == 0) and step < total_steps:
            lp = out_dir / "ckpt_latest.pt"
            _atomic_save(
                {"model": _clean_state_dict(raw_model.state_dict()), "opt": opt.state_dict(),
                 "step": step, "seen_tokens": seen_tokens, "milestone_saved": bool(extra_state["milestone_saved"]),
                 "rng_t_state": rng_t.getstate(), "args": vars(args)},
                lp,
            )
            print(f"  [CKPT SAVED] {lp} (step={step}, tok={seen_tokens:,})", flush=True)

        if rank == 0 and args.milestone_tokens > 0 and not extra_state["milestone_saved"] and seen_tokens >= args.milestone_tokens:
            mp = out_dir / f"ckpt_milestone_{args.milestone_tokens // 1_000_000}M.pt"
            _atomic_save(
                {"model": _clean_state_dict(raw_model.state_dict()), "opt": opt.state_dict(),
                 "step": step, "seen_tokens": seen_tokens, "milestone_saved": True, "args": vars(args)},
                mp,
            )
            extra_state["milestone_saved"] = True
            print(f"  [MILESTONE SAVED] {mp} ({seen_tokens:,} tok)", flush=True)

    if rank == 0:
        _atomic_save(
            {"model": _clean_state_dict(raw_model.state_dict()), "opt": opt.state_dict(),
             "step": total_steps, "seen_tokens": int(extra_state["seen_tokens"]),
             "milestone_saved": bool(extra_state["milestone_saved"]), "args": vars(args)},
            out_dir / "ckpt_final.pt",
        )
        _atomic_write_json(
            {"args": vars(args), "total_params": tot_params, "non_emb_params": non_emb,
             "seen_tokens": int(extra_state["seen_tokens"]), "wall_sec": round(time.perf_counter() - t0, 1),
             "log": extra_state["log"]},
            out_dir / "train_summary.json",
        )
        print(f"[TRAIN DONE] saved -> {out_dir / 'ckpt_final.pt'}", flush=True)

    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
