"""Fast CPU invariant tests for FERN (zero-homogeneity, -ln 2 measure conservation, causality)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import DenseMatchedLM, FERNv5DualBankLM, HuginnStyleLoopedLM, OuroStyleLoopedLM  # noqa: E402
from src.fern_v5_dualbank import _rms_norm_f32, _rms_val_f32  # noqa: E402


def _make_tiny_fern() -> FERNv5DualBankLM:
    torch.manual_seed(0)
    model = FERNv5DualBankLM(
        kv_mode="dual_bank_live",
        w_draft=8,
        measure_norm=True,
        use_flex_dual_bank=False,
        jepa_dim=None,
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        core_d_ff=96,
        conv_k=4,
        n_prelude=1,
        n_core_layers=2,
        n_coda=1,
        core_pos_enc="hybrid_damped_rope",
        router_mode="dense_all",
        tbptt_steps=0,
        aux_obj="none",
    )
    model.eval()
    return model


def test_zero_homogeneous_anchor_invariance() -> None:
    """Scaling incoming hidden state h_t by any alpha > 0 leaves s_t identical."""
    m = _make_tiny_fern()
    x0 = torch.randn(2, 16, 64)
    h = torch.randn(2, 16, 64)
    assert m.core_wh is not None
    s_ref = x0 + _rms_val_f32(x0).detach() * m.core_wh(_rms_norm_f32(h))
    for alpha in (0.5, 2.0, 10.0):
        s_scaled = x0 + _rms_val_f32(x0).detach() * m.core_wh(_rms_norm_f32(alpha * h))
        assert torch.allclose(s_ref, s_scaled, atol=2e-5, rtol=1e-5), f"Failed for alpha={alpha}"


def test_ln2_measure_conservation_at_fixed_point() -> None:
    """At s_t = x_0, dual-bank attention with c = -ln 2 equals single-bank attention identically."""
    torch.manual_seed(42)
    B, H, L, D = 1, 2, 24, 16
    W = 8
    q = torch.randn(B, H, L, D)
    k = torch.randn(B, H, L, D)
    v = torch.randn(B, H, L, D)
    scale = 1.0 / math.sqrt(D)

    pos = torch.arange(L)
    causal = pos[:, None] >= pos[None, :]
    in_win = causal & ((pos[:, None] - pos[None, :]) < W)

    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    s0 = scores.masked_fill(~causal, float("-inf"))
    out0 = torch.matmul(torch.softmax(s0, dim=-1), v)

    # Dual-bank concatenation at fixed point (Bank 2 == Bank 1 inside window)
    c_exact = -math.log(2.0)
    s_b1 = s0 + torch.where(in_win, c_exact, 0.0)
    s_b2 = scores.masked_fill(~in_win, float("-inf")) + c_exact
    s_cat = torch.cat([s_b1, s_b2], dim=-1)
    v_cat = torch.cat([v, v], dim=-2)
    out_db_exact = torch.matmul(torch.softmax(s_cat, dim=-1), v_cat)

    assert torch.allclose(out0, out_db_exact, atol=1e-6, rtol=1e-5)

    # Without -ln 2 (c = 0), distant context is strictly distorted for positions q >= W
    s_cat_zero = torch.cat([s0, scores.masked_fill(~in_win, float("-inf"))], dim=-1)
    out_db_zero = torch.matmul(torch.softmax(s_cat_zero, dim=-1), v_cat)
    err_zero = (out0[:, :, W:, :] - out_db_zero[:, :, W:, :]).abs().max().item()
    assert err_zero > 1e-2, f"Expected substantial distortion at c=0, got {err_zero}"


def test_causal_blindness_and_multi_depth_forward() -> None:
    """Future token edits cannot alter earlier logits across multiple recurrent passes."""
    m = _make_tiny_fern()
    x1 = torch.randint(0, 256, (1, 16))
    x2 = x1.clone()
    x2[0, 10:] = (x2[0, 10:] + 13) % 256

    with torch.no_grad():
        out1 = m(x1, think_steps=4)
        out2 = m(x2, think_steps=4)
    assert torch.allclose(out1[:, :10, :], out2[:, :10, :], atol=1e-5, rtol=1e-5)

    # Constant O(L + W) analytical KV memory invariance across T
    assert m.analytical_kv_mb(2048, 4) == m.analytical_kv_mb(2048, 32768)

    # Multi-depth backward smoke check
    m.train()
    hm = m.forward_multi_depth(x1, depths=(1, 3))
    loss = hm[3].float().pow(2).mean() + 0.25 * hm[1].float().pow(2).mean()
    loss.backward()
    assert m.core_wh is not None and m.core_wh.weight.grad is not None
    assert float(m.core_wh.weight.grad.abs().sum()) > 0.0
