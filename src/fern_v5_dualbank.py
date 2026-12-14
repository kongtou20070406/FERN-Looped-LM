"""FERN-v5 Dual-Bank O(L) Live-Draft Recurrent LM (Minimal 2-Line Time-Homogeneous Core).

Unifies the two empirically verified mechanisms into ONE parameter-free 2-line recurrent equation
(ZERO extra parameters vs FERN-v4.2, ZERO step clocks, ZERO external halting gates, ZERO intermediate labels):

    s_t     = x0 + rms(x0).detach() * W_h(RMSNorm(h_t))
    h_{t+1} = Core(s_t; KV = [KV_E || KV_live(s_t)_{<=W_draft}])

where:
  - Bank 1 `KV_E`           : Read-Only Frozen Evidence written once at t=0 (`1x O(L)` across all tokens `0..q`).
  - Bank 2 `KV_live(s_t)`   : In-Place Overwritten Sliding-Window Live Draft (`O(W_draft)` over `max(0, q-W+1)..q`,
                              holding total KV strictly at `1.04x` Dense for ALL `T=2..64..inf`!).

Supports 3 exact apples-to-apples recurrent modes inside the identical `2P + 2C + 2D` macro-skeleton:
  - `frozen_kv`      : Pure `1.00x O(L)` Frozen-KV FERN-v4.2 baseline (no live Bank 2).
  - `full_kv_loop`   : Standard `O(T*L)` Full-KV LoopLM (Ouro / Closing the Loop rival; KV scales linearly with T).
  - `dual_bank_live` : [OURS] Strict `O(L)` Dual-Bank In-Place Live-Draft (`[KV_E || KV_live(s_t)_{<=W_draft}]`).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
from torch import nn
from torch.nn import functional as F

_HERE = Path(__file__).resolve().parent
_CAND_PARENTS = [_HERE.parent, _HERE / "experiments" / "20261204_s4_recurrent_lm_17m", _HERE.parent / "experiments" / "20261204_s4_recurrent_lm_17m"]
for _root in _CAND_PARENTS:
    for _sub in ("fern_v4_2_stage", "fern_v4_stage", "a100_scaling_kit/src"):
        _p = _root / _sub
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

from fern_v4 import _apply_rope_nobreak, _get_causal_block_mask, _get_dense_alibi_flex_fn  # noqa: E402
from fern_v4_2 import FERNv42LM  # noqa: E402
from s4_model import _join_heads, _split_heads  # noqa: E402


_DUAL_BANK_FLEX_CACHE: dict[tuple[int, int, bool, bool], object] = {}


def _get_dual_bank_flex_fn(seq_len: int, w_draft: int, has_alibi: bool, measure_norm: bool):
    """Dedicated zero-recompile compiled FlexAttention per `(L, w_draft, has_alibi, measure_norm)`."""
    key = (int(seq_len), int(w_draft), bool(has_alibi), bool(measure_norm))
    fn = _DUAL_BANK_FLEX_CACHE.get(key)
    if fn is None:
        try:
            from torch.nn.attention.flex_attention import flex_attention
        except Exception:
            return None
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        L_i = int(seq_len)
        w_d = int(w_draft)
        ln2 = math.log(2.0)

        def _run(q, k, v, alphas, bm, enable_gqa: bool):
            if has_alibi or measure_norm:
                def db_score_mod(score, b, h, q_idx, kv_idx):
                    k_pos = torch.where(kv_idx < L_i, kv_idx, kv_idx - L_i)
                    dist = (q_idx - k_pos).to(torch.float32)
                    s = score - alphas[h] * dist if has_alibi else score
                    if measure_norm:
                        s = torch.where(dist < w_d, s - ln2, s) if w_d > 0 else (s - ln2)
                    return s

                return flex_attention(q, k, v, score_mod=db_score_mod, block_mask=bm, enable_gqa=enable_gqa)
            return flex_attention(q, k, v, block_mask=bm, enable_gqa=enable_gqa)

        fn = torch.compile(_run)
        _DUAL_BANK_FLEX_CACHE[key] = fn
    return fn


def _get_dual_bank_block_mask(seq_len: int, w_draft: int, device: torch.device):
    """Cached FlexAttention BlockMask for Dual-Bank `[KV_E (0..L-1) || KV_live (L..2L-1)]`."""
    cache = getattr(_get_dual_bank_block_mask, "_cache", None)
    if cache is None:
        cache = {}
        setattr(_get_dual_bank_block_mask, "_cache", cache)
    key = (str(device), int(seq_len), int(w_draft))
    bm = cache.get(key)
    if bm is None:
        from torch.nn.attention.flex_attention import create_block_mask

        L = int(seq_len)
        W = int(w_draft)

        def dual_mask(b, h, q_idx, kv_idx):
            b1 = (kv_idx < L) & (kv_idx <= q_idx)
            if W > 0:
                b2 = (kv_idx >= L) & (kv_idx <= (L + q_idx)) & ((L + q_idx - kv_idx) < W)
            else:
                b2 = (kv_idx >= L) & (kv_idx <= (L + q_idx))
            return b1 | b2

        bm = create_block_mask(dual_mask, B=None, H=None, Q_LEN=L, KV_LEN=2 * L, device=device)
        cache[key] = bm
    return bm


def _rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _rms_val_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x.float().square().mean(dim=-1, keepdim=True).add(eps).sqrt().to(x.dtype)


def sigreg_isotropic_loss(
    h: torch.Tensor,
    n_proj: int = 64,
    max_tokens: int = 1024,
) -> torch.Tensor:
    """Zero-param O(N) LeJEPA SIGReg (Balestriero & LeCun, arXiv:2511.08544) on RMS-normalized states.

    Matches 1D random projections of `RMSNorm(h)` to `N(0, 1)` via the Epps-Pulley characteristic-function test.
    O(d)-rotation invariant: prevents rank collapse & enforces C1 manifold closure `F(M) subseteq M`
    without suppressing rotational group dynamics (`D_4/S_4/A_5`) or fighting residual stream norm.
    """
    z = _rms_norm_f32(h).float().reshape(-1, h.size(-1))
    n = z.size(0)
    if n < 8:
        return h.new_zeros((), dtype=torch.float32)
    if n > max_tokens:
        idx = torch.randperm(n, device=h.device)[:max_tokens]
        z = z.index_select(0, idx)
    u = torch.randn((z.size(-1), n_proj), device=h.device, dtype=torch.float32)
    u = F.normalize(u, dim=0, eps=1e-8)
    proj = z @ u  # (N, M)
    xi = torch.linspace(0.25, 3.0, 12, device=h.device, dtype=torch.float32)  # (K,)
    target_cf = torch.exp(-0.5 * xi.square())  # (K,)
    w_xi = target_cf / target_cf.sum()  # normalized Gaussian quadrature weights
    arg = proj.unsqueeze(-1) * xi.view(1, 1, -1)  # (N, M, K)
    re_err = arg.cos().mean(dim=0) - target_cf.view(1, -1)
    im_err = arg.sin().mean(dim=0)
    # N-invariant CF L2 distance scaled x10 so O(1) at collapse and ~10% of NTP grad at lambda=0.1
    return 10.0 * ((re_err.square() + im_err.square()) * w_xi.view(1, -1)).sum(dim=-1).mean()


def c1_dispersive_loss(
    h_t: torch.Tensor,
    h_1: torch.Tensor | None = None,
    tau: float = 0.5,
    max_tokens: int = 512,
    closure_weight: float = 1.0,
) -> torch.Tensor:
    """GOAL.md-native C1 Chart-Closure + Spherical Dispersion on the recurrent state manifold (0 params, O(N*d)).

    1) Spherical dispersion (Wang & He, arXiv:2506.09027) prevents cone collapse while letting natural
       low-dimensional intrinsic manifold structure emerge (unlike SIGReg forcing all d dims to white Gaussian).
    2) C1 Chart-Closure `||Cov(z_T) - Cov(z_1)||_F^2 / d` enforces `F_theta(M) subseteq M` across recurrent depth
       without penalizing token-level state movement or orthogonal group rotations (`D_4/S_4/A_5`).
    """
    zt = _rms_norm_f32(h_t).float().reshape(-1, h_t.size(-1))
    n, d = zt.shape
    if n < 8:
        return h_t.new_zeros((), dtype=torch.float32)
    if n > max_tokens:
        idx = torch.randperm(n, device=h_t.device)[:max_tokens]
        zt = zt.index_select(0, idx)
        z1 = _rms_norm_f32(h_1).float().reshape(-1, d).index_select(0, idx) if h_1 is not None else None
    else:
        z1 = _rms_norm_f32(h_1).float().reshape(-1, d) if h_1 is not None else None

    # 1) Uniformity / dispersion on unit hypersphere (off-diagonal pairs only)
    u = F.normalize(zt, dim=-1, eps=1e-6)
    sim = (u @ u.T) / float(tau)
    m = sim.size(0)
    mask = torch.eye(m, dtype=torch.bool, device=h_t.device)
    sim = sim.masked_fill(mask, float("-inf"))
    # log-mean-exp over off-diagonal entries: 0 at orthogonal/uniform, >0 when collapsed
    disp = torch.logsumexp(sim.reshape(-1), dim=0) - math.log(float(m * (m - 1)))

    # 2) C1 re-entry chart closure across depth (when h_1 is provided and distinct from h_t)
    if z1 is None:
        return disp
    zt_c = zt - zt.mean(dim=0, keepdim=True)
    z1_c = z1 - z1.mean(dim=0, keepdim=True)
    cov_t = (zt_c.T @ zt_c) / float(m)
    cov_1 = (z1_c.T @ z1_c) / float(m)
    closure = (cov_t - cov_1).square().sum() / float(d)
    return disp + float(closure_weight) * closure


def spec_c1_dispersive_loss(
    h_t: torch.Tensor,
    h_1: torch.Tensor | None = None,
    tau: float = 0.5,
    max_tokens: int = 512,
    spec_weight: float = 1.0,
) -> torch.Tensor:
    """Strictly O(d)-rotation-invariant Spectral Closure + Spherical Dispersion (0 params).

    Unlike element-wise `||Cov_T - Cov_1||_F^2`, `||Cov(z)||_F^2 = tr(Cov(z)^2)` is 100% invariant
    to arbitrary orthogonal rotations `R in O(d)` (preserving D_4/S_4/A_5 group rotations!), while
    still locking effective spectral rank / participation ratio across depth `t = 1 -> T`.
    """
    zt = _rms_norm_f32(h_t).float().reshape(-1, h_t.size(-1))
    n, d = zt.shape
    if n < 8:
        return h_t.new_zeros((), dtype=torch.float32)
    if n > max_tokens:
        idx = torch.randperm(n, device=h_t.device)[:max_tokens]
        zt = zt.index_select(0, idx)
        z1 = _rms_norm_f32(h_1).float().reshape(-1, d).index_select(0, idx) if h_1 is not None else None
    else:
        z1 = _rms_norm_f32(h_1).float().reshape(-1, d) if h_1 is not None else None

    u = F.normalize(zt, dim=-1, eps=1e-6)
    sim = (u @ u.T) / float(tau)
    m = sim.size(0)
    sim = sim.masked_fill(torch.eye(m, dtype=torch.bool, device=h_t.device), float("-inf"))
    disp = torch.logsumexp(sim.reshape(-1), dim=0) - math.log(float(m * (m - 1)))
    if z1 is None:
        return disp
    zt_c = zt - zt.mean(dim=0, keepdim=True)
    z1_c = z1 - z1.mean(dim=0, keepdim=True)
    # O(d)-invariant Gram form: tr(Cov^2) = ||Z_c Z_c^T / m||_F^2
    tr_cov2_t = ((zt_c @ zt_c.T) / float(m)).square().sum() / float(d)
    tr_cov2_1 = ((z1_c @ z1_c.T) / float(m)).square().sum() / float(d)
    spec_closure = (tr_cov2_t - tr_cov2_1).square()
    return disp + float(spec_weight) * spec_closure


def semantic_tube_loss(
    h: torch.Tensor,
    max_span: int = 16,
    n_triples: int = 256,
) -> torch.Tensor:
    """Zero-param local Semantic Tube Prediction (Huang, LeCun & Balestriero, arXiv:2602.22617).

    Enforces local geodesic collinearity `1 - cos(h_r - h_s, h_t - h_r)` strictly inside a short window
    `t - s <= max_span` to avoid spurious linearization across unrelated document boundaries.
    """
    B, L, _ = h.shape
    if L < 4:
        return h.new_zeros((), dtype=torch.float32)
    half = max(1, min(max_span // 2, (L - 1) // 2))
    # Sample `n_triples` local triples (b, s, r, t) with 1 <= r-s <= half and 1 <= t-r <= half
    b_idx = torch.randint(0, B, (n_triples,), device=h.device)
    d1 = torch.randint(1, half + 1, (n_triples,), device=h.device)
    d2 = torch.randint(1, half + 1, (n_triples,), device=h.device)
    span = d1 + d2
    max_s = (L - 1 - span).clamp(min=0)
    s = (torch.rand((n_triples,), device=h.device) * (max_s.float() + 1.0)).long().clamp(max=L - 3)
    r = (s + d1).clamp(max=L - 2)
    t = (r + d2).clamp(max=L - 1)
    hs = h[b_idx, s].float()
    hr = h[b_idx, r].float()
    ht = h[b_idx, t].float()
    v1 = hr - hs
    v2 = ht - hr
    return (1.0 - F.cosine_similarity(v1, v2, dim=-1, eps=1e-6)).mean()


def sacreg_spectral_loss(
    h: torch.Tensor,
    eps: float = 0.05,
    max_tokens: int = 1024,
) -> torch.Tensor:
    """Zero-param O(d)-invariant lambda-JEPA SACReg (Demirel, Mondelli & Locatello, arXiv:2609.35288).

    R_SAC(mu, C) = 0.5*||mu||^2/d + 0.5*(tr(C)/d - logdet(C + eps*I)/d + log(1+eps) - 1).
    Imposes a strictly convex log-det spectral barrier against dimensional & J^T rank collapse
    without enforcing dense Gaussian higher moments (preserving superposition sparsity & discrete clusters).
    """
    z = _rms_norm_f32(h).float().reshape(-1, h.size(-1))
    n, d = z.shape
    if n < 8:
        return h.new_zeros((), dtype=torch.float32)
    if n > max_tokens:
        idx = torch.randperm(n, device=h.device)[:max_tokens]
        z = z.index_select(0, idx)
        n = max_tokens
    mu = z.mean(dim=0)
    zc = z - mu.unsqueeze(0)
    cov = (zc.T @ zc) / float(n)
    eye = torch.eye(d, device=h.device, dtype=torch.float32)
    _, logdet = torch.linalg.slogdet(cov + float(eps) * eye)
    mean_pen = 0.5 * mu.square().mean()
    spec_pen = 0.5 * (cov.diagonal().mean() - logdet / float(d) + math.log(1.0 + float(eps)) - 1.0)
    return mean_pen + spec_pen


def polar_reg_loss(
    h: torch.Tensor,
    max_tokens: int = 512,
) -> torch.Tensor:
    """Zero-param PolarReg (Das & Chaudhari, arXiv:2611.31216) on pre-RMSNorm core states.

    Decouples directional marginal (uniform hypersphere via Epps-Pulley on scaled inner products)
    from magnitude marginal (chi_d / sqrt(d) quantile match) WITHOUT forcing norm-direction independence.
    """
    x = h.float().reshape(-1, h.size(-1))
    n, d = x.shape
    if n < 16:
        return h.new_zeros((), dtype=torch.float32)
    if n > max_tokens:
        idx = torch.randperm(n, device=h.device)[:max_tokens]
        x = x.index_select(0, idx)
        n = max_tokens
    rms_s = x.square().mean().add(1e-6).sqrt().detach()
    z = x / rms_s
    mu = z.mean(dim=0)
    zc = z - mu.unsqueeze(0)

    mean_pen = 0.5 * mu.square().mean()

    u = F.normalize(zc, dim=-1, eps=1e-6)
    gram = u @ u.T
    tri = torch.triu(torch.ones((n, n), dtype=torch.bool, device=h.device), diagonal=1)
    dots = gram[tri] * math.sqrt(float(d))
    if dots.numel() > 4096:
        dots = dots[torch.randperm(dots.numel(), device=h.device)[:4096]]
    xi = torch.linspace(0.25, 3.0, 12, device=h.device, dtype=torch.float32)
    t_cf = torch.exp(-0.5 * xi.square())
    w_xi = t_cf / t_cf.sum()
    arg = dots.unsqueeze(-1) * xi.view(1, -1)
    dir_pen = 10.0 * (((arg.cos().mean(dim=0) - t_cf).square() + arg.sin().mean(dim=0).square()) * w_xi).sum()

    r_sorted = torch.sort(zc.norm(dim=-1) / math.sqrt(float(d))).values
    p = (torch.arange(n, device=h.device, dtype=torch.float32) + 0.5) / float(n)
    z_q = math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)
    r_target = (1.0 - 1.0 / (4.0 * float(d)) + z_q / math.sqrt(2.0 * float(d))).clamp(min=0.1)
    mag_pen = 4.0 * (r_sorted - r_target).square().mean()
    return mean_pen + dir_pen + mag_pen


def polar_dir_only_loss(
    h: torch.Tensor,
    max_tokens: int = 512,
) -> torch.Tensor:
    """Direction-only PolarReg on recurrent innovation `dh = h_T - sg(h_1)` (NO `mag_pen`!).

    Enforces uniform directional spread on the unit hypersphere via Epps-Pulley WITHOUT penalizing
    radial magnitude `||dh||`, so easy tokens freely converge to fixed points `||dh|| -> 0` while
    hard reasoning tokens can take arbitrarily large state updates. Strictly O(d)-invariant.
    """
    x = h.float().reshape(-1, h.size(-1))
    n, d = x.shape
    if n < 16:
        return h.new_zeros((), dtype=torch.float32)
    if n > max_tokens:
        idx = torch.randperm(n, device=h.device)[:max_tokens]
        x = x.index_select(0, idx)
        n = max_tokens
    zc = x - x.mean(dim=0, keepdim=True)
    u = F.normalize(zc, dim=-1, eps=1e-6)
    gram = u @ u.T
    tri = torch.triu(torch.ones((n, n), dtype=torch.bool, device=h.device), diagonal=1)
    dots = gram[tri] * math.sqrt(float(d))
    if dots.numel() > 4096:
        dots = dots[torch.randperm(dots.numel(), device=h.device)[:4096]]
    xi = torch.linspace(0.25, 3.0, 12, device=h.device, dtype=torch.float32)
    t_cf = torch.exp(-0.5 * xi.square())
    w_xi = t_cf / t_cf.sum()
    arg = dots.unsqueeze(-1) * xi.view(1, -1)
    return 10.0 * (((arg.cos().mean(dim=0) - t_cf).square() + arg.sin().mean(dim=0).square()) * w_xi).sum()


class _SpectralBandPassFn(torch.autograd.Function):
    """Degeneracy-free O(d)-invariant dead-zone spectral band-pass on `W` (exact analytic Fréchet gradient).

    L(W) = mean_i [ ReLU(sigma_i - s_hi)^2 + ReLU(s_lo - sigma_i)^2 ].
    Exact gradient `dL/dW = 2 * W @ V @ diag(dL/dlambda) @ V^T` has ZERO `1/(lambda_i - lambda_j)`
    singularity, so it is C^1 smooth and NaN-free even at exact `0.25 * I` degeneracy.
    """

    @staticmethod
    def forward(ctx, w: torch.Tensor, s_lo: float, s_hi: float) -> torch.Tensor:
        with torch.amp.autocast(device_type=w.device.type, enabled=False):
            work_dt = torch.float64 if w.dtype == torch.float64 else torch.float32
            wf = w.to(work_dt)
            g = wf.T @ wf
            g = 0.5 * (g + g.T)
            lam, v = torch.linalg.eigh(g)
            sigma = lam.clamp(min=1e-12).sqrt()
            over = F.relu(sigma - float(s_hi))
            under = F.relu(float(s_lo) - sigma)
            loss = (over.square() + under.square()).mean()
            d = float(sigma.numel())
            dlam = (over - under) / (d * sigma)
        ctx.save_for_backward(wf, v, dlam)
        ctx.orig_dtype = w.dtype
        return loss.to(torch.float32 if w.dtype != torch.float64 else torch.float64)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        wf, v, dlam = ctx.saved_tensors
        with torch.amp.autocast(device_type=wf.device.type, enabled=False):
            # 2 * W @ (V * dlam) @ V^T
            grad_w = 2.0 * grad_out.to(wf.dtype) * (wf @ ((v * dlam.unsqueeze(0)) @ v.T))
        return grad_w.to(ctx.orig_dtype), None, None


def wh_spectral_bandpass_loss(
    w: torch.Tensor,
    s_lo: float = 0.20,
    s_hi: float = 0.85,
) -> torch.Tensor:
    """Dead-zone spectral band-pass barrier keeping singular values of `W_h` in `[s_lo, s_hi]`."""
    return _SpectralBandPassFn.apply(w, float(s_lo), float(s_hi))


def _cayley_ortho(u: torch.Tensor) -> torch.Tensor:
    """Exact differentiable orthogonal matrix `Q = (I + A)^{-1}(I - A) in SO(d)` via Cayley map.

    With skew-symmetric `A = 0.5 * (U - U^T)`, every eigenvalue of `I + A` has modulus `sqrt(1 + w^2) >= 1`,
    guaranteeing global invertibility, `Q^T Q == I` to `<1e-6`, `cond(Q) == 1.000` everywhere, `Q = I` at `U = 0`,
    and smooth C^inf gradients with zero iterations or SVD/eigh.
    """
    with torch.amp.autocast(device_type=u.device.type, enabled=False):
        uf = u.float()
        a = 0.5 * (uf - uf.T)
        eye = torch.eye(uf.size(0), device=uf.device, dtype=torch.float32)
        return torch.linalg.solve(eye + a, eye - a)


class FERNv5DualBankLM(FERNv42LM):
    """From-Scratch `1P + 2C + 1D` FERN-v5 supporting `frozen_kv`, `full_kv_loop`, and `dual_bank_live` (O(L) KV)."""

    VALID_KV_MODES = ("frozen_kv", "full_kv_loop", "dual_bank_live")
    VALID_STATE_MIX = ("reset_wh", "cum_norm")
    VALID_WH_PARAMS = ("free", "iso_ortho", "gated_ortho")

    def __init__(
        self,
        *args,
        kv_mode: str = "dual_bank_live",
        w_draft: int = 256,
        measure_norm: bool = False,
        jepa_dim: int | None = None,
        state_mix: str = "reset_wh",
        anchor_beta: float = 0.0,
        use_flex_dual_bank: bool = True,
        wh_param: str = "free",
        wh_max_gain: float = 1.5,
        **kwargs,
    ):
        if kv_mode not in self.VALID_KV_MODES:
            raise ValueError(f"kv_mode must be in {self.VALID_KV_MODES}, got {kv_mode!r}")
        if state_mix not in self.VALID_STATE_MIX:
            raise ValueError(f"state_mix must be in {self.VALID_STATE_MIX}, got {state_mix!r}")
        if wh_param not in self.VALID_WH_PARAMS:
            raise ValueError(f"wh_param must be in {self.VALID_WH_PARAMS}, got {wh_param!r}")
        if not (0.0 <= float(anchor_beta) < 0.5):
            raise ValueError(f"anchor_beta must be in [0.0, 0.5), got {anchor_beta!r}")
        kwargs.setdefault("core_init_scale", 1.5)
        kwargs.setdefault("init_wh_scale", 0.35)
        super().__init__(*args, **kwargs)
        self.kv_mode = kv_mode
        self.w_draft = int(w_draft)  # 0 => full-seq in-place; >0 => capped O(W_draft) Bank 2 ring buffer
        self.measure_norm = bool(measure_norm)  # 0-param -ln(2) log-measure balance on overlapping [KV_E, KV_live] window
        self.state_mix = str(state_mix)
        self.anchor_beta = float(anchor_beta)
        self.use_flex_dual_bank = bool(use_flex_dual_bank)
        self.wh_param = str(wh_param)
        self.wh_max_gain = float(wh_max_gain)
        self.core_wh_gain: nn.Parameter | None = None
        self._eval_wh_cache: torch.Tensor | None = None
        if self.state_mix == "cum_norm":
            # Delete W_h & core_h_norm: pure parameter-free norm-locked cumulative residual (0.26M fewer params @d=512)
            self.core_wh = None
            self.core_h_norm = None
        elif self.wh_param in ("iso_ortho", "gated_ortho") and self.core_wh is not None:
            # Initialize U = 0 so Cayley(U) = exact I, and gain logit so initial W_h == init_wh_scale * I!
            init_g = min(self.wh_max_gain * 0.95, max(0.05, float(kwargs["init_wh_scale"])))
            p0 = init_g / self.wh_max_gain
            logit0 = math.log(p0 / (1.0 - p0))
            with torch.no_grad():
                self.core_wh.weight.zero_()
            shape = (1,) if self.wh_param == "iso_ortho" else (self.d_model,)
            self.core_wh_gain = nn.Parameter(torch.full(shape, logit0, dtype=torch.float32))
        if jepa_dim is not None and self.jepa_fc1 is not None:
            jd = int(jepa_dim)
            self.jepa_fc1 = nn.Linear(2 * self.d_model, jd, bias=False)
            self.jepa_fc2 = nn.Linear(jd, self.d_model, bias=False)
            nn.init.normal_(self.jepa_fc1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.jepa_fc2.weight, mean=0.0, std=0.02)

    def _dual_bank_core_attn(
        self,
        layer,
        core_idx: int,
        z: torch.Tensor,
        kv_e: tuple[torch.Tensor, torch.Tensor],
        scales: torch.Tensor,
        orig_pos: torch.Tensor | None = None,
        valid_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Causal attention for `full_kv_loop` or `dual_bank_live` (dense OR hole-free sparse Top-K Bank 2)."""
        B, K, _ = z.shape
        L = kv_e[0].size(-2)
        zn = layer.norm_attn(z)
        q = layer.q_norm(_split_heads(layer.wq(zn), layer.n_heads))
        k_raw, v_raw = layer.wkv(zn).chunk(2, dim=-1)
        k_live = layer.k_norm(_split_heads(k_raw, layer.n_kv_heads))
        v_live = _split_heads(v_raw, layer.n_kv_heads)

        pos_full = torch.arange(L, device=z.device, dtype=torch.int64)
        pos_q = pos_full if orig_pos is None else orig_pos.to(dtype=torch.int64)
        if layer.core_pos_enc != "nope":
            q = _apply_rope_nobreak(q, pos_q, layer.rope_frequencies)
            k_live = _apply_rope_nobreak(k_live, pos_q, layer.rope_frequencies)

        q_sc = q * scales.to(q.dtype)
        if self.kv_mode == "full_kv_loop":
            # Standard O(T*L) LoopLM: attends only to current loop's own live KV
            if orig_pos is None:
                if layer._const_damp_alphas is not None:
                    dense_flex = _get_dense_alibi_flex_fn() if (self.use_flex_dual_bank and q_sc.is_cuda and L >= 128 and L % 128 == 0) else None
                    if dense_flex is not None:
                        bm = _get_causal_block_mask(L, q_sc.device)
                        out = dense_flex(q_sc, k_live.to(q.dtype), v_live.to(q.dtype), layer._const_damp_alphas, bm, layer.enable_gqa)
                    else:
                        dist = (pos_full[:, None] - pos_full[None, :]).to(torch.float32)
                        causal_ok = pos_full[None, :] <= pos_full[:, None]
                        bias = (-layer._const_damp_alphas[:, None, None] * dist[None, :, :]).masked_fill(~causal_ok[None, :, :], float("-inf"))
                        out = F.scaled_dot_product_attention(q_sc, k_live.to(q.dtype), v_live.to(q.dtype), attn_mask=bias.unsqueeze(0).to(q.dtype), enable_gqa=layer.enable_gqa)
                else:
                    out = F.scaled_dot_product_attention(q_sc, k_live.to(q.dtype), v_live.to(q.dtype), is_causal=True, enable_gqa=layer.enable_gqa)
                return layer.wo(_join_heads(out))
            # Sparse full-KV fallback (attends only to active K subset)
            dist_z = (pos_q[:, :, None] - pos_q[:, None, :]).to(torch.float32)
            cz = pos_q[:, None, :] <= pos_q[:, :, None]
            if valid_z is not None:
                cz = cz & valid_z[:, None, :]
            if layer._const_damp_alphas is not None:
                bias = (-layer._const_damp_alphas[None, :, None, None] * dist_z[:, None, :, :]).masked_fill(~cz[:, None, :, :], float("-inf"))
                out = F.scaled_dot_product_attention(q_sc, k_live.to(q.dtype), v_live.to(q.dtype), attn_mask=bias.to(q.dtype), enable_gqa=layer.enable_gqa)
            else:
                out = F.scaled_dot_product_attention(q_sc, k_live.to(q.dtype), v_live.to(q.dtype), attn_mask=cz[:, None, :, :], enable_gqa=layer.enable_gqa)
            return layer.wo(_join_heads(out))

        # OURS — Track 3 `dual_bank_live`: Read-Only Evidence `KV_E` (0..q, O(L))
        # || Sliding-Window In-Place Active Draft `KV_live` (dense: L, or hole-free sparse: K << L!)
        k_e, v_e = kv_e[0].to(q.dtype), kv_e[1].to(q.dtype)
        k_z, v_z = k_live.to(q.dtype), v_live.to(q.dtype)
        k_all = torch.cat((k_e, k_z), dim=-2)  # (B, H_kv, L + K, D_h)
        v_all = torch.cat((v_e, v_z), dim=-2)

        if orig_pos is not None:
            # Hole-Free Sparse Dual-Bank: easy exited tokens stay 100% readable in Bank 1 `KV_E` (weight 1.0);
            # active hard tokens (`orig_pos`) appear in BOTH Bank 1 & Bank 2 with exact 0.5+0.5=1.0 (-ln 2) balance!
            dist_e = (pos_q[:, :, None] - pos_full[None, None, :]).to(torch.float32)  # (B, K, L)
            dist_z = (pos_q[:, :, None] - pos_q[:, None, :]).to(torch.float32)       # (B, K, K)
            causal_e = pos_full[None, None, :] <= pos_q[:, :, None]
            causal_z = pos_q[:, None, :] <= pos_q[:, :, None]
            if self.w_draft > 0:
                causal_z = causal_z & (dist_z < float(self.w_draft))
            if valid_z is not None:
                causal_z = causal_z & valid_z[:, None, :]
            causal_ok = torch.cat((causal_e, causal_z), dim=-1)  # (B, K, L + K)

            ov = None
            if self.measure_norm:
                is_active_e = torch.zeros((B, L), dtype=torch.bool, device=z.device)
                if valid_z is None:
                    is_active_e.scatter_(1, pos_q, True)
                else:
                    is_active_e.scatter_(1, pos_q, valid_z)
                ov_e = causal_e & is_active_e[:, None, :]
                if self.w_draft > 0:
                    ov_e = ov_e & (dist_e < float(self.w_draft))
                ov = torch.cat((ov_e, causal_z), dim=-1)  # (B, K, L + K)

            if layer._const_damp_alphas is not None:
                dist_all = torch.cat((dist_e, dist_z), dim=-1)  # (B, K, L + K)
                bias = -layer._const_damp_alphas[None, :, None, None] * dist_all[:, None, :, :]
                if ov is not None:
                    bias = bias - math.log(2.0) * ov[:, None, :, :].to(torch.float32)
                bias = bias.masked_fill(~causal_ok[:, None, :, :], float("-inf"))
                out = F.scaled_dot_product_attention(q_sc, k_all, v_all, attn_mask=bias.to(q.dtype), enable_gqa=layer.enable_gqa)
            elif ov is not None:
                bias = (-math.log(2.0) * ov[:, None, :, :].to(torch.float32)).masked_fill(~causal_ok[:, None, :, :], float("-inf"))
                out = F.scaled_dot_product_attention(q_sc, k_all, v_all, attn_mask=bias.to(q.dtype), enable_gqa=layer.enable_gqa)
            else:
                out = F.scaled_dot_product_attention(q_sc, k_all, v_all, attn_mask=causal_ok[:, None, :, :], enable_gqa=layer.enable_gqa)
            return layer.wo(_join_heads(out))

        # Fast fused Triton FlexAttention path on CUDA (zero O(L^2) mask materialization + zero Dynamo recompiles!)
        if self.use_flex_dual_bank and q_sc.is_cuda and L >= 128 and (L % 128 == 0):
            has_alibi = layer._const_damp_alphas is not None
            db_flex = _get_dual_bank_flex_fn(L, self.w_draft, has_alibi, self.measure_norm)
            if db_flex is not None:
                bm = _get_dual_bank_block_mask(L, self.w_draft, q_sc.device)
                out = db_flex(q_sc, k_all, v_all, layer._const_damp_alphas, bm, layer.enable_gqa)
                return layer.wo(_join_heads(out))

        def _attn_block(q_blk: torch.Tensor, q_p: torch.Tensor) -> torch.Tensor:
            dist_1 = (q_p[:, None] - pos_full[None, :]).to(torch.float32)  # (Lq, L)
            causal_e = pos_full[None, :] <= q_p[:, None]
            causal_z = causal_e & (dist_1 < float(self.w_draft)) if self.w_draft > 0 else causal_e
            causal_ok = torch.cat((causal_e, causal_z), dim=-1)  # (Lq, 2L)
            if layer._const_damp_alphas is not None:
                dist_all = torch.cat((dist_1, dist_1), dim=-1)
                bias = -layer._const_damp_alphas[:, None, None] * dist_all[None, :, :]
                if self.measure_norm:
                    ov = torch.cat((causal_z, causal_z), dim=-1)
                    bias = bias - math.log(2.0) * ov[None, :, :].to(torch.float32)
                bias = bias.masked_fill(~causal_ok[None, :, :], float("-inf"))
                return F.scaled_dot_product_attention(
                    q_blk, k_all, v_all, attn_mask=bias.unsqueeze(0).to(q.dtype), enable_gqa=layer.enable_gqa
                )
            if self.measure_norm:
                ov = torch.cat((causal_z, causal_z), dim=-1)
                bias = (-math.log(2.0) * ov[None, None, :, :].to(torch.float32)).masked_fill(
                    ~causal_ok[None, None, :, :], float("-inf")
                )
                return F.scaled_dot_product_attention(
                    q_blk, k_all, v_all, attn_mask=bias.to(q.dtype), enable_gqa=layer.enable_gqa
                )
            return F.scaled_dot_product_attention(
                q_blk, k_all, v_all, attn_mask=causal_ok[None, None, :, :], enable_gqa=layer.enable_gqa
            )

        if L <= 1024:
            out = _attn_block(q_sc, pos_full)
        else:
            blk = 512
            chunks = [_attn_block(q_sc[:, :, i : i + blk, :], pos_full[i : i + blk]) for i in range(0, L, blk)]
            out = torch.cat(chunks, dim=-2)
        return layer.wo(_join_heads(out))

    def train(self, mode: bool = True):
        self._eval_wh_cache = None
        return super().train(mode)

    def effective_wh_matrix(self) -> torch.Tensor:
        """Return effective `W_h` matrix (free, isometric `gamma * Cayley(U)`, or bounded `Cayley(U) * diag(g)`)."""
        assert self.core_wh is not None
        if self.wh_param == "free":
            return self.core_wh.weight
        if not self.training and self._eval_wh_cache is not None and self._eval_wh_cache.device == self.core_wh.weight.device:
            return self._eval_wh_cache
        q = _cayley_ortho(self.core_wh.weight)
        assert self.core_wh_gain is not None
        g = self.wh_max_gain * torch.sigmoid(self.core_wh_gain.float())
        w_eff = (q * g) if self.wh_param == "iso_ortho" else (q * g.unsqueeze(0))
        if not self.training:
            self._eval_wh_cache = w_eff.detach()
        return w_eff

    def _compose_core_entry(self, ht: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        if self.state_mix == "cum_norm":
            xf = xb.float()
            hf = ht.float()
            r0 = xf.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt().detach()
            u_h = hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-12)
            if self.anchor_beta > 0.0:
                u_0 = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-12)
                mix = (1.0 - self.anchor_beta) * u_h + self.anchor_beta * u_0
                u_mix = mix * torch.rsqrt(mix.square().mean(dim=-1, keepdim=True) + 1e-12)
                return (r0 * u_mix).to(xb.dtype)
            return (r0 * u_h).to(xb.dtype)
        if self.wh_param != "free":
            r0 = _rms_val_f32(xb).detach()
            u = _rms_norm_f32(ht)
            w_eff = self.effective_wh_matrix().to(u.dtype)
            return xb + r0 * F.linear(u, w_eff)
        return super()._compose_core_entry(ht, xb)

    def _dual_bank_step_layer_dense(
        self,
        layer,
        idx: int,
        z: torch.Tensor,
        kv_e: tuple[torch.Tensor, torch.Tensor],
        scales: torch.Tensor,
    ) -> torch.Tensor:
        """Fast dense (`orig_pos=None`) Core layer step: fused pre_attn_qkv -> FlexAttn/SDPA -> fused post_attn_ffn."""
        L = kv_e[0].size(-2)
        cos, sin = layer.get_rope_cos_sin(L, z.device, z.dtype)
        pre_fn = layer._compiled_pre_attn if layer._compiled_pre_attn is not None else layer.pre_attn_qkv
        post_fn = layer._compiled_post_attn if layer._compiled_post_attn is not None else layer.post_attn_ffn
        q_sc, k_live, v_live = pre_fn(z, cos, sin, scales)

        if self.kv_mode == "full_kv_loop":
            if layer._const_damp_alphas is not None:
                dense_flex = _get_dense_alibi_flex_fn() if (self.use_flex_dual_bank and q_sc.is_cuda and L >= 128 and L % 128 == 0) else None
                if dense_flex is not None:
                    bm = _get_causal_block_mask(L, q_sc.device)
                    out = dense_flex(q_sc, k_live, v_live, layer._const_damp_alphas, bm, layer.enable_gqa)
                else:
                    pos_full = torch.arange(L, device=z.device, dtype=torch.int64)
                    dist = (pos_full[:, None] - pos_full[None, :]).to(torch.float32)
                    causal_ok = pos_full[None, :] <= pos_full[:, None]
                    bias = (-layer._const_damp_alphas[:, None, None] * dist[None, :, :]).masked_fill(~causal_ok[None, :, :], float("-inf"))
                    out = F.scaled_dot_product_attention(q_sc, k_live, v_live, attn_mask=bias.unsqueeze(0).to(q_sc.dtype), enable_gqa=layer.enable_gqa)
            else:
                out = F.scaled_dot_product_attention(q_sc, k_live, v_live, is_causal=True, enable_gqa=layer.enable_gqa)
            return post_fn(z, out)

        k_e, v_e = kv_e[0].to(q_sc.dtype), kv_e[1].to(q_sc.dtype)
        k_all = torch.cat((k_e, k_live), dim=-2)
        v_all = torch.cat((v_e, v_live), dim=-2)

        if self.use_flex_dual_bank and q_sc.is_cuda and L >= 128 and (L % 128 == 0):
            has_alibi = layer._const_damp_alphas is not None
            db_flex = _get_dual_bank_flex_fn(L, self.w_draft, has_alibi, self.measure_norm)
            if db_flex is not None:
                bm = _get_dual_bank_block_mask(L, self.w_draft, q_sc.device)
                out = db_flex(q_sc, k_all, v_all, layer._const_damp_alphas, bm, layer.enable_gqa)
                return post_fn(z, out)

        pos_full = torch.arange(L, device=z.device, dtype=torch.int64)

        def _attn_block(q_blk: torch.Tensor, q_p: torch.Tensor) -> torch.Tensor:
            dist_1 = (q_p[:, None] - pos_full[None, :]).to(torch.float32)
            causal_e = pos_full[None, :] <= q_p[:, None]
            causal_z = causal_e & (dist_1 < float(self.w_draft)) if self.w_draft > 0 else causal_e
            causal_ok = torch.cat((causal_e, causal_z), dim=-1)
            if layer._const_damp_alphas is not None:
                dist_all = torch.cat((dist_1, dist_1), dim=-1)
                bias = -layer._const_damp_alphas[:, None, None] * dist_all[None, :, :]
                if self.measure_norm:
                    ov = torch.cat((causal_z, causal_z), dim=-1)
                    bias = bias - math.log(2.0) * ov[None, :, :].to(torch.float32)
                bias = bias.masked_fill(~causal_ok[None, :, :], float("-inf"))
                return F.scaled_dot_product_attention(
                    q_blk, k_all, v_all, attn_mask=bias.unsqueeze(0).to(q_sc.dtype), enable_gqa=layer.enable_gqa
                )
            if self.measure_norm:
                ov = torch.cat((causal_z, causal_z), dim=-1)
                bias = (-math.log(2.0) * ov[None, None, :, :].to(torch.float32)).masked_fill(
                    ~causal_ok[None, None, :, :], float("-inf")
                )
                return F.scaled_dot_product_attention(
                    q_blk, k_all, v_all, attn_mask=bias.to(q_sc.dtype), enable_gqa=layer.enable_gqa
                )
            return F.scaled_dot_product_attention(
                q_blk, k_all, v_all, attn_mask=causal_ok[None, None, :, :], enable_gqa=layer.enable_gqa
            )

        if L <= 1024:
            out = _attn_block(q_sc, pos_full)
        else:
            blk = 512
            out = torch.cat([_attn_block(q_sc[:, :, i : i + blk, :], pos_full[i : i + blk]) for i in range(0, L, blk)], dim=-2)
        return post_fn(z, out)

    def _step_rec(
        self,
        ht: torch.Tensor,
        xb: torch.Tensor,
        kvs,
        scales,
        orig_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Strictly time-homogeneous 2-line recurrent step (dense OR hole-free sparse Dual-Bank)."""
        if self.kv_mode == "frozen_kv":
            return super()._step_rec(ht, xb, kvs, scales, orig_pos=orig_pos)

        valid_z = getattr(self, "_active_valid_z", None)
        if self.state_mix == "cum_norm":
            cur = self._compose_core_entry(ht, xb)
        else:
            assert self.core_wh is not None
            r0 = _rms_val_f32(xb).detach()
            u = _rms_norm_f32(ht)
            if self.wh_param == "free":
                cur = xb + r0 * self.core_wh(u)
            else:
                w_eff = self.effective_wh_matrix().to(u.dtype)
                cur = xb + r0 * F.linear(u, w_eff)

        if orig_pos is None:
            for idx, layer in enumerate(self.rec_layers):
                cur = self._dual_bank_step_layer_dense(layer, idx, cur, kvs[idx], scales[idx])
        else:
            for idx, layer in enumerate(self.rec_layers):
                cur = cur + self._dual_bank_core_attn(layer, idx, cur, kvs[idx], scales[idx], orig_pos=orig_pos, valid_z=valid_z)
                cur = cur + layer.mlp(layer.norm_ff(cur))
        return cur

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
        use_soft_router_tail: bool = False,
    ):
        """Override eval-mode sparse path ONLY to attach exact `valid_z` mask for padded Dual-Bank batches."""
        if not self.training and adaptive and think_steps > 1 and self.router_mode == "priced" and self.kv_mode != "frozen_kv" and tail_k is None:
            x0_core, x0_raw, _, _ = self.encode_prelude(input_ids)
            B, L, d = x0_core.shape
            scales = [layer.precompute_scales(x0_core.dtype) for layer in self.rec_layers]
            h1, kvs = self._first_pass_and_build_kvs(x0_core, None, scales)
            r_logits = self._router_logits(h1)
            g_probs = torch.sigmoid(r_logits)
            active = g_probs > self.router_tau
            active_frac = float(active.float().mean().item())
            if not bool(active.any().item()):
                h_in = h1.to(x0_core.dtype)
            else:
                counts = active.sum(dim=1)
                max_k = int(counts.max().item())
                orig_pos = torch.zeros((B, max_k), dtype=torch.long, device=x0_core.device)
                valid_z = torch.zeros((B, max_k), dtype=torch.bool, device=x0_core.device)
                for b in range(B):
                    nz = torch.nonzero(active[b], as_tuple=False).squeeze(-1)
                    nb = int(nz.numel())
                    if nb > 0:
                        orig_pos[b, :nb] = nz
                        valid_z[b, :nb] = True
                idx_d = orig_pos.unsqueeze(-1).expand(B, max_k, d)
                h1_sub = h1.gather(1, idx_d)
                x0_sub = x0_core.gather(1, idx_d)
                self._active_valid_z = valid_z
                try:
                    h_sub = self._run_rec_loop(h1_sub, x0_sub, kvs, scales, think_steps, orig_pos=orig_pos, use_tbptt=False)
                finally:
                    self._active_valid_z = None
                h_in = h1.to(x0_core.dtype).clone()
                for b in range(B):
                    nb = int(counts[b].item())
                    if nb > 0:
                        h_in[b, orig_pos[b, :nb]] = h_sub[b, :nb].to(x0_core.dtype)
            self.last_router_stats = {
                "active_frac": active_frac,
                "router_tau": float(self.router_tau.item()),
                "g_mean": float(g_probs.mean().item()),
                "avg_T": float(1.0 + (think_steps - 1) * active_frac),
            }
            out_t, _ = self._run_coda(h_in, return_hidden_only=return_hidden_only)
            if return_router_cost:
                return out_t, x0_core.new_zeros((), dtype=torch.float32)
            return (out_t, h_in, x0_core) if return_state else out_t

        self._active_valid_z = None
        return super().forward(
            input_ids=input_ids,
            think_steps=think_steps,
            return_state=return_state,
            tail_k=tail_k,
            prompt_think_steps=prompt_think_steps,
            compute_aux=compute_aux,
            return_hidden_only=return_hidden_only,
            adaptive=adaptive,
            top_frac=top_frac,
            return_router_cost=return_router_cost,
            use_soft_router_tail=use_soft_router_tail,
        )

    @torch.compiler.disable
    def forward_multi_depth(
        self,
        input_ids: torch.Tensor,
        depths: tuple[int, ...] = (1, 4),
        compute_aux: bool = False,
        return_core_states: bool = False,
    ):
        """Run full-sequence recurrence once up to `max(depths)` (respecting `tbptt_steps`) and return `{t: h_out_t}`."""
        x0, x0_raw, _, _ = self.encode_prelude(input_ids)
        scales = [l.precompute_scales(x0.dtype) for l in self.rec_layers]
        h1, kvs = self._first_pass_and_build_kvs(x0, None, scales)

        max_t = max(depths)
        want = set(depths)
        out: dict[int, torch.Tensor] = {}
        core_out: dict[int, torch.Tensor] = {}
        if 1 in want:
            h_c1, _ = self._run_coda(h1, return_hidden_only=True)
            out[1] = h_c1
            core_out[1] = h1

        n_extra = max_t - 1
        tb = int(getattr(self, "tbptt_steps", 0))
        no_grad_until = (n_extra - tb) if (self.training and tb > 0 and n_extra > tb) else 0
        cur = h1
        for step_i in range(n_extra):
            t = step_i + 2
            if step_i < no_grad_until:
                with torch.no_grad():
                    cur = self._step_rec(cur, x0, kvs, scales, orig_pos=None)
                if step_i + 1 == no_grad_until:
                    cur = cur.detach()
            else:
                cur = self._step_rec(cur, x0, kvs, scales, orig_pos=None)
            if t in want:
                h_ct, _ = self._run_coda(cur, return_hidden_only=True)
                out[t] = h_ct
                core_out[t] = cur

        if compute_aux:
            aux_loss = self._compute_ac_jepa_loss(x0_raw, out[max_t], input_ids=input_ids)
            return (out, aux_loss, core_out) if return_core_states else (out, aux_loss)
        return (out, core_out) if return_core_states else out

    @torch.compiler.disable
    def forward_reasoning_tail(
        self,
        input_ids: torch.Tensor,
        tail_k: int,
        think_steps: int = 4,
        prompt_think_steps: int = 1,
        use_soft_router: bool = False,
    ) -> torch.Tensor:
        """Full-sequence live draft update (with optional zero-cheat soft-gate co-routing)."""
        if self.kv_mode == "frozen_kv":
            return super().forward_reasoning_tail(input_ids, tail_k, think_steps, prompt_think_steps, use_soft_router=use_soft_router)
        if not use_soft_router or self.router_mode != "priced" or think_steps <= 1:
            logits = self.forward(input_ids, think_steps=think_steps)
            return logits[:, -tail_k:]
        # Zero-cheat reasoning co-routing: soft gate wraps full-sequence Dual-Bank delta so CE wakes router on hard reasoning!
        x0, _, _, _ = self.encode_prelude(input_ids)
        scales = [l.precompute_scales(x0.dtype) for l in self.rec_layers]
        h1, kvs = self._first_pass_and_build_kvs(x0, None, scales)
        g = torch.sigmoid(self._router_logits(h1)).unsqueeze(-1).to(h1.dtype)
        h_rec = self._run_rec_loop(h1, x0, kvs, scales, think_steps, orig_pos=None, use_tbptt=False)
        h_in = (h1 + g * (h_rec.to(h1.dtype) - h1)).to(x0.dtype)
        logits, _ = self._run_coda(h_in)
        return logits[:, -tail_k:]

    def analytical_kv_mb(self, seq_len: int, think_steps: int, dtype_bytes: int = 2) -> float:
        """Exact per-sequence KV cache size in MB at `(seq_len, think_steps)` (BF16 = 2 bytes)."""
        n_p = len(self.prelude)
        n_c = len(self.rec_layers)
        n_d = len(self.coda)
        # Per layer KV elements per token = 2 * n_kv_heads * head_dim
        head_dim = self.d_model // self.rec_layers[0].n_heads
        n_kv = self.rec_layers[0].n_kv_heads
        per_tok_layer_bytes = 2 * n_kv * head_dim * dtype_bytes

        base_bytes = (n_p + n_d) * seq_len * per_tok_layer_bytes
        if self.kv_mode == "frozen_kv" or think_steps <= 1:
            core_bytes = n_c * seq_len * per_tok_layer_bytes
        elif self.kv_mode == "full_kv_loop":
            core_bytes = n_c * think_steps * seq_len * per_tok_layer_bytes
        else:
            w_eff = seq_len if self.w_draft <= 0 else min(seq_len, self.w_draft)
            core_bytes = n_c * (seq_len + w_eff) * per_tok_layer_bytes
        return round((base_bytes + core_bytes) / (1024.0 * 1024.0), 3)


def _self_test() -> None:
    torch.manual_seed(42)
    common = dict(
        vocab_size=256, d_model=128, n_heads=4, d_ff=256, core_d_ff=64, conv_k=4,
        n_prelude=1, n_core_layers=2, n_coda=1, n_kv_heads=2,
        core_pos_enc="hybrid_damped_rope", router_mode="dense_all", tbptt_steps=0, aux_obj="none",
    )
    x = torch.randint(1, 256, (2, 24))
    for mode in ("frozen_kv", "full_kv_loop", "dual_bank_live"):
        m = FERNv5DualBankLM(kv_mode=mode, w_draft=12, **common).eval()
        # 1) Strict causality across T=4
        xp = x[:1].clone()
        xp[0, 15] = (xp[0, 15] % 250) + 1
        with torch.no_grad():
            la = m(x[:1], think_steps=4)
            lb = m(xp, think_steps=4)
            leak = float((la[:, :15] - lb[:, :15]).abs().max().item())
            assert leak == 0.0, f"CAUSAL LEAK in {mode}: {leak}"
            # 2) T=64 finiteness
            l64 = m(x[:1], think_steps=64)
            assert torch.isfinite(l64).all(), f"Non-finite at T=64 in {mode}"
        # 3) Multi-depth grad flow
        m.train()
        m.zero_grad()
        hm = m.forward_multi_depth(x, depths=(1, 4))
        loss = hm[4].square().mean() + 0.25 * hm[1].square().mean()
        loss.backward()
        if mode == "dual_bank_live":
            assert m.core_wh is not None and m.core_wh.weight.grad is not None and float(m.core_wh.weight.grad.abs().sum()) > 0
            # 4) Verify exact 0 extra params vs frozen_kv, exact -ln(2) measure identity, AND L>1024 chunked path
            m_f = FERNv5DualBankLM(kv_mode="frozen_kv", w_draft=12, **common)
            assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in m_f.parameters()), "Extra params!"
            m_mn = FERNv5DualBankLM(kv_mode="dual_bank_live", w_draft=12, measure_norm=True, **common).eval()
            with torch.no_grad():
                lyr0 = m_mn.rec_layers[0]
                z0 = torch.randn(1, 24, 128)
                sc0 = lyr0.precompute_scales(z0.dtype)
                kv0 = lyr0.build_kv(z0, None)
                out_single = lyr0.cross_attn(z0, kv0, orig_pos=None, scales=sc0)
                out_dual_eq = m_mn._dual_bank_core_attn(lyr0, 0, z0, kv0, sc0)
                eq_err = float((out_single - out_dual_eq).abs().max().item())
                assert eq_err < 1e-5, f"-ln(2) measure identity violated: {eq_err}"
                x_long = torch.randint(1, 256, (1, 1088))
                lg_long = m_mn(x_long, think_steps=2)
                assert torch.isfinite(lg_long).all(), "Non-finite on L>1024 chunked path"
                print(f"  [PASS] measure_norm -ln(2) exact parity err={eq_err:.2e} (<1e-5)")
                # 5) Hole-Free Sparse Dual-Bank exact -ln(2) parity, causality, padded eval B=2==B=1, AC-JEPA & TBPTT-2!
                orig_p = torch.tensor([[2, 5, 9, 14, 19, 23]], dtype=torch.long)
                z_sub = z0.gather(1, orig_p.unsqueeze(-1).expand(1, 6, 128))
                out_sp_single = lyr0.cross_attn(z_sub, kv0, orig_pos=orig_p, scales=sc0)
                out_sp_dual = m_mn._dual_bank_core_attn(lyr0, 0, z_sub, kv0, sc0, orig_pos=orig_p)
                sp_err = float((out_sp_single - out_sp_dual).abs().max().item())
                assert sp_err < 1e-5, f"Sparse Dual-Bank -ln(2) parity violated: {sp_err}"
                print(f"  [PASS] sparse_dual_bank -ln(2) exact parity err={sp_err:.2e} (<1e-5)")
            m_sp = FERNv5DualBankLM(
                kv_mode="dual_bank_live", w_draft=12, measure_norm=True,
                vocab_size=256, d_model=128, n_heads=4, d_ff=256, core_d_ff=64, conv_k=4,
                n_prelude=1, n_core_layers=2, n_coda=1, n_kv_heads=2,
                core_pos_enc="hybrid_damped_rope", router_mode="priced", tbptt_steps=2, aux_obj="ac_jepa",
            )
            m_sp.train()
            m_sp.zero_grad()
            h_sp, aux_sp, r_cost = m_sp(x, think_steps=4, compute_aux=True, return_hidden_only=True, adaptive=True, top_frac=0.25, return_router_cost=True)
            (h_sp.square().mean() + 0.1 * aux_sp + r_cost).backward()
            assert m_sp.core_wh is not None and float(m_sp.core_wh.weight.grad.abs().sum()) > 0
            assert m_sp.router_head is not None and float(m_sp.router_head.weight.grad.abs().sum()) > 0
            assert m_sp.jepa_fc1 is not None and float(m_sp.jepa_fc1.weight.grad.abs().sum()) > 0
            m_sp.eval()
            with torch.no_grad():
                m_sp.router_tau.fill_(0.49)
                l_b2 = m_sp(x, think_steps=4, adaptive=True)
                l_b0 = m_sp(x[:1], think_steps=4, adaptive=True)
                l_b1 = m_sp(x[1:], think_steps=4, adaptive=True)
                pad_err = float(max((l_b2[:1] - l_b0).abs().max().item(), (l_b2[1:] - l_b1).abs().max().item()))
                assert pad_err < 1e-4, f"Sparse Dual-Bank eval B=2!=B=1 parity err={pad_err}"
            print(f"  [PASS] sparse_dual_bank train+AC-JEPA+TBPTT2+eval_B2_parity (err={pad_err:.2e})")
            # 6) Verify SIGReg (isotropic Gaussian < collapsed) & local STP (collinear == 0 < random) + grad flow
            z_iso = torch.randn(256, 128)
            z_col = torch.randn(256, 1) * torch.ones(1, 128) + 0.05 * torch.randn(256, 128)
            sr_iso = float(sigreg_isotropic_loss(z_iso).item())
            sr_col = float(sigreg_isotropic_loss(z_col).item())
            assert sr_col > 5.0 * sr_iso, f"SIGReg failed to separate collapse ({sr_col:.4f} vs {sr_iso:.4f})"
            t_lin = torch.arange(32, dtype=torch.float32).view(1, 32, 1) * torch.randn(2, 1, 128) + torch.randn(2, 1, 128)
            stp_lin = float(semantic_tube_loss(t_lin).item())
            stp_rnd = float(semantic_tube_loss(torch.randn(2, 32, 128)).item())
            assert stp_lin < 1e-4 and stp_rnd > 0.5, f"STP sanity failed ({stp_lin:.4f} vs {stp_rnd:.4f})"
            m.train()
            m.zero_grad()
            hm_c, c_states = m.forward_multi_depth(x, depths=(1, 4), return_core_states=True)
            l_sr = sigreg_isotropic_loss(c_states[4])
            l_stp = semantic_tube_loss(c_states[4])
            l_c1d = c1_dispersive_loss(c_states[4], c_states[1])
            l_spc = spec_c1_dispersive_loss(c_states[4], c_states[1])
            # Verify exact O(d) rotation invariance of spec_c1_dispersive_loss!
            q_orth, _ = torch.linalg.qr(torch.randn(128, 128))
            z_a = torch.randn(2, 32, 128)
            z_b = z_a @ q_orth
            l_rot0 = float(spec_c1_dispersive_loss(z_a, z_a).item())
            l_rot1 = float(spec_c1_dispersive_loss(z_b, z_a).item())
            assert abs(l_rot0 - l_rot1) < 1e-4, f"Spec-C1 not O(d)-invariant: {l_rot0} vs {l_rot1}"
            loss_m = hm_c[4].square().mean() + 0.1 * (l_sr + l_stp + l_c1d + l_spc)
            loss_m.backward()
            assert m.core_wh is not None and float(m.core_wh.weight.grad.abs().sum()) > 0
            print(f"  [PASS] SIGReg={float(l_sr.detach()):.3f} | STP={float(l_stp.detach()):.3f} | C1-Disp={float(l_c1d.detach()):.3f} | Spec-C1={float(l_spc.detach()):.3f} (O(d) err={abs(l_rot0-l_rot1):.1e})")
        print(
            f"  [PASS] {mode:15s} | causal_leak=0.0 | T64_finite=True | "
            f"KV@L2048 T16={m.analytical_kv_mb(2048, 16):.2f}MB T64={m.analytical_kv_mb(2048, 64):.2f}MB"
        )
    # 7) Verify Round-6 parameter-free Norm-Locked Cumulative Residual (`state_mix="cum_norm"`, beta in {0.0, 0.2})
    m_base = FERNv5DualBankLM(kv_mode="dual_bank_live", w_draft=12, measure_norm=True, **common)
    n_base = sum(p.numel() for p in m_base.parameters())
    for beta in (0.0, 0.20):
        mc = FERNv5DualBankLM(
            kv_mode="dual_bank_live", w_draft=12, measure_norm=True,
            state_mix="cum_norm", anchor_beta=beta, **common,
        ).eval()
        assert mc.core_wh is None and mc.core_h_norm is None
        n_c = sum(p.numel() for p in mc.parameters())
        assert n_base - n_c == 128 * 128 + 128, f"Unexpected param delta: {n_base - n_c}"
        with torch.no_grad():
            x0, _, _, _ = mc.encode_prelude(x[:1])
            scs = [l.precompute_scales(x0.dtype) for l in mc.rec_layers]
            h1_ref, kvs_c = mc._first_pass_and_build_kvs(x0, None, scs)
            h1_step = mc._step_rec(x0, x0, kvs_c, scs, orig_pos=None)
            t0_err = float((h1_ref - h1_step).abs().max().item())
            assert t0_err < 1e-5, f"cum_norm beta={beta} t=0 time-homogeneity violated: {t0_err}"
            xp = x[:1].clone()
            xp[0, 15] = (xp[0, 15] % 250) + 1
            leak_c = float((mc(x[:1], think_steps=4)[:, :15] - mc(xp, think_steps=4)[:, :15]).abs().max().item())
            assert leak_c == 0.0, f"cum_norm beta={beta} causal leak: {leak_c}"
            l64_c = mc(x[:1], think_steps=64)
            assert torch.isfinite(l64_c).all(), f"cum_norm beta={beta} non-finite at T=64"
        mc.train()
        mc.zero_grad()
        hm_c = mc.forward_multi_depth(x, depths=(1, 4))
        (hm_c[4].square().mean() + 0.25 * hm_c[1].square().mean()).backward()
        g_norm = sum(float(p.grad.abs().sum()) for p in mc.rec_layers.parameters() if p.grad is not None)
        assert g_norm > 0.0
        print(
            f"  [PASS] cum_norm beta={beta:.2f} | params=-{n_base-n_c} | t0_homog_err={t0_err:.2e} | "
            f"causal_leak=0.0 | T64_finite=True | KV@L2048 T16={mc.analytical_kv_mb(2048, 16):.2f}MB T64={mc.analytical_kv_mb(2048, 64):.2f}MB"
        )


if __name__ == "__main__":
    _self_test()
