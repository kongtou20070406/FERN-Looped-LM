<div align="center">

# FERN: Eliminating Implicit Clocks in Looped Language Models

**Jiajun Xu**  
*College of Robotics, Beijing Union University*

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(Preprint)-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](paper/FERN_preprint.pdf)
[![Weights](https://img.shields.io/badge/Weights-HuggingFace%20(50M%20%26%20125M)-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/kongtou2077/FERN-125M)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.5-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](requirements.txt)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=flat-square)](LICENSE)

[**Paper PDF**](paper/FERN_preprint.pdf) · [**HF Weights**](https://huggingface.co/kongtou2077/FERN-125M) · [**Quickstart**](#quickstart) · [**Architecture**](#architecture) · [**Results**](#headline-results) · [**Reproduce**](#reproducing-experiments) · [**Citation**](#citation)

</div>

> [!IMPORTANT]
> **Fixed-Evidence Recurrent Network (FERN)** removes explicit step indices, drifting residual norms, and attention measure jumps from weight-tied looped language models. Trained only up to depth $T \le 4$ and length $L = 2048$, **125M FERN** extrapolates flatly to **$T = 2^{15} = 32{,}768$ iterations (196,608 effective Core layers)** at constant **21.5 MB** BF16 KV memory, supports hole-free zero-parameter early exit cutting Core compute by **38.1%** without quality loss, and gains **+51.6 pp** purely from test-time unrolling on unseen-length non-Abelian group state tracking ($50\text{M}$).
>
> **Positional Encoding Clarification (Updated 2026-12-15):** In our 125M runs below, FERN's Core layers use `hybrid_damped_rope` (half-head ALiBi slopes + RoPE; Prelude/Coda use bare RoPE), whereas the Dense, Ouro, and Huginn 125M baselines use bare RoPE. Thanks to `@dubnubdubnub` for independently replicating FERN at 50M and flagging this confound: their 50M ablation confirmed that (a) the long-context NLL margin (`L=8192/32768`) comes primarily from ALiBi rather than the loop architecture, while (b) FERN's zero-drift depth extrapolation (`Δ T4→256 = -0.0001`) and constant KV footprint hold identically with bare RoPE (zero ALiBi). We are running a full 6-arm 50M positional-encoding matrix (adding matched ALiBi to Dense, Ouro, and Huginn alongside bare-RoPE FERN) and will publish the numbers & weights here once complete.

<p align="center">
  <img src="assets/fern_2n_clean.png" alt="FERN 2^n Depth, KV Memory, 16x Length, and 50M Algorithmic Extrapolation" width="96%">
  <br>
  <sub><b>Figure 1.</b> Matched 125M comparison (FERN, Ouro, Huginn at 2.0B tokens; Iso-FLOP Dense at 2.5B tokens) across $2^n$ depth extrapolation up to $T=2^{15}$, analytical BF16 KV cache footprint vs. a single 80 GB H100, $16\times$ context-length extrapolation up to $L=32{,}768$, and 50M Iso-FLOP unseen-length non-Abelian state tracking ($L_{\text{train}}\le 8 \to L_{\text{test}}=16$).</sub>
</p>

> **Release Scope (v1):** This repository releases the complete **50M & 125M** codebase, training/evaluation pipelines, three-clock mechanistic audit suite, verified JSON logs, and the [preprint PDF](paper/FERN_preprint.pdf). Larger-scale checkpoints and follow-up experiments will be added in v2.
>
> **Preprint:** Included in [`paper/FERN_preprint.pdf`](paper/FERN_preprint.pdf) — currently seeking an arXiv `cs.CL` endorsement (code `SEGRFI`, see [Issue #1](https://github.com/kongtou20070406/FERN-Looped-LM/issues/1)).

---

## Quickstart

### 1. Install & Verify Mathematical Invariants (2 Seconds on CPU)

Run the self-contained invariant test suite immediately after cloning to verify exact **zero-homogeneous anchoring**, exact **$-\ln 2$ measure conservation**, and **multi-depth causal blindness** on CPU:

```bash
pip install -r requirements.txt
pytest tests/test_fern_invariants.py
```

### 2. Minimal Forward Pass (`from src import FERNv5DualBankLM`)

```python
import torch
from src import FERNv5DualBankLM

model = FERNv5DualBankLM(
    kv_mode="dual_bank_live", w_draft=256, measure_norm=True, use_flex_dual_bank=True,
    jepa_dim=None, vocab_size=50304, d_model=768, n_heads=12, n_kv_heads=4,
    d_ff=3072, core_d_ff=2944, conv_k=4, n_prelude=2, n_core_layers=6, n_coda=2,
    core_pos_enc="hybrid_damped_rope", router_mode="dense_all", tbptt_steps=0, aux_obj="none",
).cuda().to(torch.bfloat16)

idx = torch.randint(0, 50304, (1, 2048), device="cuda")
logits_t4  = model(idx, think_steps=4)
logits_t64 = model(idx, think_steps=64)  # constant 21.5 MB analytical KV cache
assert model.analytical_kv_mb(2048, 4) == model.analytical_kv_mb(2048, 32768) == 21.5
```

---

## Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" alt="FERN Architecture: Zero-Homogeneous Anchor and Measure-Balanced Dual-Bank Attention" width="96%">
  <br>
  <sub><b>Figure 2.</b> FERN couples a static Prelude ($x_0$), a weight-tied $N_c$-layer Core iterated $T$ times with constant $O(L{+}W)$ Dual-Bank KV caching, and a shallow Coda + LM Head.</sub>
</p>

Most looped language models leak iteration progress through three clock pathways: explicit step indices (**Clock 1**), unanchored residual norm/direction drift (**Clock 2**), and duplicate-window attention jumps (**Clock 3**). FERN eliminates all three without auxiliary geometric regularizers or learned halting heads:

| Component | Operation | Structural Invariant |
| :--- | :--- | :--- |
| **Zero-Homogeneous Anchor** | $s_t = x_0 + \|x_0\|_{\mathrm{rms}}\, W_h\, \mathrm{RMSNorm}(h_t)$ | Strictly invariant to $\alpha h_t$ ($\forall \alpha > 0$); anchors every pass to Prelude evidence $x_0$ without post-residual clamping. |
| **Measure-Balanced Dual-Bank KV** | Bank 1: frozen full-$L$ $(K_E, V_E)$ <br> Bank 2: in-place window-$W$ $(K_{\mathrm{live}}, V_{\mathrm{live}})$ <br> Overlap logit bias: $c = -\ln 2$ | Constant $O(L{+}W)$ memory across arbitrary $T$; uniquely restores unit prior weight ($0.5{+}0.5=1$ locally, $1$ distantly) for exact step-0 equivalence. |
| **Hole-Free Adaptive Depth** | Halted tokens exit Bank 2 and stay readable in Bank 1 (bias $0 \to$ weight $1$) | Zero-parameter early exit leaves no KV holes (`0.0019` vs. `0.3072` nats hard-token loss, **$162\times$ cleaner**). |

---

## Does the Loop Actually Compute, or Is It a Flat Transformer?

A natural question about evidence-anchored loops ($\cos(h_4, x_0) = 0.397$ vs. $0.02\text{--}0.03$ for Huginn/Ouro) is whether the Prelude does all the work while the loop degenerates into a flat Transformer. The answer depends sharply on **whether the task requires sequential depth**:

- **On standard web next-token prediction (125M FineWeb-Edu):** Most natural tokens genuinely settle in 1–4 passes ($\text{NLL}_{T1} = 3.673 \to \text{NLL}_{T4} = 3.651$, $99\%$ settled by $T=4$). Here the architectural requirement is **zero-drift stability past the horizon ($T = 2^{15}$) + constant $O(L)$ KV memory + hole-free early exit**, avoiding Ouro's collapse ($+0.779$ nats by $T=64$) and Huginn's capacity tax ($+0.143$ nats).
- **On true multi-step composition (50M Non-Abelian Group State Tracking, $L_{\text{train}} \le 8 \to L_{\text{test}} = 12, 16$):** Single-pass / Prelude-dominated execution **fails outright** ($T=1$: **4.7%** on $S_4$ $L{=}16$, **8.6%** on $D_4$ $L{=}16$, **14.8%** on $D_4$ $L{=}12$). Unrolling past training depth drives **+51.6 pp** ($3.9\% \to 55.5\%$) on $S_4$ and **+28.1 pp** ($43.0\% \to 71.1\%$) on $D_4$.
- **Direct causal mid-loop state swap (`C0.1` in `results/50m_state_tracking/s42_scale3x_dense_and_bare.json`):** Swapping the recurrent latent state mid-loop on unseen-length $D_4$ ($L{=}12$, $n=128$) collapses exact-match accuracy by **$-42.2$ pp ($97.7\% \to 55.5\%$)**, breaking $47/106$ loop-solved items and directly proving causal reliance on multi-step recurrent state. `scripts/05_clock_mechanistic_audit.py` also includes **Probe 6** (`swap_h1` / `rand_h1` / `zero_h1`) for running mid-loop activation swap and randomization on any LM checkpoint.

---

## Headline Results

### 1. 50M Unseen-Length Algorithmic Depth Emergence ($L_{\text{train}} \le 8,\; T_{\text{train}} \le 4 \to L_{\text{test}} = 16$)

| Task ($5.4\times 10^{16}$ FLOPs) | Model | $T=1$ | $T=4$ | $T=8$ | $T=16/32$ | $\Delta_{>T4}$ | Mid-Loop State Swap (`C0.1`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| $D_4$ ($L=16$) | Dense 6L | 24.2% | — | — | — | — | — |
| $D_4$ ($L=16$) | **FERN Bare** | 8.6% | 43.0% | 70.3% | **71.1%** | **+28.1 pp** | $D_4\,(L{=}12)$: $97.7\% \to 55.5\%$ (**−42.2 pp**) |
| $S_4$ ($L=16$) | Dense 6L | 1.6% | — | — | — | — | — |
| $S_4$ ($L=16$) | **FERN Bare** | 4.7% | 3.9% | 45.3% | **55.5%** | **+51.6 pp** | $T{=}1$ only $4.7\%$ vs. $T{=}16$ $55.5\%$ |

### 2. Matched 125M Pretraining (2.0B Tokens, Identical SHA-256 Shards)

| Model (125M) | Params | NLL$_{T1}$ $\downarrow$ | NLL$_{T4}$ $\downarrow$ | $\Delta_{T4\to 64}$ $\downarrow$ | $L_{8192}$ $\downarrow$ | KV$_{T4}$ / KV$_{T64}$ $\downarrow$ | AVG-6$_{T4}$ $\uparrow$ | AVG-6$_{\text{Ad}}$ $\uparrow$ | MMLU $\uparrow$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense (2.0B, pre-anneal) | 124.8M | 3.629 | — | — | 3.785 | 24.0 / 24.0 MB | 37.15 | — | 24.16 |
| Dense (2.5B, Iso-FLOP) | 124.8M | 3.584 | — | — | 3.776 | 24.0 / 24.0 MB | 38.67 | — | 24.39 |
| Ouro-125M | 123.7M | **3.638** | 3.650 | +0.779 | 3.962 | 80.0 / 1280.0 MB | 37.74 | 37.71 | 23.01 |
| Huginn-125M | 124.6M | 3.799 | 3.794 | −0.0002 | 4.340 | 56.0 / 776.0 MB | 36.99 | 37.15 | 23.20 |
| **FERN Bare (Ours)** | **124.0M** | 3.673 | **3.651** | **0.0000** | **3.679** | **21.5 / 21.5 MB** | **38.06** | **38.12** | **23.45** |

- **Extreme $2^n$ depth ($T = 2^{15} = 32{,}768$):** Across **196,608 effective Core layers**, 125M FERN shifts by $\Delta = -0.0003$ nats ($3.8473 \to 3.8470$) at **21.5 MB** KV, versus **640 GB** (Ouro, $30{,}482\times$) and **384 GB** (Huginn, $18{,}289\times$).
- **Extreme $16\times$ length ($L = 2^{15} = 32{,}768$, $T=16$):** With `hybrid_damped_rope` (ALiBi+RoPE) in Core layers, 125M FERN holds **3.685 NLL (39.9 PPL)** without cache blowup, showing constant $O(L+W)$ Dual-Bank KV composes cleanly with ALiBi length extrapolation (note: Dense/Ouro/Huginn 125M baselines use bare RoPE, so their `L=8192/32768` NLLs are not PE-matched; see the Positional Encoding Clarification above).

### 3. Mechanistic Three-Clock Audit (125M, $n=16{,}384$ Tokens; Probe Chance = 25.0%)

| 125M Model | $\|h_{16}\|/\|h_1\|$ | $\cos(h_4, x_0)$ | Harm$_{T16\mid T4}$ $\downarrow$ | Linear$_{5..16}$ (Shuf) | MLP$_{5..16}$ Raw / Unit | $0.5\times h_1$ Shock $\Delta$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **FERN Bare** | 1.04 | **0.397** | 0.34% | **25.1%** (25.3%) | **25.1% / 25.2%** | **0.0000** |
| Huginn-125M | **1.00** | 0.023 | **0.00%** | **25.0%** (25.0%) | **24.9% / 25.1%** | **0.0000** |
| Ouro-125M | 4.37 | 0.030 | 8.81% | 56.5% (23.8%) | 75.5% / 62.4% | +0.0470 |

- **Causal Bank 2 intervention (FERN, $T=4$):** Dropping Bank 2 raises NLL by `+0.01639` (95% CI `[+0.01297, +0.01981]`); freezing Bank 2 at $T=1$ raises NLL by `+0.00178` (`[+0.00022, +0.00335]`; hard tokens `+0.00224`).
- **Mid-loop activation swap / randomization (Probe 6):** Run `scripts/05_clock_mechanistic_audit.py` on any checkpoint to measure paired `swap_h1`, `rand_h1`, and `zero_h1` causal deltas and KLs.

---

## Reproducing Experiments

<details open>
<summary><b>125M Pretraining, Evaluation, Three-Clock Audit &amp; 2<sup>n</sup> Stress Tests</b></summary>

```bash
# 1. Build deterministic 125M Stage-1 + Stage-2 shards (2.0B tokens)
python scripts/01_prepare_data.py --out-dir data/fern_125m --total-tokens 2000000000

# 2. Train 125M FERN Bare (single-GPU or multi-GPU torchrun)
torchrun --nproc_per_node=2 scripts/02_train_fern.py \
  --scale 125M --arch fern --reg none \
  --data-dir data/fern_125m --out-dir outputs/125m_fern_bare \
  --total-tokens 2000000000 --compile --grad-ckpt

# 3. Unified evaluation (T=1..64 depth sweep, L=2k..8k length sweep, adaptive depth, lm-eval AVG-6)
python scripts/03_eval_all.py \
  --ckpt outputs/125m_fern_bare/ckpt_final.pt \
  --data-dir data/fern_125m --out outputs/125m_fern_bare/eval_t4.json

# 4. Mechanistic three-clock audit (linear + 2-layer MLP probes, 0.5x shock, -ln 2 & Bank 2 interventions)
python scripts/05_clock_mechanistic_audit.py \
  --ckpt outputs/125m_fern_bare/ckpt_final.pt \
  --data-dir data/fern_125m --out outputs/125m_fern_bare/clock_audit.json

# 5. Extreme 2^n depth (T=1..32,768) & 16x length (L=2k..32k) stress test
python scripts/06_extreme_2n_stress.py \
  --ckpt outputs/125m_fern_bare/ckpt_final.pt \
  --val-bin data/fern_125m/val.bin --max-depth 32768 --max-len 32768 \
  --out outputs/125m_fern_bare/stress_2n.json
```

</details>

<details>
<summary><b>50M Unseen-Length Non-Abelian Group Tracking (D<sub>4</sub> / S<sub>4</sub> / A<sub>5</sub>)</b></summary>

```bash
python experiments/train_50m_manifold_isoflop.py \
  --arms dense_6l_iso,v5_r2_bare_t65 --flop-budget 5.4e16 \
  --out-dir outputs/50m_state_tracking
```

</details>

---

## Repository Map & Pretrained Checkpoints

| Path | Description |
| :--- | :--- |
| [`paper/FERN_preprint.pdf`](paper/FERN_preprint.pdf) | Full 14-page preprint PDF (8-page main body + proofs & extended audits). |
| [`src/fern_v5_dualbank.py`](src/fern_v5_dualbank.py) | Core `FERNv5DualBankLM` (zero-homogeneous anchor, $-\ln 2$ FlexAttention dual-bank KV, early exit). |
| [`src/baselines.py`](src/baselines.py) | Matched `DenseMatchedLM`, `OuroStyleLoopedLM`, and `HuginnStyleLoopedLM`. |
| [`scripts/`](scripts/) | 125M shard builder, DDP trainer, unified evaluator, BF16 exporter, three-clock audit, and $2^n$ stress tests. |
| [`experiments/`](experiments/) | 50M Iso-FLOP unseen-length algebraic state tracking (`D4`, `S4`, `A5`). |
| [`results/`](results/) | Raw verified JSON evaluation logs backing all 50M and 125M tables. |
| [`tests/test_fern_invariants.py`](tests/test_fern_invariants.py) | Fast CPU verification suite for zero-homogeneity, $-\ln 2$ measure conservation, and causality. |

> **Pretrained BF16 Weights (50M & 125M) — Live on HuggingFace:** All 7 BF16 inference checkpoints (`125m_fern_bare`, `125m_ouro`, `125m_huginn`, `125m_dense_2p5b`, `125m_dense_2p0b`, `125m_fern_resreg`, and `50m_fern_bare`) are publicly hosted at [**`kongtou2077/FERN-125M`**](https://huggingface.co/kongtou2077/FERN-125M):
>
> ```python
> from huggingface_hub import hf_hub_download
> ckpt = hf_hub_download("kongtou2077/FERN-125M", "125m/125m_fern_bare_2p0b_bf16.pt")
> ```

---

## Citation

```bibtex
@article{xu2026fern,
  title   = {FERN: Eliminating Implicit Clocks in Looped Language Models},
  author  = {Xu, Jiajun},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

This project is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`).
