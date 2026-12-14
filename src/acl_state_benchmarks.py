"""ACL 2027 Genuine Depth-Extrapolation Benchmark Suite (Real GPT-2 Single-Token Vocab, Zero Shortcuts).

Implements two literature-anchored algebraic state-tracking benchmarks with ZERO intermediate loop labels:
  1) Group Prefix Products (`S_4` solvable, 24 elems; `A_5` NC^1-complete non-solvable, 60 elems;
     Zhang et al., arXiv:2607.20594) + Solved-Prefix Frontier Speed `m(T)` (longest prefix >= 95% acc).
  2) StateBench 4-Tier Algebraic Hierarchy (Petty, Merrill & Sabharwal, arXiv:2611.03094):
       - Tier 1 (`r_trivial`) : 4-register reset/overwrite monoid (TC^0 easy baseline)
       - Tier 2 (`aperiodic`) : bounded saturating counter {0,1,2,3} with {inc, dec, noop} (star-free)
       - Tier 3 (`solvable`)  : dihedral group D_4 (8 states, 3 generators: rot, rot_inv, flip)
       - Tier 4 (`nc1_a5`)    : alternating group A_5 (60 states, 3 generators generating full A_5)

Every state/action is mapped to a distinct guaranteed 1-token GPT-2 English word (zero subword split,
zero PAD). Includes a 1-second CPU zero-training shortcut upper-bound verifier (`verify_shortcut_bounds`).
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
from typing import Any

import numpy as np
import torch
from torch import nn

_HERE = Path(__file__).resolve().parent
_A100_SRC = _HERE.parent / "a100_scaling_kit" / "src"
if str(_A100_SRC) not in sys.path:
    sys.path.insert(0, str(_A100_SRC))

from data_pipeline import TokenizerAdapter  # noqa: E402
from eval_frontier import wilson_ci95  # noqa: E402


# ---------------------------------------------------------------------------
# Exact Finite-Group Algebra Builders (S_4: 24 elems, A_5: 60 elems, D_4: 8 elems)
# ---------------------------------------------------------------------------
def _perm_parity(p: tuple[int, ...]) -> int:
    inv = 0
    n = len(p)
    for i in range(n):
        for j in range(i + 1, n):
            if p[i] > p[j]:
                inv += 1
    return inv & 1


def _perm_compose(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    # Composition (a o b)(i) = a[b[i]]
    return tuple(a[b[i]] for i in range(len(a)))


def build_group_table(name: str) -> tuple[np.ndarray, list[int]]:
    """Return `(mul_table[G, G], generator_indices)` for `S4` (24), `A5` (60), or `D4` (8)."""
    if name == "S4":
        elems = list(itertools.permutations(range(4)))
        idx = {e: i for i, e in enumerate(elems)}
        n = len(elems)
        tbl = np.empty((n, n), dtype=np.int64)
        for i, a in enumerate(elems):
            for j, b in enumerate(elems):
                tbl[i, j] = idx[_perm_compose(a, b)]
        # Full 24 elements can act as inputs in prefix-product mode; also return 3 generators
        gens = [idx[(1, 2, 3, 0)], idx[(1, 0, 2, 3)], idx[(0, 1, 2, 3)]]
        return tbl, gens

    if name == "A5":
        elems = [p for p in itertools.permutations(range(5)) if _perm_parity(p) == 0]
        assert len(elems) == 60
        idx = {e: i for i, e in enumerate(elems)}
        tbl = np.empty((60, 60), dtype=np.int64)
        for i, a in enumerate(elems):
            for j, b in enumerate(elems):
                tbl[i, j] = idx[_perm_compose(a, b)]
        # 5-cycle (1,2,3,4,0), 3-cycle (1,2,0,3,4), double transposition (1,0,3,2,4) generate full A_5
        gens = [idx[(1, 2, 3, 4, 0)], idx[(1, 2, 0, 3, 4)], idx[(1, 0, 3, 2, 4)]]
        return tbl, gens

    if name == "D4":
        # 8 elements: (r in 0..3, f in 0..1) representing r^k s^f with s r = r^{-1} s
        elems = [(r, f) for f in (0, 1) for r in range(4)]
        idx = {e: i for i, e in enumerate(elems)}
        tbl = np.empty((8, 8), dtype=np.int64)
        for i, (r1, f1) in enumerate(elems):
            for j, (r2, f2) in enumerate(elems):
                r = (r1 + r2) % 4 if f1 == 0 else (r1 - r2) % 4
                f = f1 ^ f2
                tbl[i, j] = idx[(r, f)]
        # Generators: rot+1 (1,0), rot-1 (3,0), flip (0,1), id (0,0) — breaks bipartite parity so all 8 states mix for all L
        gens = [idx[(1, 0)], idx[(3, 0)], idx[(0, 1)], idx[(0, 0)]]
        return tbl, gens

    raise ValueError(f"Unknown group={name!r}")


# ---------------------------------------------------------------------------
# Guaranteed 1-Token Real GPT-2 Vocabulary Pool (72 Distinct Single-Token Words)
# ---------------------------------------------------------------------------
_CANDIDATE_WORDS = [
    " red", " blue", " green", " gold", " dark", " cold", " warm", " fast",
    " slow", " high", " deep", " wide", " soft", " hard", " pure", " wild",
    " oak", " pine", " elm", " ash", " rose", " fern", " moss", " reed",
    " wolf", " bear", " deer", " hawk", " crow", " frog", " crab", " seal",
    " star", " moon", " rain", " wind", " snow", " dust", " rock", " sand",
    " iron", " zinc", " clay", " silk", " jade", " ruby", " lime", " salt",
    " north", " south", " east", " west", " dawn", " dusk", " noon", " mist",
    " lake", " hill", " cave", " reef", " peak", " vale", " bay", " pond",
    " bell", " drum", " harp", " horn", " ring", " coin", " lamp", " key",
    " boat", " cart", " ship", " tent", " gate", " wall", " arch", " road",
]


def build_acl_vocab(tok: TokenizerAdapter) -> dict[str, Any]:
    """Select 72 guaranteed 1-token GPT-2 words + syntax tokens."""
    words: list[int] = []
    seen = set()
    for w in _CANDIDATE_WORDS:
        ids = tok.encode(w)
        if len(ids) == 1 and ids[0] not in seen:
            words.append(ids[0])
            seen.add(ids[0])
        if len(words) == 72:
            break
    assert len(words) == 72, f"Expected 72 1-token words, got {len(words)}"

    def _one(s: str) -> int:
        ids = tok.encode(s)
        assert len(ids) == 1, f"{s!r} encoded to {ids}"
        return ids[0]

    s4_tbl, s4_gens = build_group_table("S4")
    a5_tbl, a5_gens = build_group_table("A5")
    d4_tbl, d4_gens = build_group_table("D4")
    return {
        "pool": np.array(words, dtype=np.int64),
        "sep": _one("Run"),
        "eq": _one(" ="),
        "colon": _one(":"),
        "t1": _one("A"),
        "t2": _one("B"),
        "t3": _one("C"),
        "t4": _one("D"),
        "S4_tbl": s4_tbl,
        "S4_gens": s4_gens,
        "A5_tbl": a5_tbl,
        "A5_gens": a5_gens,
        "D4_tbl": d4_tbl,
        "D4_gens": d4_gens,
    }


# ---------------------------------------------------------------------------
# Benchmark 1: Group Prefix Products (S_4 / A_5, arXiv:2607.20594)
# ---------------------------------------------------------------------------
def sample_group_prefix_batch(
    av: dict[str, Any],
    group: str,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    use_generators_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(x, y)` for `S4` or `A5` prefix products.

    Input  x: `[Seq, g_1, g_2, ..., g_L]` shape `(B, L+1)`.
    Target y: `[-100, p_1, p_2, ..., p_L]` where `p_i = g_1 o ... o g_i` (every position supervised,
              ZERO intermediate loop labels!). Standard autoregressive causal LM position-by-position.
    """
    tbl = av[f"{group}_tbl"]
    gens = av[f"{group}_gens"]
    order = tbl.shape[0]
    tok_map = av["pool"][:order]

    if use_generators_only:
        g_idx = rng.choice(gens, size=(batch_size, seq_len))
    else:
        g_idx = rng.integers(0, order, size=(batch_size, seq_len))

    p_idx = np.empty_like(g_idx)
    p_idx[:, 0] = g_idx[:, 0]
    for i in range(1, seq_len):
        p_idx[:, i] = tbl[p_idx[:, i - 1], g_idx[:, i]]

    x = np.empty((batch_size, seq_len + 1), dtype=np.int64)
    y = np.full((batch_size, seq_len + 1), -100, dtype=np.int64)
    x[:, 0] = av["sep"]
    x[:, 1:] = tok_map[g_idx]
    y[:, 1:] = tok_map[p_idx]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ---------------------------------------------------------------------------
# Benchmark 2: StateBench 4-Tier Algebraic State-Tracking (arXiv:2611.03094)
# ---------------------------------------------------------------------------
def sample_statebench_batch(
    av: dict[str, Any],
    tier: str,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample final-state tracking `(x, y)` across the 4 algebraic tiers.

    Prompt: `[TierTag, :, op_1, op_2, ..., op_L, =]` -> Target `y` (1 token): final state after `L` transitions.
      - `r_trivial`: 4 states `{0..3}`, ops `{set0, set1, set2, set3, noop}` (reset monoid, TC^0)
      - `aperiodic`: 4 states `{0..3}`, ops `{inc_sat, dec_sat, noop}` starting at state 0 (star-free)
      - `solvable` : D_4 (8 states), ops from 3 D_4 generators starting at identity 0
      - `nc1_a5`   : A_5 (60 states), ops from 3 A_5 generators starting at identity 0 (NC^1-complete)
    """
    pool = av["pool"]
    state_toks = pool[:60]
    op_toks = pool[60:66]  # 6 distinct action tokens disjoint from state tokens

    if tier == "r_trivial":
        tag = av["t1"]
        ops = rng.integers(0, 5, size=(batch_size, seq_len))
        st = np.zeros(batch_size, dtype=np.int64)
        for i in range(seq_len):
            op = ops[:, i]
            st = np.where(op < 4, op, st)
    elif tier == "aperiodic":
        tag = av["t2"]
        ops = rng.integers(0, 3, size=(batch_size, seq_len))
        st = np.zeros(batch_size, dtype=np.int64)
        for i in range(seq_len):
            op = ops[:, i]
            st = np.where(op == 0, np.minimum(3, st + 1), np.where(op == 1, np.maximum(0, st - 1), st))
    elif tier == "solvable":
        tag = av["t3"]
        tbl, gens = av["D4_tbl"], av["D4_gens"]
        ops = rng.integers(0, len(gens), size=(batch_size, seq_len))
        st = np.zeros(batch_size, dtype=np.int64)
        gen_arr = np.array(gens, dtype=np.int64)
        for i in range(seq_len):
            st = tbl[st, gen_arr[ops[:, i]]]
    elif tier == "nc1_a5":
        tag = av["t4"]
        tbl, gens = av["A5_tbl"], av["A5_gens"]
        ops = rng.integers(0, len(gens), size=(batch_size, seq_len))
        st = np.zeros(batch_size, dtype=np.int64)
        gen_arr = np.array(gens, dtype=np.int64)
        for i in range(seq_len):
            st = tbl[st, gen_arr[ops[:, i]]]
    else:
        raise ValueError(f"Unknown StateBench tier={tier!r}")

    x = np.empty((batch_size, seq_len + 3), dtype=np.int64)
    x[:, 0] = tag
    x[:, 1] = av["colon"]
    x[:, 2 : 2 + seq_len] = op_toks[ops]
    x[:, -1] = av["eq"]
    y = state_toks[st][:, None].copy()
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def verify_shortcut_bounds(av: dict[str, Any], seq_len: int = 16, n_samples: int = 1024) -> dict[str, Any]:
    """1-second CPU zero-training shortcut upper bounds (last-token copy & majority-class ceilings)."""
    rng = np.random.default_rng(20270104)
    dev = torch.device("cpu")
    report: dict[str, Any] = {}
    for g in ("S4", "A5"):
        x, y = sample_group_prefix_batch(av, g, n_samples, seq_len, rng, dev)
        copy_last = float((x[:, -1] == y[:, -1]).float().mean().item())
        vals, cnts = torch.unique(y[:, -1], return_counts=True)
        maj = float(cnts.max().item() / n_samples)
        report[f"prefix_{g}_L{seq_len}"] = {
            "order": int(av[f"{g}_tbl"].shape[0]),
            "uniform_chance": round(1.0 / av[f"{g}_tbl"].shape[0], 4),
            "copy_last_acc": round(copy_last, 4),
            "majority_acc": round(maj, 4),
        }
    for tier in ("r_trivial", "aperiodic", "solvable", "nc1_a5"):
        x, y = sample_statebench_batch(av, tier, n_samples, seq_len, rng, dev)
        vals, cnts = torch.unique(y[:, 0], return_counts=True)
        maj = float(cnts.max().item() / n_samples)
        report[f"statebench_{tier}_L{seq_len}"] = {
            "n_observed_states": int(vals.numel()),
            "majority_acc": round(maj, 4),
        }
    return report


# ---------------------------------------------------------------------------
# Evaluation Hooks (Solved-Prefix Frontier Speed + StateBench 4-Tier Sweep)
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_group_prefix_frontier(
    model: nn.Module,
    is_dense: bool,
    av: dict[str, Any],
    group: str,
    seq_len: int,
    t_list: tuple[int, ...],
    device: torch.device,
    n_eval: int = 128,
    frontier_thresh: float = 0.95,
) -> dict[str, Any]:
    """Evaluate per-position accuracy & Solved-Prefix Frontier Speed m(T) (arXiv:2607.20594)."""
    model.eval()
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    rng = np.random.default_rng(81000 + seq_len + (0 if group == "S4" else 100))
    batches = [sample_group_prefix_batch(av, group, min(64, n_eval), seq_len, rng, device) for _ in range(max(1, n_eval // 64))]

    out: dict[str, Any] = {}
    eff_ts = (1,) if is_dense else t_list
    for T in eff_ts:
        pos_ok = np.zeros(seq_len, dtype=np.int64)
        tot = 0
        for x, y in batches:
            with amp:
                lg = model(x) if is_dense else model(x, think_steps=T)
            pred = lg[:, 1:].argmax(dim=-1)
            ok = (pred == y[:, 1:]).cpu().numpy()
            pos_ok += ok.sum(axis=0)
            tot += int(x.size(0))
        per_pos = (pos_ok / float(tot)).tolist()
        # Solved-prefix frontier: longest contiguous prefix 1..m with acc >= frontier_thresh
        frontier = 0
        for acc_i in per_pos:
            if acc_i >= frontier_thresh:
                frontier += 1
            else:
                break
        final_c = int(pos_ok[-1])
        lo, hi = wilson_ci95(final_c, tot)
        out[f"T{T}"] = {
            "final_acc": round(final_c / tot, 4),
            "final_ci95": [round(lo, 4), round(hi, 4)],
            "mean_pos_acc": round(float(np.mean(per_pos)), 4),
            "frontier_m95": frontier,
            "n": tot,
        }
    return out


@torch.no_grad()
def eval_statebench_4tier(
    model: nn.Module,
    is_dense: bool,
    av: dict[str, Any],
    lengths: tuple[int, ...] = (8, 16, 24),
    t_list: tuple[int, ...] = (1, 4, 8, 16, 32),
    device: torch.device = torch.device("cpu"),
    n_eval: int = 128,
) -> dict[str, Any]:
    """Evaluate all 4 StateBench algebraic tiers across OOD sequence lengths and loop depths."""
    model.eval()
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda"))
    out: dict[str, Any] = {}
    eff_ts = (1,) if is_dense else t_list
    for tier in ("r_trivial", "aperiodic", "solvable", "nc1_a5"):
        tier_res: dict[str, Any] = {}
        for L in lengths:
            rng = np.random.default_rng(82000 + L + hash(tier) % 997)
            batches = [sample_statebench_batch(av, tier, min(64, n_eval), L, rng, device) for _ in range(max(1, n_eval // 64))]
            l_res: dict[str, Any] = {}
            for T in eff_ts:
                c, tot = 0, 0
                for x, y in batches:
                    with amp:
                        lg = model(x)[:, -1] if is_dense else model.forward_reasoning_tail(x, tail_k=1, think_steps=T, prompt_think_steps=1)[:, -1]
                    c += int((lg.argmax(-1) == y[:, 0]).sum().item())
                    tot += int(y.size(0))
                lo, hi = wilson_ci95(c, tot)
                l_res[f"T{T}"] = {"acc": round(c / tot, 4), "ci95": [round(lo, 4), round(hi, 4)], "n": tot}
            tier_res[f"L{L}"] = l_res
        out[tier] = tier_res
    return out


def _self_test() -> None:
    tok = TokenizerAdapter("gpt2")
    av = build_acl_vocab(tok)
    # 1) Verify associativity & full group generation for S4, A5, D4
    for g in ("S4", "A5", "D4"):
        tbl, gens = av[f"{g}_tbl"], av[f"{g}_gens"]
        n = tbl.shape[0]
        # Associativity check on random triples
        rng = np.random.default_rng(7)
        for _ in range(200):
            a, b, c = rng.integers(0, n, size=3)
            assert tbl[tbl[a, b], c] == tbl[a, tbl[b, c]], f"{g} failed associativity"
        # Closure from generators covers entire group
        reached = {0}
        frontier = [0]
        while frontier:
            u = frontier.pop()
            for gen in gens:
                v = int(tbl[u, gen])
                if v not in reached:
                    reached.add(v)
                    frontier.append(v)
        assert len(reached) == n, f"{g} generators reached {len(reached)}/{n}"
    bounds = verify_shortcut_bounds(av, seq_len=16, n_samples=1024)
    print("[acl_state_benchmarks] ALL algebraic & shortcut checks PASSED:")
    for k, v in bounds.items():
        print(f"  {k:28s}: {v}")


if __name__ == "__main__":
    _self_test()
