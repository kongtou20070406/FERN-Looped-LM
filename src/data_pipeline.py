"""Frontier Data Pipeline: Streaming FineWeb-Edu (GPT-2 50k BPE, leak-free hash dedup) + Zero-CoT Reasoning Tasks.

Supports:
  1) Automatic HuggingFace streaming of `HuggingFaceFW/fineweb-edu` (`sample-10BT` / `sample-100BT`)
     into compact `uint16` memmap shards (`fineweb_val.npy`, `fineweb_train.npy`), strictly deduplicated
     by document SHA-256 so zero validation documents leak into training.
  2) Respects `HF_ENDPOINT` (e.g. `https://hf-mirror.com`) for clusters behind mirrors.
  3) Offline `--smoke` synthetic corpus for zero-network CI/contract verification.
  4) Zero-PAD Zero-CoT reasoning generators (Python 2-line state tracking, Multi-Op Arithmetic,
     and Real-English Multi-Hop `d=1..8` with strictly disjoint 512-train / 512-test 2-word entities).
"""

from __future__ import annotations

import hashlib
import os
import random
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


class TokenizerAdapter:
    """Unified GPT-2 50304-vocab tokenizer (tiktoken preferred, transformers fallback, byte fallback for smoke)."""

    def __init__(self, mode: str = "gpt2"):
        self.mode = mode
        if mode == "smoke":
            self.vocab_size = 1024
            self.eos_id = 1
            self.pad_id = 0
            self._enc = None
            return

        self.vocab_size = 50304  # GPT-2 50257 padded to multiple of 64 for TensorCore efficiency
        self.eos_id = 50256
        self.pad_id = 50256
        self._backend = None
        try:
            import tiktoken  # type: ignore

            self._enc = tiktoken.get_encoding("gpt2")
            self._backend = "tiktoken"
        except Exception:
            try:
                from transformers import AutoTokenizer  # type: ignore

                try:
                    self._enc = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
                except Exception:
                    self._enc = AutoTokenizer.from_pretrained("gpt2", token=False)
                self._backend = "transformers"
            except Exception as exc:
                raise RuntimeError(
                    "Neither `tiktoken` nor `transformers` GPT-2 tokenizer is available. "
                    "Install with `pip install tiktoken` or use `--smoke`."
                ) from exc

    def encode(self, text: str) -> list[int]:
        if self.mode == "smoke":
            # Deterministic word/char hash into [2, 1023]
            out: list[int] = []
            for tok in text.replace("\n", " \n ").split(" "):
                if not tok:
                    continue
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
                out.append(2 + (h % (self.vocab_size - 2)))
            return out or [2]
        if self._backend == "tiktoken":
            return self._enc.encode(text, disallowed_special=())
        return self._enc.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if self._backend == "tiktoken" and hasattr(self._enc, "encode_ordinary_batch"):
            n_threads = min(8, os.cpu_count() or 4)
            return self._enc.encode_ordinary_batch(texts, num_threads=n_threads)
        return [self.encode(t) for t in texts]

    def decode(self, ids: Iterable[int]) -> str:
        ids_list = [int(i) for i in ids]
        if self.mode == "smoke":
            return " ".join(str(i) for i in ids_list)
        if self._backend == "tiktoken":
            valid = [i for i in ids_list if 0 <= i < 50257]
            return self._enc.decode(valid)
        return self._enc.decode(ids_list)


def prepare_fineweb_shards(
    data_dir: Path,
    tokenizer: TokenizerAdapter,
    train_tokens: int,
    val_tokens: int = 5_000_000,
    hf_dataset: str = "HuggingFaceFW/fineweb-edu",
    hf_config: str = "sample-10BT",
    smoke: bool = False,
) -> tuple[Path, Path]:
    """Ensure leak-free `fineweb_train.npy` and `fineweb_val.npy` exist on disk."""
    data_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"smoke_{train_tokens}" if smoke else f"gpt2_{train_tokens // 1_000_000}m"
    train_path = data_dir / f"fineweb_train_{suffix}.npy"
    val_path = data_dir / f"fineweb_val_{'smoke' if smoke else f'gpt2_{val_tokens // 1_000_000}m'}.npy"

    if train_path.exists() and val_path.exists():
        tr_len = int(np.load(train_path, mmap_mode="r").shape[0])
        va_len = int(np.load(val_path, mmap_mode="r").shape[0])
        if tr_len >= train_tokens and va_len >= val_tokens:
            return train_path, val_path

    if smoke:
        rng = np.random.default_rng(1234)
        # Structured synthetic Markov token stream with non-trivial predictability
        vocab = tokenizer.vocab_size
        def make_stream(n: int, seed: int) -> np.ndarray:
            r = np.random.default_rng(seed)
            arr = np.empty(n, dtype=np.uint16)
            cur = 2
            for i in range(n):
                if r.random() < 0.7:
                    cur = 2 + ((cur * 17 + 13) % (vocab - 2))
                else:
                    cur = int(r.integers(2, vocab))
                arr[i] = cur
            return arr
        np.save(val_path, make_stream(val_tokens, 999))
        np.save(train_path, make_stream(train_tokens, 42))
        return train_path, val_path

    from datasets import load_dataset  # type: ignore

    print(
        f"[data] Streaming {hf_dataset} ({hf_config}) -> val={val_tokens:,} tok, train={train_tokens:,} tok "
        f"(HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'default')})",
        flush=True,
    )
    ds = load_dataset(hf_dataset, name=hf_config, split="train", streaming=True)
    val_hashes: set[bytes] = set()

    val_arr = np.empty(val_tokens, dtype=np.uint16)
    tr_arr = np.empty(train_tokens, dtype=np.uint16)
    v_pos = 0
    t_pos = 0
    eos = tokenizer.eos_id
    batch_texts: list[str] = []
    batch_hashes: list[bytes] = []

    def _flush_batch() -> bool:
        nonlocal v_pos, t_pos
        if not batch_texts:
            return False
        encoded = tokenizer.encode_batch(batch_texts)
        for doc_hash, ids in zip(batch_hashes, encoded):
            if not ids:
                continue
            ids.append(eos)
            tok_np = np.asarray(ids, dtype=np.uint16)
            if v_pos < val_tokens:
                val_hashes.add(doc_hash)
                take = min(len(tok_np), val_tokens - v_pos)
                val_arr[v_pos : v_pos + take] = tok_np[:take]
                v_pos += take
                continue
            if doc_hash in val_hashes:
                continue
            prev_bucket = t_pos // 20_000_000
            take = min(len(tok_np), train_tokens - t_pos)
            tr_arr[t_pos : t_pos + take] = tok_np[:take]
            t_pos += take
            if (t_pos // 20_000_000) > prev_bucket:
                print(f"[data] tokenized {t_pos:,} / {train_tokens:,} train tokens", flush=True)
            if t_pos >= train_tokens:
                batch_texts.clear()
                batch_hashes.clear()
                return True
        batch_texts.clear()
        batch_hashes.clear()
        return False

    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        batch_texts.append(text)
        batch_hashes.append(hashlib.sha256(text.encode("utf-8")).digest()[:16])
        if len(batch_texts) >= 512:
            if _flush_batch():
                break
    if t_pos < train_tokens:
        _flush_batch()

    if v_pos < val_tokens or t_pos < train_tokens:
        raise RuntimeError(f"Stream exhausted early: val={v_pos}/{val_tokens}, train={t_pos}/{train_tokens}")

    tmp_val = val_path.with_suffix(".tmp.npy")
    tmp_tr = train_path.with_suffix(".tmp.npy")
    np.save(tmp_val, val_arr)
    np.save(tmp_tr, tr_arr)
    os.replace(tmp_val, val_path)
    os.replace(tmp_tr, train_path)
    print(f"[data] saved leak-free shards: {val_path.name} ({v_pos:,}), {train_path.name} ({t_pos:,})", flush=True)
    return train_path, val_path


class MemmapBlockSampler:
    """Fast zero-copy random/sequential block sampler over uint16 token memmap."""

    def __init__(self, path: Path, seq_len: int, seed: int = 42, rank: int = 0, world_size: int = 1):
        self.arr = np.load(path, mmap_mode="r") if str(path).endswith(".npy") else np.memmap(path, dtype=np.uint16, mode="r")
        self.n_tokens = int(self.arr.shape[0])
        self.seq_len = seq_len
        self.max_start = self.n_tokens - seq_len - 1
        if self.max_start <= 0:
            raise ValueError(f"Shard {path} has {self.n_tokens} tokens, too short for seq_len={seq_len}")
        self.rng = np.random.default_rng(seed + 1009 * rank)
        self.rank = rank
        self.world_size = world_size

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, self.max_start, size=batch_size)
        x = np.stack([self.arr[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.arr[s + 1 : s + self.seq_len + 1] for s in starts]).astype(np.int64)
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )

    def iter_eval_blocks(self, n_blocks: int, batch_size: int, device: torch.device):
        stride = max(1, (self.max_start) // max(1, n_blocks))
        starts = [min(self.max_start - 1, i * stride) for i in range(n_blocks)]
        for i in range(0, len(starts), batch_size):
            chunk = starts[i : i + batch_size]
            x = np.stack([self.arr[s : s + self.seq_len] for s in chunk]).astype(np.int64)
            y = np.stack([self.arr[s + 1 : s + self.seq_len + 1] for s in chunk]).astype(np.int64)
            yield torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ---------------------------------------------------------------------------
# Zero-CoT Reasoning Generators (Strict Train/Test Disjoint Pools, Zero-PAD)
# ---------------------------------------------------------------------------

_ADJ_POOL = [
    "Amber", "Azure", "Birch", "Brass", "Cedar", "Cinder", "Cobalt", "Copper",
    "Coral", "Crimson", "Dusk", "Elder", "Ember", "Flint", "Frost", "Garnet",
    "Gilded", "Granite", "Hazel", "Hollow", "Indigo", "Iron", "Ivory", "Jade",
    "Jasper", "Lichen", "Linen", "Maple", "Marble", "Misty", "Mossy", "Ochre",
    "Olive", "Onyx", "Opal", "Pebble", "Pine", "Quartz", "Quiet", "Redwood",
    "River", "Russet", "Sable", "Saffron", "Sandy", "Shadow", "Silver", "Slate",
    "Smoky", "Solar", "Spruce", "Steel", "Stone", "Storm", "Tawny", "Timber",
    "Topaz", "Umber", "Velvet", "Verdant", "Violet", "Willow", "Winter", "Woven",
]
_NOUN_POOL = [
    "Arch", "Basin", "Bridge", "Brook", "Cairn", "Canyon", "Cavern", "Cliff",
    "Cove", "Crater", "Crest", "Dale", "Delta", "Dome", "Dune", "Estuary",
    "Falls", "Fen", "Field", "Fjord", "Ford", "Forest", "Forge", "Garden",
    "Gate", "Glade", "Gorge", "Grove", "Harbor", "Heath", "Hill", "Island",
    "Keep", "Knoll", "Lagoon", "Lake", "Ledge", "Marsh", "Meadow", "Mesa",
    "Mill", "Moor", "Pass", "Peak", "Pier", "Plain", "Plaza", "Pond",
    "Port", "Quarry", "Rapids", "Reef", "Ridge", "Ruins", "Shore", "Spire",
    "Spring", "Steppe", "Summit", "Terrace", "Tower", "Vale", "Valley", "Well",
]
_ALL_ENTITIES = [f"{a} {n}" for a in _ADJ_POOL for n in _NOUN_POOL]
TRAIN_ENTITIES = _ALL_ENTITIES[:2048]
TEST_ENTITIES = _ALL_ENTITIES[2048:4096]

_TEMPLATES = (
    lambda u, v: f"From {u} you travel to {v}.",
    lambda u, v: f"The road at {u} leads to {v}.",
    lambda u, v: f"Leaving {u} reaches {v}.",
)
_QUERY_TEMPLATES = (
    lambda s: f" Starting at {s}, the final destination is",
    lambda s: f" Beginning from {s}, you end up at",
)


def make_multichain_multihop_group(
    rng: random.Random,
    hops: int,
    split: str = "train",
    n_chains: int = 3,
) -> list[tuple[str, str]]:
    """Generate `n_chains` isomorphic disjoint chains of identical length `hops`, all edges uniformly shuffled.

    Eliminates ALL positional (`ordered[1]`), sink-degree, and 2-chain elimination shortcuts.
    Returns one `(prompt, answer)` query per chain sharing the exact same shuffled context.
    """
    pool = TRAIN_ENTITIES if split == "train" else TEST_ENTITIES
    need = n_chains * (hops + 1)
    nodes = rng.sample(pool, need)
    chains = [nodes[i * (hops + 1) : (i + 1) * (hops + 1)] for i in range(n_chains)]
    edges = [(c[j], c[j + 1]) for c in chains for j in range(hops)]
    rng.shuffle(edges)
    context = " ".join(rng.choice(_TEMPLATES)(u, v) for u, v in edges)
    q_tmpl = rng.choice(_QUERY_TEMPLATES)
    return [(context + q_tmpl(c[0]), " " + c[-1]) for c in chains]


def make_nl_multihop_sample(
    rng: random.Random,
    hops: int,
    split: str = "train",
    n_chains: int = 3,
) -> tuple[str, str]:
    """Single random query from a shortcut-free `n_chains`-way shuffled multi-hop graph."""
    group = make_multichain_multihop_group(rng, hops=hops, split=split, n_chains=n_chains)
    return rng.choice(group)


def _deterministic_is_test(sig: tuple) -> bool:
    return (zlib.crc32(repr(sig).encode("utf-8")) % 5) == 0


def make_py3_shadow_sample(rng: random.Random, split: str = "train") -> tuple[str, str]:
    """Zero-CoT 3-line Python with variable shadowing and ZERO algebraic cancellation across all 4 sign combos.

    `ans = 2*c1 +- c2 +- c3` (with `c2 != c3` when `op1 != op2`) and deterministic process-invariant train/test split.
    """
    vars_pool = ["x", "y", "a", "b", "m", "n", "p", "q"]
    while True:
        v1, v2 = rng.sample(vars_pool, 2)
        c1 = rng.randint(2, 25)
        c2 = rng.randint(1, 15)
        c3 = rng.randint(1, 15)
        op1 = rng.choice(["+", "-"])
        op2 = rng.choice(["+", "-"])
        if op1 != op2 and c2 == c3:
            continue
        if (split == "test") == _deterministic_is_test((c1, c2, c3, op1, op2)):
            break
    y_val = (c1 + c2) if op1 == "+" else (c1 - c2)
    x_val = (c1 + c3) if op2 == "+" else (c1 - c3)
    ans = x_val + y_val
    prompt = f"{v1} = {c1}\n{v2} = {v1} {op1} {c2}\n{v1} = {v1} {op2} {c3}\nprint({v1} + {v2})\n# output:"
    return prompt, f" {ans}"


def make_arith_sample(rng: random.Random, n_ops: int = 2, split: str = "train") -> tuple[str, str]:
    """Zero-CoT left-to-right multi-op arithmetic with deterministic process-invariant train/test split."""
    while True:
        nums = [rng.randint(1, 20) for _ in range(n_ops + 1)]
        ops = [rng.choice(["+", "-"]) for _ in range(n_ops)]
        if (split == "test") == _deterministic_is_test((tuple(nums), tuple(ops))):
            break
    acc = nums[0]
    expr_parts = [str(nums[0])]
    for op, val in zip(ops, nums[1:]):
        acc = acc + val if op == "+" else acc - val
        expr_parts.append(f"{op} {val}")
    prompt = "Compute: " + " ".join(expr_parts) + " ="
    return prompt, f" {acc}"


def sample_reasoning_tail_batch(
    tokenizer: TokenizerAdapter,
    batch_size: int,
    rng: random.Random,
    device: torch.device,
    task: str = "mixed",
    max_hops: int = 4,
    split: str = "train",
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build an exact-length-matched zero-PAD reasoning batch for `forward_reasoning_tail`.

    Returns `(input_ids, targets, tail_k)` where every sample in the batch has identical total
    length and identical `tail_k`, eliminating ALL padding tokens from attention/Conv1d.
    """
    chosen = task
    if task == "mixed":
        chosen = rng.choice(["mh", "mh", "py3", "arith2", "arith3"])

    # Bucket samples by exact (prompt_len, ans_len) until we collect `batch_size` matching items.
    buckets: dict[tuple[int, int], list[tuple[list[int], list[int]]]] = {}
    for _ in range(batch_size * 40):
        if chosen == "mh":
            hops = rng.randint(1, max_hops)
            p_str, a_str = make_nl_multihop_sample(rng, hops=hops, split=split)
        elif chosen == "py3":
            p_str, a_str = make_py3_shadow_sample(rng, split=split)
        elif chosen == "arith2":
            p_str, a_str = make_arith_sample(rng, n_ops=2, split=split)
        else:
            p_str, a_str = make_arith_sample(rng, n_ops=3, split=split)
        p_ids = tokenizer.encode(p_str)
        a_ids = tokenizer.encode(a_str)
        if not p_ids or not a_ids:
            continue
        key = (len(p_ids), len(a_ids))
        bucket = buckets.setdefault(key, [])
        bucket.append((p_ids, a_ids))
        if len(bucket) >= batch_size:
            pairs = bucket[:batch_size]
            x_list = [p + a[:-1] for p, a in pairs]
            y_list = [a for _, a in pairs]
            x = torch.tensor(x_list, dtype=torch.long, device=device)
            y = torch.tensor(y_list, dtype=torch.long, device=device)
            return x, y, key[1]

    # Fallback: take largest bucket and repeat to batch_size (still 100% zero-PAD)
    best_key = max(buckets.keys(), key=lambda k: len(buckets[k]))
    pairs = buckets[best_key]
    while len(pairs) < batch_size:
        pairs.append(pairs[len(pairs) % len(buckets[best_key])])
    pairs = pairs[:batch_size]
    x = torch.tensor([p + a[:-1] for p, a in pairs], dtype=torch.long, device=device)
    y = torch.tensor([a for _, a in pairs], dtype=torch.long, device=device)
    return x, y, best_key[1]
