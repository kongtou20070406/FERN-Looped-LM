"""Deterministic Stage-1 + Stage-2 Open Parquet Token Shard Builder for FERN 125M.

Features:
  - Multi-threaded Rust `tiktoken.encode_ordinary_batch` tokenization.
  - Atomic `.tmp` -> `os.replace` writes + resume-skip of completed shards.
  - Set `HF_ENDPOINT` in your environment if downloading through a Hugging Face mirror.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import gpuhub  # type: ignore
except ImportError:
    gpuhub = None

STAGE1_SPECS: list[tuple[str, float, str, str | None, tuple[str, ...]]] = [
    ("fineweb_edu", 0.65, "HuggingFaceFW/fineweb-edu", "sample-100BT", ("text",)),
    ("codeparrot", 0.10, "codeparrot/codeparrot-clean-train", None, ("content",)),
    ("stack_smol_xl", 0.10, "bigcode/the-stack-smol-xl", None, ("content",)),
    ("finemath_4p", 0.15, "HuggingFaceTB/finemath", "finemath-4plus", ("text",)),
]

STAGE2_SPECS: list[tuple[str, float, str, str | None, tuple[str, ...]]] = [
    ("finemath_4p", 0.20, "HuggingFaceTB/finemath", "finemath-4plus", ("text",)),
    ("infiwebmath_4p", 0.20, "HuggingFaceTB/finemath", "infiwebmath-4plus", ("text",)),
    ("opencode_inst", 0.15, "nvidia/OpenCodeInstruct", None, ("input", "output")),
    ("codeparrot", 0.15, "codeparrot/codeparrot-clean-train", None, ("content",)),
    ("cosmopedia_v2", 0.15, "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", ("text",)),
    ("fineweb_edu", 0.15, "HuggingFaceFW/fineweb-edu", "sample-100BT", ("text",)),
]


def _num_threads() -> int:
    raw = os.environ.get("GPUHUB_CPUS")
    if raw:
        try:
            return max(1, int(float(raw)) - 1)
        except ValueError:
            pass
    return min(24, max(1, (os.cpu_count() or 8) - 1))


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _extract_text(row: dict[str, Any], cols: tuple[str, ...]) -> str:
    parts = [str(row[c]) for c in cols if c in row and isinstance(row[c], str) and row[c].strip()]
    return "\n\n".join(parts)


def _stream_source(repo: str, cfg: str | None, cols: tuple[str, ...], skip_docs: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
    it = iter(ds)
    for _ in range(skip_docs):
        try:
            next(it)
        except StopIteration:
            return
    for row in it:
        txt = _extract_text(row, cols)
        if len(txt) >= 32:
            yield txt


def _write_mixed_shard(
    out_path: Path,
    total_tokens: int,
    specs: list[tuple[str, float, str, str | None, tuple[str, ...]]],
    seed: int,
    skip_docs_map: dict[str, int] | None = None,
    batch_docs: int = 128,
    carry_iters: dict[str, Iterator[str]] | None = None,
    out_iters: dict[str, Iterator[str]] | None = None,
    carry_gap_docs: int = 128,
) -> dict[str, Any]:
    import tiktoken

    meta_path = out_path.with_suffix(".meta.json")
    if out_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("tokens", -1)) == int(total_tokens):
            print(f"  [{out_path.name}] reusing existing verified shard ({total_tokens/1e6:.1f}M tok)", flush=True)
            return meta

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    n_thr = _num_threads()
    rng = np.random.default_rng(seed)
    weights = np.array([w for _, w, _, _, _ in specs], dtype=np.float64)
    weights /= weights.sum()

    iters: list[Iterator[str]] = []
    for name, _, repo, cfg, cols in specs:
        if carry_iters is not None and name in carry_iters:
            it = carry_iters.pop(name)
            for _ in range(carry_gap_docs):
                try:
                    next(it)
                except StopIteration:
                    break
            print(f"  [{out_path.name}] carrying live stream '{name}' (+{carry_gap_docs} gap docs, 0 re-download)", flush=True)
            iters.append(it)
        else:
            iters.append(_stream_source(repo, cfg, cols, skip_docs=(skip_docs_map or {}).get(name, 0)))
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    arr = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(total_tokens,))
    written = 0
    src_tokens = {name: 0 for name, *_ in specs}
    src_docs = {name: 0 for name, *_ in specs}
    t0 = time.perf_counter()
    log_step = max(2_000_000, total_tokens // 20)
    next_log = log_step

    while written < total_tokens:
        idxs = rng.choice(len(specs), size=batch_docs, p=weights)
        texts: list[str] = []
        names: list[str] = []
        for idx in idxs:
            idx_i = int(idx)
            name, _, repo, cfg, cols = specs[idx_i]
            try:
                txt = next(iters[idx_i])
            except StopIteration:
                iters[idx_i] = _stream_source(repo, cfg, cols, skip_docs=0)
                txt = next(iters[idx_i])
            texts.append(txt)
            names.append(name)

        encoded = enc.encode_ordinary_batch(texts, num_threads=n_thr)
        for name, ids in zip(names, encoded):
            if written >= total_tokens:
                break
            ids.append(eot)
            take = min(len(ids), total_tokens - written)
            arr[written : written + take] = np.asarray(ids[:take], dtype=np.uint16)
            written += take
            src_tokens[name] += take
            src_docs[name] += 1

        if written >= next_log or written >= total_tokens:
            dt = max(1e-3, time.perf_counter() - t0)
            print(
                f"  [{out_path.name}] {written/1e6:7.1f}M / {total_tokens/1e6:7.1f}M tok "
                f"({written / dt / 1e3:,.1f}k tok/s, threads={n_thr})",
                flush=True,
            )
            while next_log <= written:
                next_log += log_step

    arr.flush()
    del arr
    os.replace(tmp_path, out_path)
    meta = {
        "file": out_path.name,
        "tokens": int(total_tokens),
        "dtype": "uint16",
        "sha256": _sha256_file(out_path),
        "source_tokens": src_tokens,
        "source_docs": src_docs,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    tmp_meta = meta_path.with_suffix(".meta.json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    if out_iters is not None:
        for (name, *_), it in zip(specs, iters):
            out_iters[name] = it
    return meta


def _build_smoke_shards(out_dir: Path, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    meta: dict[str, Any] = {"mode": "smoke_offline", "vocab_size": 50304, "shards": {}}
    for name, n_toks in (("val.bin", 32768), ("stage1.bin", 65536), ("stage2.bin", 32768)):
        p = out_dir / name
        tmp = p.with_suffix(".bin.tmp")
        rng.integers(0, 50257, size=(n_toks,), dtype=np.uint16).tofile(tmp)
        os.replace(tmp, p)
        meta["shards"][name] = {"file": name, "tokens": n_toks, "dtype": "uint16", "sha256": _sha256_file(p)}
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare deterministic Stage-1 + Stage-2 shards for FERN 125M")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--total-tokens", type=int, default=2_500_000_000)
    p.add_argument("--val-tokens", type=int, default=10_000_000)
    p.add_argument("--stage1-frac", type=float, default=0.80)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        manifest = _build_smoke_shards(out_dir, args.seed)
        tmp_m = out_dir / "manifest.json.tmp"
        tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(tmp_m, out_dir / "manifest.json")
        print(f"[DATA SMOKE OK] wrote val/stage1/stage2 shards to {out_dir}", flush=True)
        return

    if gpuhub is not None:
        done_cnt = sum((out_dir / f).exists() for f in ("val.bin", "stage1.bin", "stage2.bin"))
        gpuhub.progress(done_cnt)

    s1_toks = int(round(args.total_tokens * args.stage1_frac))
    s2_toks = int(args.total_tokens - s1_toks)
    print(
        f"[DATA PREP] HF_ENDPOINT={os.environ.get('HF_ENDPOINT')} threads={_num_threads()} "
        f"total={args.total_tokens/1e9:.2f}B (stage1={s1_toks/1e9:.2f}B, stage2={s2_toks/1e9:.2f}B, val={args.val_tokens/1e6:.1f}M)",
        flush=True,
    )

    val_spec = [("fineweb_edu", 1.0, "HuggingFaceFW/fineweb-edu", "sample-100BT", ("text",))]
    val_iters: dict[str, Iterator[str]] = {}
    val_meta = _write_mixed_shard(out_dir / "val.bin", args.val_tokens, val_spec, seed=args.seed, out_iters=val_iters)
    if gpuhub is not None:
        gpuhub.saved(1)

    skip_s1 = {"fineweb_edu": val_meta["source_docs"]["fineweb_edu"] + 128}
    s1_iters: dict[str, Iterator[str]] = {}
    s1_meta = _write_mixed_shard(
        out_dir / "stage1.bin", s1_toks, STAGE1_SPECS, seed=args.seed + 1,
        skip_docs_map=skip_s1, carry_iters=val_iters, out_iters=s1_iters,
    )
    if gpuhub is not None:
        gpuhub.saved(2)

    skip_s2 = {k: v + 128 for k, v in s1_meta["source_docs"].items()}
    skip_s2["fineweb_edu"] = skip_s1["fineweb_edu"] + s1_meta["source_docs"]["fineweb_edu"] + 128
    s2_meta = _write_mixed_shard(
        out_dir / "stage2.bin", s2_toks, STAGE2_SPECS, seed=args.seed + 2,
        skip_docs_map=skip_s2, carry_iters=s1_iters,
    )
    if gpuhub is not None:
        gpuhub.saved(3)

    manifest = {
        "mode": "production",
        "tokenizer": "gpt2",
        "vocab_size": 50304,
        "seed": args.seed,
        "stage1_frac": args.stage1_frac,
        "shards": {"val.bin": val_meta, "stage1.bin": s1_meta, "stage2.bin": s2_meta},
    }
    tmp_m = out_dir / "manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, out_dir / "manifest.json")
    print(f"[DATA PREP DONE] manifest -> {out_dir / 'manifest.json'}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid streaming datasets/pyarrow PyGILState_Release abort (exit 134) at interpreter shutdown
    os._exit(0)


if __name__ == "__main__":
    main()
