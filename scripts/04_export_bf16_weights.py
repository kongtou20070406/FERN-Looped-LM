"""Export compact inference/repro bf16 model-only weights (~240 MB for 125M) from training checkpoints.

Strips Adam/Muon optimizer states (~850 MB), casts floating tensors to bfloat16, verifies reload
equivalence into `02_train_fern.build_model`, computes SHA-256 checksums, and writes `weights_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("train_fern_mod", _HERE / "02_train_fern.py")
assert _spec is not None and _spec.loader is not None
_train_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train_mod)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_one(ckpt_path: Path, out_path: Path, verify_reload: bool = True) -> dict[str, Any]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tr_args = dict(blob["args"])
    raw_sd = _train_mod._clean_state_dict(blob["model"])
    bf16_sd: dict[str, torch.Tensor] = {}
    n_params = 0
    for k, v in raw_sd.items():
        if isinstance(v, torch.Tensor):
            n_params += int(v.numel())
            bf16_sd[k] = v.detach().cpu().to(torch.bfloat16) if v.is_floating_point() else v.detach().cpu()
        else:
            bf16_sd[k] = v

    if verify_reload:
        m, _ = _train_mod.build_model(tr_args["arch"], tr_args["scale"], use_flex=False, device=torch.device("cpu"))
        missing, unexpected = m.load_state_dict(bf16_sd, strict=True)
        assert not missing and not unexpected, f"Reload mismatch: missing={missing}, unexpected={unexpected}"
        del m

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": bf16_sd,
        "args": tr_args,
        "step": blob.get("step"),
        "seen_tokens": blob.get("seen_tokens"),
        "dtype": "bfloat16",
        "source_ckpt": str(ckpt_path),
    }
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    src_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    sha = _sha256_file(out_path)
    meta = {
        "source_ckpt": str(ckpt_path),
        "out_path": str(out_path),
        "arch": tr_args["arch"],
        "scale": tr_args["scale"],
        "reg": tr_args.get("reg"),
        "seen_tokens": blob.get("seen_tokens"),
        "n_params": n_params,
        "src_mb": src_mb,
        "bf16_mb": size_mb,
        "sha256": sha,
    }
    print(f"[EXPORT OK] {tr_args['arch']}/{tr_args['scale']} ({tr_args.get('reg')}): {src_mb} MB -> {size_mb} MB | sha256={sha[:12]}", flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Export bf16 model-only weights from FERN training checkpoints")
    p.add_argument("--inputs", nargs="+", required=True, help="List of src_ckpt:out_bf16 pairs")
    p.add_argument("--manifest", type=str, required=True, help="Output JSON manifest path")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()

    records = []
    for spec in args.inputs:
        src_s, dst_s = spec.split(":", 1)
        src_p, dst_p = Path(src_s), Path(dst_s)
        if not src_p.exists():
            print(f"[SKIP] missing {src_p}", flush=True)
            continue
        records.append(export_one(src_p, dst_p, verify_reload=not args.no_verify))

    mp = Path(args.manifest)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps({"exports": records}, indent=2), encoding="utf-8")
    print(f"[MANIFEST SAVED] {len(records)} exports -> {mp}", flush=True)


if __name__ == "__main__":
    main()
