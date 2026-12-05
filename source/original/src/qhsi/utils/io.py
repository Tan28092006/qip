"""Ghi kết quả kèm run manifest.

CLAUDE.md §6: mọi con số đưa vào file version phải trỏ được tới một manifest.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qhsi.paths import ENV, REPO_ROOT

__all__ = [
    "git_sha",
    "write_manifest",
    "save_json",
    "atomic_write",
    "params_hash",
    "file_sha256",
    "companion_ok",
]


def git_sha(short: bool = True) -> str:
    """SHA của code đang chạy.

    Trên Kaggle không có thư mục `.git` (code đến từ dataset `qhsi-src`), nên `git
    rev-parse` trả rỗng. Khi đó đọc `GIT_SHA.txt` do `kaggle/push_src_dataset.py` ghi kèm —
    không có nó thì manifest ghi "unknown" và mất luôn khả năng truy nguồn.
    """
    cmd = ["git", "rev-parse"] + (["--short"] if short else []) + ["HEAD"]
    try:
        out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip()
        if sha:
            return sha
    except Exception:
        pass

    stamp = REPO_ROOT / "GIT_SHA.txt"
    if stamp.is_file():
        sha = stamp.read_text(encoding="utf-8").splitlines()[0].strip()
        if sha:
            return sha[:7] if short else sha

    return "unknown"


def _pkg_versions(
    names: tuple[str, ...] = ("numpy", "scipy", "sklearn", "pennylane", "qiskit"),
) -> dict:
    vers = {}
    for n in names:
        try:
            mod = __import__(n)
            vers[n] = getattr(mod, "__version__", "?")
        except Exception:
            pass
    return vers


def write_manifest(out_dir: str | Path, **extra: Any) -> Path:
    """Ghi `manifest_<sha>.json` vào `out_dir`. Trả về đường dẫn file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": sha,
        "env": ENV,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _pkg_versions(),
        **extra,
    }
    p = out_dir / f"manifest_{sha}.json"
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    return atomic_write(p, lambda t: t.write_text(text, encoding="utf-8"))


def atomic_write(path: str | Path, write: Callable[[Path], Any]) -> Path:
    """Gọi ``write(tmp)`` rồi ``os.replace(tmp, path)``.

    Job bị giết giữa chừng chỉ để lại file tạm, không để lại ``path`` dở dang: checkpoint
    nguyên tử theo runbook FabLab §1. File tạm giữ đuôi của ``path`` để ``np.save``/``np.savez``
    không tự thêm đuôi khác.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.tmp{p.suffix}")
    try:
        write(tmp)
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> Path:
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
    return atomic_write(path, lambda t: t.write_text(text, encoding="utf-8"))


def file_sha256(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def companion_ok(record: dict, path: str | Path, key: str = "preds_sha256") -> bool:
    """A finished record and its companion file come from the same write.

    The companion (predictions) is written first, its hash goes into the record, then the record
    is written. A kill between the two writes leaves the old record (old hash) next to the new
    file, so the hashes differ and the unit must be redone; a deleted companion fails too.
    """
    p = Path(path)
    return bool(record.get(key)) and p.exists() and file_sha256(p) == record[key]


def params_hash(args: Any, exclude: frozenset[str] | set[str] = frozenset()) -> tuple[str, dict]:
    """(sha1[:12], settings) over every CLI setting not in ``exclude`` (PLAN v1.15.2 C7).

    ``exclude`` lists settings that change where or how fast a run goes, not its numbers.
    """
    import hashlib

    params = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in sorted(vars(args).items())
        if k not in exclude
    }
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12], params
