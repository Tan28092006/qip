"""Nhận diện môi trường và giải các đường dẫn gốc của repo.

Một chỗ duy nhất biết "đang chạy ở đâu". Mọi module khác hỏi module này, không tự
kiểm tra `/kaggle/input` nữa.

    from qhsi.paths import ENV, REPO_ROOT, out_dir
    d = out_dir("nc31_bandsel_vnalpa", "eggplant")   # tạo sẵn thư mục
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Literal

Env = Literal["kaggle", "colab", "local"]


def _has_colab_package() -> bool:
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def _detect_env() -> Env:
    """Nhận diện môi trường.

    Lưu ý Windows: `Path("/kaggle/input")` phân giải thành `<ổ hiện tại>:\\kaggle\\input`,
    nên chỉ được kiểm tra đường dẫn tuyệt đối kiểu POSIX khi thật sự đang ở POSIX.
    Kaggle luôn đặt biến môi trường `KAGGLE_KERNEL_RUN_TYPE`, dùng nó làm tín hiệu chính.
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    # Colab may expose /kaggle/input for dataset access. A real Kaggle
    # environment marker above wins; a Colab runtime with its Python package
    # and /content must be identified before the Kaggle-directory fallback.
    if "google.colab" in sys.modules or (
        os.name == "posix"
        and Path("/content").is_dir()
        and _has_colab_package()
    ):
        return "colab"
    if os.name == "posix" and (Path("/kaggle/input").is_dir() or Path("/kaggle/working").is_dir()):
        return "kaggle"
    if os.name == "posix" and Path("/content").is_dir():
        return "colab"
    return "local"


ENV: Env = _detect_env()
IS_KAGGLE: bool = ENV == "kaggle"


def _find_repo_root(start: Path) -> Path:
    """Đi ngược lên tới thư mục có pyproject.toml (mốc nhận diện repo)."""
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").is_file():
            return p
    # Fallback: src/qhsi/paths.py -> lên 3 cấp
    return start.parents[2]


REPO_ROOT: Path = _find_repo_root(Path(__file__).resolve())
CONFIG_DIR: Path = REPO_ROOT / "configs"
ASSETS_DIR: Path = REPO_ROOT / "assets"

def _resolve_out_root() -> Path:
    """Nơi ghi kết quả.

    Ưu tiên `QHSI_OUT_ROOT` (đặt kết quả lên đĩa nhanh của máy lab, hoặc để test không ghi
    vào repo). Trên Kaggle phải là /kaggle/working thì mới tải về được.
    """
    env = os.environ.get("QHSI_OUT_ROOT")
    if env:
        return Path(env)
    return Path("/kaggle/working/qhsi") if IS_KAGGLE else REPO_ROOT / "results"


OUT_ROOT: Path = _resolve_out_root()


def _resolve_cache_root() -> Path:
    """Nơi ghi cache trung gian (memmap patch, ma trận relevance/redundancy). Không commit.

    Tách khỏi `OUT_ROOT` qua `QHSI_CACHE_ROOT` vì hai thứ này có yêu cầu ngược nhau trên
    máy lab: **kết quả** cần ổ bền và chia sẻ được (thường là ổ mạng), còn **cache patch**
    là memmap bị DataLoader đọc ngẫu nhiên mỗi batch nên cần ổ nhanh, cục bộ — để trên NFS
    thì GPU ngồi chờ I/O. Mất cache không sao, cắt lại bằng 01_prepare_patches.py là có.
    """
    env = os.environ.get("QHSI_CACHE_ROOT")
    return Path(env) if env else OUT_ROOT / "_cache"


CACHE_ROOT: Path = _resolve_cache_root()


def out_dir(experiment: str, dataset: str | None = None) -> Path:
    """Thư mục kết quả của một thí nghiệm, đã `mkdir -p`."""
    d = OUT_ROOT / experiment
    if dataset:
        d = d / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(dataset: str) -> Path:
    """Thư mục cache theo bộ dữ liệu, đã `mkdir -p`."""
    d = CACHE_ROOT / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_root() -> Path:
    """Gốc dữ liệu local. Ưu tiên biến môi trường QHSI_DATA_ROOT."""
    env = os.environ.get("QHSI_DATA_ROOT")
    if env:
        return Path(env)
    from qhsi.data.registry import load_registry  # import trễ để tránh vòng lặp

    return Path(load_registry()["defaults"]["local_root"])


def describe() -> dict:
    return {
        "env": ENV,
        "repo_root": str(REPO_ROOT),
        "out_root": str(OUT_ROOT),
        "cache_root": str(CACHE_ROOT),
        "python": sys.version.split()[0],
    }


if __name__ == "__main__":
    for k, v in describe().items():
        print(f"{k:12s} {v}")
