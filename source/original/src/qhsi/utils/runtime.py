"""Chạy dài trên máy dùng chung mà không mất kết quả.

Viết cho máy FabLab (A100 dùng chung, quota GPU/CPU, phiên Jupyter bị cắt sau 12 giờ).
Ba giả định của module này, rút từ docs/runbooks/fablab-a100.md:

1. **Tiến trình có thể bị giết bất cứ lúc nào.** Mọi thứ đáng giá phải nằm trên đĩa
   trước khi bị giết, và phải ghi kiểu nguyên tử — bị giết giữa lúc ghi mà file cũ
   hỏng luôn thì còn tệ hơn mất một epoch.
2. **Vượt quota là bị tắt máy, không phải bị chậm.** Nên tự đặt trần trước
   (:func:`apply_resource_caps`) để chính tiến trình của mình chết vì OOM có thể bắt
   được, thay vì cả phiên bị hạ.
3. **Không ai ngồi nhìn màn hình.** Log phải là JSONL đọc được bằng máy, kèm một file
   nhịp tim `cat` phát ra trạng thái hiện tại.

    from qhsi.utils.runtime import Checkpointer, JsonlLogger, WallClock, apply_resource_caps
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "seed_everything",
    "auto_num_workers",
    "apply_resource_caps",
    "pick_device",
    "gpu_snapshot",
    "JsonlLogger",
    "Checkpointer",
    "WallClock",
    "write_heartbeat",
    "RUN_STATUSES",
    "write_status",
    "read_status",
    "rng_state_get",
    "rng_state_set",
]


# ---------------------------------------------------------------------------
# Tái lập & tài nguyên
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> int:
    """Gieo hạt cho random / numpy / torch (kể cả CUDA). Trả lại chính `seed`."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def rng_state_get() -> dict:
    """Chụp trạng thái RNG của random / numpy / torch (CPU + mọi GPU) để ghi vào checkpoint.

    Resume mà không nạp lại RNG thì dropout, thứ tự xáo trộn và khởi tạo còn lại đều
    khác lần chạy liên tục — kết quả "resume" và "không ngắt" không còn so được với nhau.
    """
    import torch

    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def rng_state_set(state: dict | None) -> None:
    """Nạp lại trạng thái do :func:`rng_state_get` chụp. `None` thì không làm gì."""
    import torch

    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def auto_num_workers(requested: int | None = None, cap: int = 8) -> int:
    """Số worker cho DataLoader.

    CPU của máy lab yếu so với A100: để `num_workers=0` thì GPU đói dữ liệu, còn đặt
    bằng số lõi thì tranh CPU với người khác và dễ chạm quota. Mặc định lấy nửa số lõi,
    chặn trên ở `cap`.
    """
    if requested is not None:
        return max(0, int(requested))
    n = os.cpu_count() or 2
    return max(1, min(cap, n // 2))


def apply_resource_caps(
    *,
    num_threads: int | None = None,
    gpu_mem_fraction: float | None = None,
    device: str | None = None,
) -> dict:
    """Tự đặt trần CPU/GPU **trước khi** cấp phát gì.

    `gpu_mem_fraction` chuyển thành `torch.cuda.set_per_process_memory_fraction`: vượt
    ngưỡng thì tiến trình này ném `CUDA out of memory` (bắt được, lùi batch size xuống)
    thay vì ăn hết VRAM rồi bị hệ thống hạ cả phiên.
    """
    import torch

    applied: dict[str, Any] = {}

    threads = auto_num_workers(num_threads, cap=8)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    torch.set_num_threads(threads)
    applied["torch_num_threads"] = threads

    if gpu_mem_fraction is not None and torch.cuda.is_available():
        frac = float(gpu_mem_fraction)
        if not 0 < frac <= 1:
            raise ValueError("gpu_mem_fraction phải nằm trong (0, 1]")
        idx = torch.device(device).index if device and ":" in device else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(frac, idx)
        applied["gpu_mem_fraction"] = frac
        applied["gpu_index"] = int(idx)

    return applied


def pick_device(requested: str | None = None) -> str:
    """`cuda` nếu có, ngược lại `cpu`. Chuỗi `requested` được tôn trọng nguyên trạng."""
    import torch

    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_snapshot() -> dict:
    """VRAM đang dùng / đỉnh đã dùng, theo MiB. Trả `{}` nếu không có CUDA."""
    import torch

    if not torch.cuda.is_available():
        return {}
    i = torch.cuda.current_device()
    mib = 1024 * 1024
    free, total = torch.cuda.mem_get_info(i)
    return {
        "gpu": torch.cuda.get_device_name(i),
        "alloc_MiB": round(torch.cuda.memory_allocated(i) / mib, 1),
        "reserved_MiB": round(torch.cuda.memory_reserved(i) / mib, 1),
        "peak_MiB": round(torch.cuda.max_memory_allocated(i) / mib, 1),
        "free_MiB": round(free / mib, 1),
        "total_MiB": round(total / mib, 1),
    }


# ---------------------------------------------------------------------------
# Log & nhịp tim
# ---------------------------------------------------------------------------
class JsonlLogger:
    """Ghi mỗi bản ghi thành một dòng JSON, flush ngay.

    Mỗi dòng độc lập nên file vẫn đọc được kể cả khi tiến trình bị giết giữa chừng —
    khác hẳn một file JSON lớn ghi lúc kết thúc, mất là mất sạch.
    """

    def __init__(self, path: str | Path, echo: bool = True):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo

    def log(self, **record: Any) -> dict:
        record.setdefault("t", time.time())
        line = json.dumps(record, ensure_ascii=False, default=str)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        if self.echo:
            print(line, flush=True)
        return record

    def read(self) -> list[dict]:
        """Đọc lại các dòng hợp lệ; dòng cuối bị cắt dở sẽ bị bỏ qua, không ném lỗi."""
        if not self.path.is_file():
            return []
        out = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return out


def write_heartbeat(path: str | Path, **state: Any) -> Path:
    """Ghi đè một file trạng thái nhỏ để `cat` xem job đang tới đâu."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state.setdefault("updated_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return p


#: Vòng đời một run. `paused` = hết giờ, chưa xong; chỉ `completed` mới có metrics test.
RUN_STATUSES = ("running", "paused", "completed", "failed")


def write_status(path: str | Path, status: str, **extra: Any) -> Path:
    """Ghi `status.json` của run (nguyên tử). Sweep/collector đọc file này để biết run đã
    hội tụ hay chỉ tạm dừng vì hết ngân sách giờ — hai thứ trước đây bị lẫn làm một."""
    if status not in RUN_STATUSES:
        raise ValueError(f"status phải thuộc {RUN_STATUSES}, nhận {status!r}")
    return write_heartbeat(path, status=status, **extra)


def read_status(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------
class Checkpointer:
    """Lưu / nạp checkpoint theo kiểu nguyên tử, có `best` riêng.

    Ghi ra file `.tmp` rồi `os.replace` — `os.replace` là thao tác nguyên tử trên cả
    POSIX lẫn Windows, nên `last.pt` không bao giờ ở trạng thái ghi dở.
    """

    def __init__(self, root: str | Path, keep_best: str = "max"):
        if keep_best not in {"max", "min"}:
            raise ValueError("keep_best phải là 'max' hoặc 'min'")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep_best = keep_best
        # Điểm best được cache trong RAM: trước đây mỗi epoch đọc lại cả best.pt (vài
        # chục MB) chỉ để lấy một số thực.
        self._best: float | None = None
        self._best_loaded = False

    @property
    def last_path(self) -> Path:
        return self.root / "last.pt"

    @property
    def best_path(self) -> Path:
        return self.root / "best.pt"

    def _atomic_save(self, state: dict, path: Path) -> Path:
        import torch

        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        return path

    def save(self, state: dict, *, score: float | None = None) -> dict:
        """Ghi `last.pt`; nếu `score` tốt hơn mốc cũ thì ghi thêm `best.pt`."""
        written = {"last": str(self._atomic_save(state, self.last_path))}
        if score is not None:
            prev = self.best_score()
            better = (
                prev is None
                or (self.keep_best == "max" and score > prev)
                or (self.keep_best == "min" and score < prev)
            )
            if better:
                written["best"] = str(self._atomic_save({**state, "score": score}, self.best_path))
                self._best = float(score)
                self._best_loaded = True
        return written

    def best_score(self) -> float | None:
        if not self._best_loaded:
            st = self.load("best")
            self._best = None if st is None else st.get("score")
            self._best_loaded = True
        return self._best

    def archive(self, stamp: str | None = None) -> Path | None:
        """Dời checkpoint hiện có sang `<root>_old_<stamp>` thay vì xoá.

        Dùng cho `--no-resume`: chạy lại sạch nhưng không mất best.pt cũ. Trả `None` nếu
        không có gì để dời.
        """
        if not any(self.root.iterdir()):
            return None
        stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
        dst = self.root.with_name(f"{self.root.name}_old_{stamp}")
        os.replace(self.root, dst)
        self.root.mkdir(parents=True, exist_ok=True)
        self._best, self._best_loaded = None, False
        return dst

    def load(self, which: str = "last") -> dict | None:
        """Nạp checkpoint; trả `None` nếu chưa có hoặc file hỏng."""
        import torch

        path = self.best_path if which == "best" else self.last_path
        if not path.is_file():
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Ngân sách thời gian
# ---------------------------------------------------------------------------
@dataclass
class WallClock:
    """Ngân sách thời gian thực. Dừng có kiểm soát trước khi bị cắt phiên.

    Phiên Jupyter bị đóng sau 12 giờ; đặt `budget_hours` thấp hơn mốc đó rồi kiểm tra
    :meth:`should_stop` sau mỗi epoch thì job tự lưu và thoát, chạy tiếp bằng `--resume`.
    """

    #: Ngân sách của **riêng phiên này** (tiến trình hiện tại). Thứ bị giới hạn trên máy
    #: lab là phiên Jupyter / quota, không phải tổng compute của cả run — nên mỗi lần
    #: resume được trọn một ngân sách mới. Bản trước trừ cả `prior_h` vào đây: run đã tiêu
    #: 7.9/8 giờ khi resume chỉ còn 0.1 giờ, bị hủy epoch rồi paused, lặp lại mãi không
    #: bao giờ xong.
    budget_hours: float | None = None
    started: float = 0.0
    #: Giờ đã tiêu ở các lần gọi trước (đọc từ checkpoint / status). CHỈ để báo cáo tổng
    #: compute (`elapsed_h` / `wall_hours`), không bị trừ vào ngân sách.
    prior_h: float = 0.0

    def __post_init__(self):
        self.started = self.started or time.time()

    @property
    def session_h(self) -> float:
        """Giờ của riêng tiến trình hiện tại."""
        return (time.time() - self.started) / 3600.0

    @property
    def elapsed_h(self) -> float:
        return self.prior_h + self.session_h

    @property
    def remaining_h(self) -> float:
        """Giờ còn lại của phiên này."""
        return float("inf") if self.budget_hours is None else self.budget_hours - self.session_h

    def should_stop(self, margin_h: float = 0.0) -> bool:
        """True khi thời gian còn lại không đủ `margin_h` nữa."""
        return self.remaining_h <= margin_h
