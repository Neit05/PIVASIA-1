"""Báo tiến độ của 1 lần chạy pipeline cho job web (agent/jobs.py).

executor / validator / lớp 3 gọi `report(stage, text, done, total, unit)` ở đầu mỗi bước và khi xong từng việc trong
bước. `text` = câu mô tả việc ĐANG làm, viết cho người dùng nghiệp vụ (giao diện hiện nguyên câu). Việc KHÔNG đếm được
chỉ ghi tóm tắt ("Đang tìm nguồn"; giao diện thêm dấu ... chạy lặp); việc đếm được báo thêm `done/total unit` = số đếm
thật ("3/9 trang"; giao diện vẽ thanh tiến độ).
Không có job (CLI, experiments/harness, test, /api/ask-manual) -> không làm gì.

Dùng contextvars: job đặt hàm nhận bằng `reporting(...)`; task asyncio con (asyncio.gather, task của LangGraph) sao
chép context lúc tạo nên thấy cùng hàm nhận — không phải truyền gì qua state của graph.

Bước (`stage`, cho máy đọc / log), theo thứ tự chạy: search -> scrape -> extract (lớp tìm 1, executor) -> layer2 (tìm
bổ sung) -> layer3 (tìm nâng cao) -> save (gộp + ghi output + kho).
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator, Optional

logger = logging.getLogger(__name__)

Reporter = Callable[[str, str, Optional[int], Optional[int], Optional[str]], None]
_current: ContextVar[Optional[Reporter]] = ContextVar("pipeline_progress", default=None)


def report(stage: str, text: str, done: Optional[int] = None, total: Optional[int] = None,
           unit: Optional[str] = None) -> None:
    """Báo việc đang làm; lỗi ở hàm nhận không được làm hỏng pipeline."""
    fn = _current.get()
    if fn is None:
        return
    try:
        fn(stage, text, done, total, unit)
    except Exception:  # noqa: BLE001
        logger.exception("Lỗi báo tiến độ")


@contextmanager
def reporting(fn: Reporter) -> Iterator[None]:
    token = _current.set(fn)
    try:
        yield
    finally:
        try:
            _current.reset(token)
        except ValueError:  # coroutine bị dọn ở context khác (tắt event loop khi job đang chạy) -> bỏ qua
            pass


class Tally:
    """Đếm việc đã xong trong 1 bước chạy song song: báo 0/total khi tạo, mỗi `tick()` báo thêm 1."""

    def __init__(self, stage: str, text: str, total: int, unit: str) -> None:
        self.stage, self.text, self.total, self.unit, self.done = stage, text, total, unit, 0
        report(stage, text, 0, total, unit)

    def tick(self) -> None:
        self.done += 1
        report(self.stage, self.text, self.done, self.total, self.unit)
