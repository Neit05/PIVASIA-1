"""Giới hạn dùng CHUNG cho mọi hồ sơ đang chạy trong tiến trình planner (job web chạy song song — agent/jobs.py).

Đo 2026-11-13 (`docs/agents/pipeline.md` mục 1f):
- Tavily: 4 key, mỗi key 1 tài khoản gói Researcher (miễn phí) = 100 request/phút / tài khoản; tools dùng 1 key mỗi lúc
  -> tốc độ thực = 100/phút. Bộ đếm RIÊNG từng hồ sơ (cách cũ) để 2 hồ sơ cùng tìm bổ sung gửi tới ~176/phút -> 429.
- OpenAI gpt-6-luna: 5.000 request/phút, 2.000.000 token/phút; 1 hồ sơ trích xuất (6 trang x 4 pass cùng lúc) dồn tới
  ~0,5-0,8 triệu token/phút -> 3 hồ sơ cùng trích xuất có thể vượt 2 triệu.

Nên: 1 bộ đếm Tavily (`general.tavily_rpm` / phút, mọi lớp, mọi hồ sơ) + 1 semaphore trích xuất
(`general.extract_concurrency` trang cùng lúc, mọi lớp, mọi hồ sơ) cho mỗi event loop. Chạy 1 hồ sơ -> giống trước.
Đổi giá trị trong Cài đặt: bộ đếm đổi trần ngay; semaphore mới thay cho lần lấy sau (lần đang giữ trả về cái cũ).
"""

from __future__ import annotations

import asyncio
import collections
import time
import weakref
from typing import Any

# Request Tavily của 1 lần tìm: tìm chính = 2 (1 kết quả domain ưu tiên + tìm tự do); tìm bổ sung = 1 (preferred=False —
# kết quả domain ưu tiên bị xếp cuối, gần như không dùng: 6/187 URL bổ sung, đo 2026-10-17).
TAVILY_REQUESTS_MAIN_SEARCH = 2
TAVILY_REQUESTS_PER_SUPPLEMENT = 1


class RateLimiter:
    """Tối đa `per_minute` đơn vị trong mọi cửa sổ 60 giây (Tavily gói Researcher: 100 request/phút / tài khoản)."""

    def __init__(self, per_minute: int, window: float = 60.0) -> None:
        self.per_minute, self.window = per_minute, window
        self._sent: collections.deque[tuple[float, int]] = collections.deque()
        self._lock = asyncio.Lock()

    async def acquire(self, units: int = 1) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._sent and now - self._sent[0][0] >= self.window:
                    self._sent.popleft()
                if sum(n for _, n in self._sent) + units <= self.per_minute or not self._sent:
                    self._sent.append((now, units))
                    return
                await asyncio.sleep(self.window - (now - self._sent[0][0]) + 0.01)


# event loop -> {"tavily": RateLimiter, "extract": (n, Semaphore)} — asyncio.Lock / Semaphore gắn với 1 loop
_shared: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, Any]]" = weakref.WeakKeyDictionary()


def _state() -> dict[str, Any]:
    return _shared.setdefault(asyncio.get_running_loop(), {})


def tavily_limiter(per_minute: int) -> RateLimiter:
    """Bộ đếm request Tavily chung (tìm chính, tìm bổ sung, tìm nâng cao) của mọi hồ sơ đang chạy."""
    state = _state()
    limiter = state.get("tavily")
    if limiter is None:
        limiter = state["tavily"] = RateLimiter(max(1, per_minute))
    limiter.per_minute = max(1, per_minute)
    return limiter


def extract_semaphore(limit: int) -> asyncio.Semaphore:
    """Số trang trích xuất cùng lúc (mỗi trang = 4 request LLM song song ở extractor) của mọi hồ sơ đang chạy."""
    state = _state()
    current = state.get("extract")
    if current is None or current[0] != limit:
        current = state["extract"] = (limit, asyncio.Semaphore(max(1, limit)))
    return current[1]
