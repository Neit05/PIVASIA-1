"""Job chạy nền cho giao diện web (2026-11-13, người dùng chọn SSE).

Trình duyệt gửi `POST /api/jobs` -> nhận job_id ngay; pipeline chạy nền trong planner, KHÔNG phụ thuộc trình duyệt (đóng
tab / tải lại trang job vẫn chạy). Tiến độ đi qua 1 luồng SSE chung `GET /api/jobs/events`; mở lại trang -> `GET
/api/jobs` lấy lô gần nhất + trạng thái từng job rồi nghe tiếp luồng sự kiện.

- Hàng đợi: tối đa `max_parallel` job chạy cùng lúc (Cài đặt > Chung: `general.parallel_jobs`, mặc định 4), còn lại chờ
  theo thứ tự gửi; job nào xong trước thì giao diện vẽ trước (vẫn ở đúng vị trí đã chọn). Giới hạn Tavily / trích xuất
  tính CHUNG cho mọi job đang chạy (agent/limits.py).
- Chống chạy trùng: cùng (loại, tên) đang chờ / đang chạy -> trả lại job đó, không tạo job mới (không tốn tiền 2 lần).
- Hủy: job đang chờ -> bỏ khỏi hàng; đang chạy -> cancel task asyncio (dừng các lần gọi Tavily / LLM tiếp theo; request
  đã gửi sang extractor vẫn chạy nốt phía extractor). Kết quả dở dang KHÔNG lưu.
- Lô (batch) = các mục của 1 lần bấm "Thu thập" theo thứ tự (slot); tìm lại 1 hồ sơ thay job ở đúng slot của lô.
- Sự kiện: số thứ tự `seq` tăng dần, giữ `max_events` sự kiện cuối để phát lại khi trình duyệt kết nối lại
  (Last-Event-ID). Mất quá xa (hoặc planner khởi động lại) -> sự kiện `reset`, trình duyệt đọc lại `GET /api/jobs`.
- Lưu trong BỘ NHỚ của tiến trình planner (1 worker uvicorn): khởi động lại planner -> mất job đang chạy / đang chờ
  (kết quả đã xong vẫn nằm trong kho SQLite).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from . import progress

logger = logging.getLogger(__name__)

ACTIVE = ("queued", "running")
FINISHED = ("done", "error", "cancelled")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    entity_type: str
    name: str
    mode: str  # "run" (chạy mới) | "full" (tìm kiếm toàn bộ) | "partial" (tìm kiếm một phần) | "store" (lấy từ kho)
    item: dict[str, Any]
    status: str = "queued"
    created_at: str = field(default_factory=_now)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    stage: Optional[str] = None  # progress: bước (máy đọc)
    text: str = ""               # progress: câu mô tả việc đang làm (giao diện hiện nguyên câu)
    done: Optional[int] = None
    total: Optional[int] = None
    unit: Optional[str] = None   # đơn vị của done/total: "trang" | "lượt tìm" | "trường"
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    task: Optional[asyncio.Task] = None

    @property
    def key(self) -> tuple[str, str]:
        return self.entity_type, self.name.casefold()


@dataclass
class Batch:
    id: str
    created_at: str = field(default_factory=_now)
    slots: list[str] = field(default_factory=list)  # job_id của từng mục, theo thứ tự trên giao diện


# runner(job) -> kết quả (dạng 1 mục của /api/ask-manual)
Runner = Callable[[Job], Awaitable[dict[str, Any]]]


class JobManager:
    def __init__(self, runner: Runner, *, max_parallel: int | Callable[[], int] = 1, max_events: int = 2000,
                 keep_jobs: int = 300) -> None:
        self.loop = asyncio.get_running_loop()
        self.runner = runner
        self.max_parallel = max_parallel  # số, hoặc hàm đọc Cài đặt mỗi lần xếp việc (đổi trong Cài đặt có hiệu lực ngay)
        self.keep_jobs = keep_jobs
        self.jobs: dict[str, Job] = {}
        self.batches: dict[str, Batch] = {}
        self.latest_batch: Optional[str] = None
        self.queue: deque[str] = deque()
        self.running: set[str] = set()
        self.replaced: dict[str, tuple[str, int, str]] = {}  # job tìm lại -> (lô, slot, job cũ ở slot đó)
        self.seq = 0
        self.events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.subscribers: set[asyncio.Queue] = set()

    # ------------------------------------------------------------------ tạo job
    def active_job(self, entity_type: str, name: str) -> Optional[Job]:
        key = (entity_type, name.casefold())
        return next((j for j in self.jobs.values() if j.status in ACTIVE and j.key == key), None)

    def submit(self, item: dict[str, Any], mode: str, *, result: Optional[dict[str, Any]] = None,
               batch: Optional[str] = None, slot: Optional[int] = None) -> tuple[Job, bool]:
        """Tạo job (hoặc trả job cùng thực thể đang chờ / chạy: `duplicate` = True) và gắn vào slot của lô.
        `result` có sẵn (lấy từ kho) -> job xong ngay, không vào hàng đợi."""
        existing = self.active_job(item["entity_type"], item["name"])
        if existing is not None:
            job, duplicate = existing, True
        else:
            job = Job(id=uuid.uuid4().hex[:12], entity_type=item["entity_type"], name=item["name"], mode=mode,
                      item=item)
            duplicate = False
            self.jobs[job.id] = job
            if result is not None:
                job.status, job.result, job.finished_at = "done", result, job.created_at
                job.text = "Lấy từ kho"
            else:
                self.queue.append(job.id)
            self._publish(job)
        self._attach(job.id, batch, slot)
        if not duplicate and result is None:
            self._pump()
        self._prune()
        return job, duplicate

    def new_batch(self) -> Batch:
        batch = Batch(id=uuid.uuid4().hex[:12])
        self.batches[batch.id] = batch
        self.latest_batch = batch.id
        return batch

    def _attach(self, job_id: str, batch_id: Optional[str], slot: Optional[int]) -> None:
        batch = self.batches.get(batch_id or "")
        if batch is None:
            return
        if slot is not None and 0 <= slot < len(batch.slots):
            previous = batch.slots[slot]
            batch.slots[slot] = job_id
            if previous != job_id:  # tìm lại bị hủy / lỗi -> slot trả về job cũ (_restore_slot)
                self.replaced[job_id] = (batch.id, slot, previous)
        else:
            batch.slots.append(job_id)

    def _restore_slot(self, job: Job) -> None:
        batch_id, slot, previous = self.replaced.pop(job.id, (None, 0, None))
        if job.status in ("cancelled", "error") and batch_id in self.batches and previous in self.jobs:
            slots = self.batches[batch_id].slots
            if slot < len(slots) and slots[slot] == job.id:
                slots[slot] = previous

    # ------------------------------------------------------------------ chạy
    def parallel_limit(self) -> int:
        try:
            value = self.max_parallel() if callable(self.max_parallel) else self.max_parallel
            return max(1, int(value))
        except Exception:  # noqa: BLE001 - đọc Cài đặt lỗi -> chạy lần lượt cho chắc
            logger.exception("Không đọc được số job chạy cùng lúc")
            return 1

    def _pump(self) -> None:
        limit = self.parallel_limit()
        while self.queue and len(self.running) < limit:
            job = self.jobs.get(self.queue.popleft())
            if job is None or job.status != "queued":
                continue
            self.running.add(job.id)
            job.task = self.loop.create_task(self._run(job), name=f"job-{job.id}")
        for job_id in self.queue:  # vị trí trong hàng đã đổi
            if job_id in self.jobs:
                self._publish(self.jobs[job_id])

    async def _run(self, job: Job) -> None:
        job.status, job.started_at, job.text = "running", _now(), "Đang chuẩn bị"
        self._publish(job)

        def on_progress(stage: str, text: str, done: Optional[int], total: Optional[int], unit: Optional[str]) -> None:
            job.stage, job.text, job.done, job.total, job.unit = stage, text, done, total, unit
            self._publish(job)

        try:
            with progress.reporting(on_progress):
                job.result = await self.runner(job)
            job.status, job.text = "done", "Xong"
        except asyncio.CancelledError:
            job.status, job.text = "cancelled", "Đã hủy"
        except Exception as exc:  # noqa: BLE001 - lỗi 1 job không được làm dừng hàng đợi
            logger.exception("Job %s (%s) lỗi", job.id, job.name)
            job.status, job.error, job.text = "error", f"{type(exc).__name__}: {exc}", "Lỗi"
        finally:
            job.finished_at = _now()
            job.task = None
            self.running.discard(job.id)
            self._restore_slot(job)
            self._publish(job)
            self._pump()

    def cancel(self, job_id: str) -> Optional[Job]:
        job = self.jobs.get(job_id)
        if job is None or job.status not in ACTIVE:
            return job
        if job.status == "queued":
            job.status, job.text, job.finished_at = "cancelled", "Đã hủy", _now()
            self._restore_slot(job)
            self._publish(job)
            self._pump()  # cập nhật vị trí trong hàng của các job sau
        elif job.task is not None:
            job.task.cancel()  # _run bắt CancelledError -> "cancelled"
        return job

    # ------------------------------------------------------------------ đọc
    def queue_position(self, job: Job) -> Optional[int]:
        if job.status != "queued":
            return None
        waiting = [j for j in self.queue if j in self.jobs and self.jobs[j].status == "queued"]
        return waiting.index(job.id) + 1 if job.id in waiting else None

    def summary(self, job: Job) -> dict[str, Any]:
        return {
            "id": job.id, "entity_type": job.entity_type, "name": job.name, "mode": job.mode, "status": job.status,
            "created_at": job.created_at, "started_at": job.started_at, "finished_at": job.finished_at,
            "stage": job.stage, "text": job.text, "done": job.done, "total": job.total, "unit": job.unit,
            "queue_position": self.queue_position(job), "error": job.error,
            "from_store": bool(job.result and job.result.get("from_store")),
        }

    def batch_summary(self, batch_id: Optional[str]) -> Optional[dict[str, Any]]:
        batch = self.batches.get(batch_id or "")
        if batch is None:
            return None
        jobs = [self.jobs[j] for j in batch.slots if j in self.jobs]
        finished = [j.finished_at for j in jobs if j.finished_at]
        return {
            "id": batch.id, "created_at": batch.created_at,
            "active": any(j.status in ACTIVE for j in jobs),
            "finished_at": max(finished) if finished and len(finished) == len(jobs) else None,
            "jobs": [self.summary(j) for j in jobs],
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "batch": self.batch_summary(self.latest_batch),
            "active": [self.summary(j) for j in self.jobs.values() if j.status in ACTIVE],
        }

    # ------------------------------------------------------------------ sự kiện
    def _publish(self, job: Job) -> None:
        self.seq += 1
        event = {"seq": self.seq, "job": self.summary(job)}
        self.events.append(event)
        for queue in self.subscribers:
            queue.put_nowait(event)

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        self.subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self.subscribers.discard(queue)

    def replay(self, since: int) -> Optional[list[dict[str, Any]]]:
        """Sự kiện có seq > since; None = không phát lại đủ (đã bị đẩy khỏi bộ đệm, hoặc `since` của planner trước
        khi khởi động lại) -> trình duyệt phải đọc lại snapshot."""
        if since > self.seq:
            return None
        oldest = self.events[0]["seq"] if self.events else self.seq + 1
        if since + 1 < oldest and since < self.seq:
            return None
        return [e for e in self.events if e["seq"] > since]

    # ------------------------------------------------------------------ dọn
    def _prune(self) -> None:
        if len(self.jobs) <= self.keep_jobs:
            return
        keep = set(self.batches[self.latest_batch].slots) if self.latest_batch in self.batches else set()
        for job_id in list(self.jobs):
            if len(self.jobs) <= self.keep_jobs:
                break
            job = self.jobs[job_id]
            if job.status in FINISHED and job_id not in keep:
                del self.jobs[job_id]
        cutoff = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(timespec="seconds")
        for batch_id in [b for b, batch in self.batches.items() if b != self.latest_batch and batch.created_at < cutoff]:
            del self.batches[batch_id]
