"""Dự phòng bằng TRÌNH DUYỆT THẬT (Playwright Chromium) cho trang tự scrape thất bại vì chống bot / dựng bằng JavaScript.

Đo 2026-10-17: Cloudflare "managed challenge" chặn mọi chế độ headless (headless-shell lẫn headless mới); Chromium CÓ
cửa sổ qua được (batdongsan.com.vn, vinpearl.com: 403 -> 200 trong 4–16 s; thuvienphapluat.vn vẫn chặn). Vì vậy mặc
định mở cửa sổ NGOÀI màn hình (`offscreen`) — cần phiên desktop (Windows / macOS / Linux có DISPLAY); Docker không có
màn hình -> tự bỏ qua.

Một luồng riêng giữ 1 trình duyệt dùng chung, xử lý lần lượt (nhiều lệnh scrape song song không mở nhiều Chromium);
trình duyệt tự đóng khi rảnh `IDLE_CLOSE_SECONDS`. Chế độ: SCRAPE_BROWSER_MODE = offscreen (mặc định) | headless | off.
"""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass

logger = logging.getLogger(__name__)

IDLE_CLOSE_SECONDS = 120
# Tiêu đề trang thử thách / chặn bot (so chuỗi con, không phân biệt hoa thường). Dùng chung với fallback.needs_fallback.
CHALLENGE_TITLES = ("just a moment", "attention required", "access denied", "verifying you are human", "chờ một chút",
                    "xác minh")
CHALLENGE_WAIT_SECONDS = 20


@dataclass
class BrowserPage:
    url: str          # URL cuối (sau chuyển hướng)
    status: int | None
    title: str
    html: str


def browser_available(mode: str) -> str | None:
    """None nếu dùng được; ngược lại lý do không dùng."""
    if mode == "off":
        return "SCRAPE_BROWSER_MODE=off"
    try:
        import playwright  # noqa: F401
    except ImportError:
        return "playwright chưa cài (pip install playwright && python -m playwright install chromium)"
    if mode == "offscreen" and sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
        return "không có màn hình (DISPLAY) cho chế độ offscreen"
    return None


def is_challenge(title: str | None) -> bool:
    return any(t in (title or "").casefold() for t in CHALLENGE_TITLES)


class _BrowserWorker:
    """Luồng sở hữu Playwright + 1 trình duyệt; nhận (url, timeout, Future) qua hàng đợi."""

    def __init__(self, mode: str, user_agent: str | None = None) -> None:
        self.mode = mode
        self.user_agent = user_agent
        self.jobs: queue.Queue[tuple[str, float, Future]] = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="scrape-browser", daemon=True)
        self.thread.start()

    def submit(self, url: str, timeout: float) -> Future:
        future: Future = Future()
        self.jobs.put((url, timeout, future))
        return future

    def _launch(self, playwright):  # noqa: ANN001, ANN202
        args = ["--disable-blink-features=AutomationControlled"]
        if self.mode == "offscreen":
            args += ["--window-position=-32000,-32000", "--window-size=1366,900"]
        browser = playwright.chromium.launch(headless=self.mode == "headless", args=args)
        context = browser.new_context(locale="vi-VN", viewport={"width": 1366, "height": 900})
        return browser, context

    def _fetch(self, context, url: str, timeout: float) -> BrowserPage:  # noqa: ANN001
        page = context.new_page()
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
            status = response.status if response else None
            deadline = time.monotonic() + min(CHALLENGE_WAIT_SECONDS, timeout)
            while is_challenge(page.title()) and time.monotonic() < deadline:
                page.wait_for_timeout(500)
            if not is_challenge(page.title()):
                status = 200 if status in (403, 429, 503) else status  # thử thách đã qua -> trang thật
            try:
                page.wait_for_load_state("load", timeout=10_000)
            except Exception:  # noqa: BLE001 - trang nặng: dùng nội dung hiện có
                pass
            html = ""
            for _ in range(6):  # vừa qua thử thách: trang có thể còn đang chuyển hướng
                try:
                    html = page.content()
                    break
                except Exception:  # noqa: BLE001
                    page.wait_for_timeout(500)
            return BrowserPage(url=page.url, status=status, title=page.title(), html=html)
        finally:
            page.close()

    def _run(self) -> None:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = context = None
            while True:
                try:
                    url, timeout, future = self.jobs.get(timeout=IDLE_CLOSE_SECONDS)
                except queue.Empty:
                    if browser is not None:  # rảnh lâu -> đóng trình duyệt (mở lại khi có việc)
                        browser.close()
                        browser = context = None
                    continue
                if future.cancelled():
                    continue
                try:
                    if browser is None:
                        browser, context = self._launch(playwright)
                    future.set_result(self._fetch(context, url, timeout))
                except Exception as exc:  # noqa: BLE001 - lỗi 1 trang không dừng luồng
                    future.set_exception(exc)
                    if browser is not None and not browser.is_connected():
                        browser = context = None


_worker: _BrowserWorker | None = None
_worker_lock = threading.Lock()


def _get_worker(mode: str) -> _BrowserWorker:
    global _worker
    with _worker_lock:
        if _worker is None or _worker.mode != mode or not _worker.thread.is_alive():
            _worker = _BrowserWorker(mode)
        return _worker


def fetch_with_browser(urls: list[str], mode: str, budget_seconds: float,
                       page_timeout: float = 30.0) -> dict[str, BrowserPage]:
    """URL -> trang tải bằng trình duyệt thật (bỏ trang còn bị thử thách / lỗi). Dừng nhận kết quả khi hết
    `budget_seconds` (các trang chưa tới lượt bị hủy) để lệnh scrape không vượt thời gian chờ của planner."""
    worker = _get_worker(mode)
    started = time.monotonic()
    futures = {url: worker.submit(url, page_timeout) for url in urls}
    results: dict[str, BrowserPage] = {}
    for url, future in futures.items():
        remaining = budget_seconds - (time.monotonic() - started)
        if remaining <= 0:
            future.cancel()
            continue
        try:
            page = future.result(timeout=remaining)
        except Exception as exc:  # noqa: BLE001 - quá hạn / lỗi trình duyệt
            future.cancel()
            logger.info("Trình duyệt không lấy được %s: %s", url, type(exc).__name__)
            continue
        if page.html and not is_challenge(page.title):
            results[url] = page
    return results
