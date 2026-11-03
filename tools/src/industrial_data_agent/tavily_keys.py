"""Nhiều Tavily API key: hết hạn mức thì tự chuyển sang key kế tiếp và gửi lại đúng request đó.

Cấu hình: TAVILY_API_KEYS=key1,key2,... (TAVILY_API_KEY cũ vẫn dùng được, cũng nhận dấu phẩy, đứng đầu danh sách,
bỏ trùng).

Lúc CHẠY — mọi lời gọi Tavily (search.py, fallback.py) đi qua `KeyPool.post()`:
  - 432 (vượt hạn mức gói / key) / 433 (vượt hạn mức pay-as-you-go) / 401 (key sai, bị thu hồi) -> đánh dấu key HẾT,
    chuyển key kế tiếp, gửi lại. Request bị từ chối không tốn credit. KHÔNG gọi /usage trên đường đi của request.
  - 429 (gửi quá nhanh) và lỗi khác -> trả nguyên như trước (planner tự giới hạn TAVILY_RPM).
  - Hết mọi key -> TavilyKeysExhausted (API trả 503).

NGOÀI lúc chạy — GET /usage (đo 2026-10-23: ~0,8–1,6 s, không thấy trừ credit; hạn mức trả theo CHU KỲ THANH TOÁN,
không có ngày cấp lại): luồng nền `start_usage_monitor` kiểm mọi key (song song) khi tools khởi động rồi mỗi
TAVILY_USAGE_CHECK_HOURS giờ (mặc định 6; 0 = tắt):
  - chọn key khởi đầu = key đầu tiên (theo thứ tự cấu hình) còn credit;
  - key /usage báo đã dùng hết -> bỏ qua khi chọn key (nhưng nếu MỌI key đều vậy vẫn thử — Tavily trả 432 mới chắc);
  - key đã đánh dấu hết mà /usage thấy có credit lại (sang chu kỳ mới) -> dùng lại ngay;
  - nhiều key cùng số liệu tài khoản (gói, đã dùng, hạn mức) -> cảnh báo "có thể dùng chung hạn mức" (đổi key vô ích);
  - /usage lỗi (mạng, 429) -> giữ nguyên trạng thái cũ.
Dự phòng khi không kiểm được /usage: key bị đánh dấu hết lúc chạy bỏ qua tới HẾT THÁNG (giờ máy). Trạng thái lưu ở
TAVILY_KEY_STATE_PATH (mặc định <repo>/data/tavily_key_state.json) để khởi động lại vẫn nhớ; file chỉ chứa mã băm của key
+ 4 ký tự cuối, KHÔNG chứa key.
Kho dùng chung cho cả tiến trình (`pool_for`), an toàn khi nhiều request chạy song song (FastAPI chạy endpoint đồng bộ
trên nhiều luồng): nhiều request cùng gặp 432 trên 1 key chỉ chuyển key 1 lần.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import httpx

logger = logging.getLogger(__name__)

EXHAUSTED_STATUSES = {401: "invalid_key", 432: "plan_limit", 433: "paygo_limit"}
USAGE_ENDPOINT = "https://api.tavily.com/usage"

# key -> (mã HTTP, JSON hoặc None); mã 0 = lỗi mạng
UsageFetcher = Callable[[str], "tuple[int, dict[str, Any] | None]"]


class TavilyKeysExhausted(RuntimeError):
    """Mọi Tavily key đều hết hạn mức / không hợp lệ."""


def _fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def mask(key: str) -> str:
    return f"****{key[-4:]}" if len(key) > 4 else "****"


def _month(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime("%Y-%m")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def fetch_usage(key: str) -> tuple[int, dict[str, Any] | None]:
    """GET /usage của 1 key. Lỗi mạng -> (0, None)."""
    try:
        response = httpx.get(USAGE_ENDPOINT, headers={"Authorization": f"Bearer {key}"}, timeout=15.0)
    except httpx.HTTPError as exc:
        logger.warning("Tavily /usage lỗi mạng: %s", exc)
        return 0, None
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, None


def credits_from_usage(data: dict[str, Any]) -> dict[str, Any]:
    """Số liệu /usage -> {"used", "limit", "scope", "exhausted"}.

    Hạn mức riêng của key (`key.limit`, null = không giới hạn) xét trước; không có -> hạn mức gói của tài khoản
    (`account.plan_usage` / `plan_limit`) cộng phần pay-as-you-go (`paygo_limit` null = không có paygo)."""
    key = data.get("key") or {}
    account = data.get("account") or {}
    if key.get("limit") is not None:
        used, limit = int(key.get("usage") or 0), int(key["limit"])
        return {"used": used, "limit": limit, "scope": "key", "exhausted": used >= limit}
    plan_used, plan_limit = int(account.get("plan_usage") or 0), account.get("plan_limit")
    paygo_used, paygo_limit = int(account.get("paygo_usage") or 0), account.get("paygo_limit")
    plan_out = plan_limit is not None and plan_used >= int(plan_limit)
    paygo_out = paygo_limit is None or paygo_used >= int(paygo_limit)
    limit = None if plan_limit is None else int(plan_limit) + (int(paygo_limit) if paygo_limit is not None else 0)
    return {"used": plan_used + paygo_used, "limit": limit, "scope": "account", "exhausted": plan_out and paygo_out,
            "plan": account.get("current_plan")}


class KeyPool:
    def __init__(self, keys: list[str] | tuple[str, ...], state_path: Path | None = None,
                 usage_fetcher: UsageFetcher | None = None) -> None:
        seen: set[str] = set()
        self.keys = [k for k in (key.strip() for key in keys) if k and not (k in seen or seen.add(k))]
        self.state_path = state_path
        self.usage_fetcher = usage_fetcher or fetch_usage
        self._lock = threading.Lock()
        self._index = 0
        # mã băm key -> {"month", "status", "reason", "at", "hint"} (đánh dấu khi Tavily trả 432/433/401)
        self._exhausted: dict[str, dict[str, Any]] = self._load_state()
        # mã băm key -> kết quả /usage gần nhất (credits_from_usage + "checked_at")
        self._usage: dict[str, dict[str, Any]] = {}
        self.shared_account_groups: list[list[str]] = []
        self._monitor: threading.Thread | None = None
        self._move_to_usable()

    # --- trạng thái lưu file ---------------------------------------------------------------
    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self.state_path or not self.state_path.exists():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Không đọc được %s — coi như mọi Tavily key còn dùng được", self.state_path)
            return {}
        return data if isinstance(data, dict) else {}

    def _save_state(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._exhausted, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError:
            logger.exception("Không ghi được trạng thái Tavily key vào %s", self.state_path)

    # --- chọn key (gọi khi đang giữ khóa) ------------------------------------------------------
    def _is_exhausted(self, key: str) -> bool:
        """Tavily đã trả 432/433/401 cho key này trong tháng (và /usage chưa thấy có credit lại)."""
        entry = self._exhausted.get(_fingerprint(key))
        return bool(entry) and entry.get("month") == _month()  # sang tháng mới -> dùng lại

    def _usage_exhausted(self, key: str) -> bool:
        return bool((self._usage.get(_fingerprint(key)) or {}).get("exhausted"))

    def _move_to_usable(self) -> bool:
        """Từ key đang dùng, đi vòng tới key đầu tiên còn dùng được: ưu tiên key /usage chưa báo hết; chỉ còn key
        /usage báo hết thì vẫn thử (Tavily trả 432 mới chắc). Trả False nếu mọi key đã bị Tavily từ chối."""
        if not self.keys:
            return False
        order = [(self._index + step) % len(self.keys) for step in range(len(self.keys))]
        for prefer_fresh in (True, False):
            for idx in order:
                key = self.keys[idx]
                if not self._is_exhausted(key) and not (prefer_fresh and self._usage_exhausted(key)):
                    self._index = idx
                    return True
        return False

    def current(self) -> str:
        with self._lock:
            if not self.keys:
                raise TavilyKeysExhausted("No Tavily API key configured")
            if not self._move_to_usable():
                raise TavilyKeysExhausted(f"All {len(self.keys)} Tavily API keys are exhausted")
            return self.keys[self._index]

    def mark_exhausted(self, key: str, status: int) -> None:
        """Đánh dấu `key` hết (Tavily từ chối); key đang dùng là `key` thì chuyển sang key kế tiếp còn dùng được."""
        with self._lock:
            if self._is_exhausted(key):
                return  # request khác đã đánh dấu + chuyển key
            self._exhausted[_fingerprint(key)] = {"month": _month(), "status": status,
                                                  "reason": EXHAUSTED_STATUSES.get(status), "at": _now(),
                                                  "hint": mask(key)}
            self._save_state()
            if self.keys[self._index] == key:
                self._index = (self._index + 1) % len(self.keys)
                self._move_to_usable()
            left = sum(not self._is_exhausted(k) for k in self.keys)
            logger.warning("Tavily key %s hết (HTTP %s) — còn %d/%d key chưa bị từ chối", mask(key), status, left,
                           len(self.keys))

    # --- kiểm /usage (ngoài đường đi của request) ------------------------------------------------
    def refresh_usage(self) -> None:
        """Kiểm /usage mọi key (song song), cập nhật trạng thái, chọn lại key đang dùng nếu cần."""
        if not self.keys:
            return
        with ThreadPoolExecutor(max_workers=min(8, len(self.keys))) as executor:
            results = list(executor.map(self.usage_fetcher, self.keys))
        with self._lock:
            accounts: dict[tuple, list[str]] = {}
            for key, (status, data) in zip(self.keys, results):
                fp = _fingerprint(key)
                if status == 401:
                    self._exhausted[fp] = {"month": _month(), "status": 401, "reason": "invalid_key", "at": _now(),
                                           "hint": mask(key)}
                    self._usage[fp] = {"exhausted": True, "error": "invalid key", "checked_at": _now()}
                    continue
                if status != 200 or not isinstance(data, dict):
                    continue  # lỗi mạng / 429 / phản hồi lạ -> giữ trạng thái cũ
                info = {**credits_from_usage(data), "checked_at": _now()}
                self._usage[fp] = info
                if not info["exhausted"] and fp in self._exhausted:
                    del self._exhausted[fp]
                    logger.info("Tavily key %s có credit lại (%s/%s) — dùng lại", mask(key), info["used"], info["limit"])
                account = data.get("account") or {}
                if info["scope"] == "account":
                    sig = (account.get("current_plan"), account.get("plan_usage"), account.get("plan_limit"))
                    accounts.setdefault(sig, []).append(mask(key))
            self._save_state()
            self.shared_account_groups = [group for group in accounts.values() if len(group) > 1]
            for group in self.shared_account_groups:
                logger.warning("Tavily key %s có cùng số liệu tài khoản — có thể dùng CHUNG hạn mức (đổi key vô ích)",
                               ", ".join(group))
            if not self._move_to_usable():
                logger.warning("Mọi Tavily key đều đã bị từ chối (432/433/401)")
            else:
                logger.info("Tavily key đang dùng: %s (%d key)", mask(self.keys[self._index]), len(self.keys))

    def start_usage_monitor(self, interval_hours: float) -> None:
        """Luồng nền: kiểm /usage ngay, rồi mỗi `interval_hours` giờ. Gọi nhiều lần chỉ chạy 1 luồng."""
        if interval_hours <= 0 or not self.keys:
            return
        with self._lock:
            if self._monitor is not None:
                return
            stop = threading.Event()

            def loop() -> None:
                while True:
                    try:
                        self.refresh_usage()
                    except Exception:  # noqa: BLE001 - luồng nền không được chết vì 1 lần kiểm lỗi
                        logger.exception("Kiểm Tavily /usage lỗi")
                    if stop.wait(interval_hours * 3600):
                        return

            self._monitor = threading.Thread(target=loop, name="tavily-usage-monitor", daemon=True)
            self._monitor.start()

    def status(self) -> dict[str, Any]:
        """Cho /health: không lộ key (chỉ 4 ký tự cuối)."""
        with self._lock:
            usable = self._move_to_usable()
            credits = {}
            for key in self.keys:
                info = self._usage.get(_fingerprint(key))
                if info:
                    remaining = None if info.get("limit") is None else max(0, info["limit"] - info.get("used", 0))
                    credits[mask(key)] = {**{k: v for k, v in info.items() if k != "exhausted"}, "remaining": remaining}
            return {
                "keys": len(self.keys),
                "active": mask(self.keys[self._index]) if usable else None,
                "exhausted": [mask(k) for k in self.keys if self._is_exhausted(k) or self._usage_exhausted(k)],
                "credits": credits,
                "shared_account": self.shared_account_groups,
                "month": _month(),
            }

    # --- gửi request --------------------------------------------------------------------------
    def post(self, client: httpx.Client, url: str, json_body: dict[str, Any]) -> httpx.Response:
        """POST tới Tavily bằng key đang dùng; hết hạn mức -> key kế tiếp, gửi lại. Trả response (chưa raise)."""
        for _ in range(len(self.keys) + 1):
            key = self.current()  # hết mọi key -> TavilyKeysExhausted
            response = client.post(url, json=json_body, headers={"Authorization": f"Bearer {key}"})
            if response.status_code not in EXHAUSTED_STATUSES:
                return response
            self.mark_exhausted(key, response.status_code)
        raise TavilyKeysExhausted(f"All {len(self.keys)} Tavily API keys are exhausted")


_POOLS: dict[tuple[tuple[str, ...], str | None], KeyPool] = {}
_POOLS_LOCK = threading.Lock()


def pool_for(keys: tuple[str, ...], state_path: Path | None) -> KeyPool:
    """1 kho / (danh sách key, file trạng thái) cho cả tiến trình — mọi request dùng chung việc đánh dấu key hết."""
    cache_key = (tuple(keys), str(state_path) if state_path else None)
    with _POOLS_LOCK:
        if cache_key not in _POOLS:
            _POOLS[cache_key] = KeyPool(keys, state_path)
        return _POOLS[cache_key]
