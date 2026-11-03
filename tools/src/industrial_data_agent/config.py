from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .tavily_keys import KeyPool, pool_for

# .env chung ở gốc repo (chạy venv, cài `pip install -e .`); .env trong thư mục đang chạy (nếu có) được ưu tiên.
# Docker: không có file này -> cấu hình truyền qua env_file của compose.
_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
# Trạng thái Tavily key đã hết trong tháng (tavily_keys.py); Docker đặt TAVILY_KEY_STATE_PATH vào thư mục data mount.
_DEFAULT_KEY_STATE = Path(__file__).resolve().parents[3] / "data" / "tavily_key_state.json"


def _as_int(value: str | None, default: int, *, minimum: int = 1) -> int:
    if value is None:
        return default
    try:
        return max(minimum, int(value))
    except ValueError:
        return default


def _as_float(value: str | None, default: float, *, minimum: float = 0.1) -> float:
    if value is None:
        return default
    try:
        return max(minimum, float(value))
    except ValueError:
        return default


# Kiểu bot "compatible" (như Googlebot): vẫn khai là bot, nhưng có "Mozilla/5.0" ở đầu — nhiều website chặn mọi
# User-Agent thiếu chữ này (đo 2026-10-16: 4/5 trang 403 mở được). Đổi bằng PIVASIA_USER_AGENT.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; PIVASIA-IndustrialDataAgent/0.1; +https://github.com/Neit05/industrial-data-agent)"
)


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration loaded without a settings framework."""

    tavily_api_key: str | None = None
    # Key dự phòng (TAVILY_API_KEYS, cách nhau dấu phẩy): key đang dùng hết hạn mức -> tự chuyển key kế tiếp
    tavily_api_keys: tuple[str, ...] = ()
    # None -> không lưu trạng thái key hết (test); from_env đặt mặc định <repo>/data/tavily_key_state.json
    tavily_key_state_path: Path | None = None
    # Kiểm Tavily /usage (luồng nền: khởi động + mỗi N giờ) để chọn key còn credit; 0 = tắt (mặc định dataclass — test)
    tavily_usage_check_hours: float = 0.0
    max_scrape_workers: int = 4
    request_timeout_seconds: float = 15.0
    user_agent: str = DEFAULT_USER_AGENT
    # Tự scrape thất bại (403, Cloudflare, trang rỗng, PDF…) -> lấy nội dung qua Tavily extract (fallback.py)
    scrape_fallback_tavily: bool = True
    # PDF có lớp chữ -> tự đọc (pdf.py, pdfplumber); tắt -> PDF đi Tavily extract như trước
    scrape_pdf: bool = True
    # Trình duyệt thật cho trang chống bot (browser.py): offscreen (cửa sổ ngoài màn hình) | headless | off
    scrape_browser_mode: str = "offscreen"
    # Thời gian tối đa phần trình duyệt trong 1 lệnh scrape (planner chờ tools tối đa TOOLS_TIMEOUT_SECONDS)
    browser_budget_seconds: float = 40.0

    def tavily_keys(self) -> tuple[str, ...]:
        """TAVILY_API_KEY trước, rồi TAVILY_API_KEYS; bỏ rỗng, bỏ trùng. Cả 2 biến đều nhận nhiều key cách nhau dấu phẩy
        (2026-10-23: 3 key ghi vào TAVILY_API_KEY bị đọc thành 1 key "k1,k2,k3" -> Tavily 401)."""
        out: list[str] = []
        for value in (self.tavily_api_key, *self.tavily_api_keys):
            for key in (value or "").split(","):
                if key.strip() and key.strip() not in out:
                    out.append(key.strip())
        return tuple(out)

    def key_pool(self) -> KeyPool:
        return pool_for(self.tavily_keys(), self.tavily_key_state_path)

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv(Path.cwd() / ".env")
        load_dotenv(_ROOT_ENV)  # không ghi đè biến đã có (môi trường, .env thư mục đang chạy)
        return cls(
            tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip() or None,
            tavily_api_keys=tuple(k.strip() for k in os.getenv("TAVILY_API_KEYS", "").split(",") if k.strip()),
            tavily_key_state_path=Path(os.getenv("TAVILY_KEY_STATE_PATH", "").strip() or _DEFAULT_KEY_STATE),
            tavily_usage_check_hours=_as_float(os.getenv("TAVILY_USAGE_CHECK_HOURS"), 6.0, minimum=0.0),
            max_scrape_workers=_as_int(os.getenv("PIVASIA_MAX_SCRAPE_WORKERS"), 4),
            request_timeout_seconds=_as_float(os.getenv("PIVASIA_REQUEST_TIMEOUT_SECONDS"), 15.0),
            user_agent=os.getenv("PIVASIA_USER_AGENT", "").strip() or DEFAULT_USER_AGENT,
            scrape_fallback_tavily=os.getenv("SCRAPE_FALLBACK_TAVILY", "true").strip().lower()
            not in {"0", "false", "no", "off"},
            scrape_pdf=os.getenv("SCRAPE_PDF", "true").strip().lower() not in {"0", "false", "no", "off"},
            scrape_browser_mode=(os.getenv("SCRAPE_BROWSER_MODE", "offscreen").strip().lower() or "offscreen"),
            browser_budget_seconds=_as_float(os.getenv("SCRAPE_BROWSER_BUDGET_SECONDS"), 40.0),
        )
