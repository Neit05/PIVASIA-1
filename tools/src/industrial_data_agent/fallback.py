"""Dự phòng khi tự scrape thất bại — 2 tầng, theo thứ tự:
  1. TRÌNH DUYỆT THẬT (browser.py, Playwright): trang chống bot / dựng bằng JavaScript; HTML thật -> lớp 1 như thường
     (giữ bảng, ảnh). Không dùng cho PDF / file quá lớn / Facebook (tường đăng nhập).
  2. Tavily extract: phần còn lại (cả PDF) — nội dung trang Tavily ĐÃ THU THẬP (POST /extract).

Trang cần dự phòng (`needs_fallback`): lỗi tải (403 / 429 / 5xx / timeout / content-type chưa đọc được như PDF…), trang
thử thách chống bot (Cloudflare "Just a moment…"), hoặc gần như rỗng sau lớp 1 (trang dựng bằng JavaScript).
Gom cả nhóm vào 1 lệnh Tavily extract (≤ 20 URL; 5 URL thành công = 1 credit, URL thất bại không tính).
Markdown Tavily trả về -> văn bản giống lớp 1 (`markdown_to_page`): bỏ dòng chỉ có link (menu), ảnh -> danh sách
`images` (bản đồ quy hoạch KCN), bảng -> "a | b | c", tiêu đề -> "## Mục".
Trang lấy theo cách này: `via = "browser"` / `"tavily_extract"`, `fallback_reason` = lỗi / lý do gốc.
Tắt: SCRAPE_BROWSER_MODE=off, SCRAPE_FALLBACK_TAVILY=false.
"""
from __future__ import annotations

import ipaddress
import logging
import re
from urllib.parse import urljoin, urlparse

import httpx

from .browser import browser_available, fetch_with_browser, is_challenge
from .config import Settings
from .tavily_keys import TavilyKeysExhausted
from .models import PageImage, ScrapedPage
from .scraper import (
    _IMG_SIZE_SUFFIX,
    _IMG_SKIP,
    _NOISE_LINES,
    MAX_PAGE_IMAGES,
    MAX_TEXT_CHARS,
    _clean_page,
    _hash_text,
)
from .search import host_in_domains

logger = logging.getLogger(__name__)

TAVILY_EXTRACT_ENDPOINT = "https://api.tavily.com/extract"
MAX_URLS_PER_EXTRACT = 20
# Dưới ngưỡng này (ký tự sau lớp 1) coi như trang rỗng / dựng bằng JavaScript.
MIN_TEXT_CHARS = 200


def _external(url: str) -> bool:
    """URL công khai (không tra DNS): bỏ localhost / .local / .internal / IP riêng — không gửi URL nội bộ ra ngoài."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").casefold()
    if parsed.scheme not in {"http", "https"} or not host or host == "localhost":
        return False
    if host.endswith((".local", ".test", ".internal", ".localhost")):
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return True  # tên miền


def needs_fallback(page: ScrapedPage) -> str | None:
    """Lý do cần lấy qua Tavily, hoặc None nếu trang tự scrape dùng được."""
    if not _external(page.url):
        return None
    if page.error:
        return page.error
    if is_challenge(page.title):
        return f"anti-bot challenge page: {page.title.strip()[:80]}"
    if len(page.text.strip()) < MIN_TEXT_CHARS:
        return f"text too short after cleaning ({len(page.text.strip())} chars)"
    return None


_IMG = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_LINK = re.compile(r"\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_SEPARATOR = re.compile(r"^:?-{2,}:?$")


def markdown_to_page(markdown: str, base_url: str) -> tuple[str, list[str], list[PageImage]]:
    """Markdown của Tavily -> (văn bản kiểu lớp 1, tiêu đề, ảnh)."""
    lines: list[str] = []
    headings: list[str] = []
    images: list[PageImage] = []
    seen_images: set[str] = set()
    heading = ""
    for raw in (markdown or "").splitlines():
        line = raw.strip()
        for alt, src in _IMG.findall(line):
            url = urljoin(base_url, src)
            key = _IMG_SIZE_SUFFIX.sub("", url.split("?")[0])
            if (url.startswith(("http://", "https://")) and not _IMG_SKIP.search(url) and key not in seen_images
                    and len(images) < MAX_PAGE_IMAGES):
                seen_images.add(key)
                images.append(PageImage(url=url, alt=alt[:200], filename=urlparse(url).path.rsplit("/", 1)[-1][:200],
                                        heading=heading[:150]))
        line = _IMG.sub(" ", line)
        had_links = bool(_LINK.search(line))
        without_links = _LINK.sub(" ", line)
        if had_links and not re.sub(r"[\s*+\-•|/>·,.:;()]+", "", without_links):
            continue  # dòng chỉ có link (menu, danh sách điều hướng)
        line = _LINK.sub(r"\1", line).replace("**", "").replace("__", "")
        match = _HEADING.match(line)
        if match:
            heading = match.group(2).strip()
            if heading:
                headings.append(heading)
                lines.append(f"{'#' * min(len(match.group(1)), 4)} {heading}")
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(_TABLE_SEPARATOR.match(c) for c in cells if c):
                continue
            line = " | ".join(c for c in cells if c)
        line = re.sub(r"^[*+\-•]\s+", "", line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line or _NOISE_LINES.match(line) or (lines and lines[-1] == line):
            continue
        lines.append(line)
    return "\n".join(lines)[:MAX_TEXT_CHARS], headings[:100], images


def tavily_extract(settings: Settings, urls: list[str], client: httpx.Client | None = None) -> dict[str, str]:
    """URL -> markdown Tavily đã thu thập (chỉ các URL lấy được). Lỗi gọi API -> raise."""
    owns = client is None
    keys = settings.key_pool()  # key gắn theo từng request; hết hạn mức -> tự đổi key
    http = client or httpx.Client(timeout=60.0)
    found: dict[str, str] = {}
    try:
        for i in range(0, len(urls), MAX_URLS_PER_EXTRACT):
            batch = urls[i:i + MAX_URLS_PER_EXTRACT]
            response = keys.post(http, TAVILY_EXTRACT_ENDPOINT,
                                 {"urls": batch, "extract_depth": "basic", "format": "markdown"})
            response.raise_for_status()
            by_key = {u.rstrip("/").casefold(): u for u in batch}
            for item in response.json().get("results") or []:
                url = by_key.get(str(item.get("url", "")).rstrip("/").casefold())
                if url and (item.get("raw_content") or "").strip():
                    found[url] = item["raw_content"]
    finally:
        if owns:
            http.close()
    return found


# Trình duyệt không giúp được: file không phải HTML, quá lớn; trang cần đăng nhập.
_NOT_FOR_BROWSER = ("Chưa hỗ trợ content-type", "Nội dung vượt giới hạn")
_LOGIN_WALL_HOSTS = ("facebook.com", "fb.com", "fb.watch", "instagram.com", "tiktok.com", "youtube.com", "zalo.me")


def _browser_candidate(page: ScrapedPage) -> bool:
    if host_in_domains(page.url, _LOGIN_WALL_HOSTS):
        return False
    return not (page.error and page.error.startswith(_NOT_FOR_BROWSER))


def _browser_stage(settings: Settings, pages: list[ScrapedPage], reasons: dict[str, str], browser_fetch=None  # noqa: ANN001
                   ) -> list[ScrapedPage]:
    """Tầng 1: trang lỗi tải lại bằng trình duyệt thật; lấy được (đủ chữ) -> xóa khỏi `reasons`."""
    urls = [p.url for p in pages if p.url in reasons and _browser_candidate(p)]
    if not urls:
        return pages
    if browser_fetch is None:
        unavailable = browser_available(settings.scrape_browser_mode)
        if unavailable:
            logger.info("Bỏ qua trình duyệt: %s", unavailable)
            return pages
        browser_fetch = fetch_with_browser
    fetched = browser_fetch(urls, settings.scrape_browser_mode, settings.browser_budget_seconds)
    out = []
    for page in pages:
        got = fetched.get(page.url)
        if got is None:
            out.append(page)
            continue
        title, text, headings, images = _clean_page(got.html, got.url)
        if len(text.strip()) < MIN_TEXT_CHARS:
            out.append(page)
            continue
        out.append(page.model_copy(update={
            "url": page.url, "title": title or page.title, "text": text, "headings": headings, "images": images,
            "status_code": got.status, "content_hash": _hash_text(text), "error": None, "via": "browser",
            "fallback_reason": reasons.pop(page.url)[:500], "content_type": "text/html",
        }))
    logger.info("Trình duyệt: %d/%d trang lấy được", len(urls) - sum(u in reasons for u in urls), len(urls))
    return out


def apply_fallback(settings: Settings, pages: list[ScrapedPage], client: httpx.Client | None = None,
                   browser_fetch=None) -> list[ScrapedPage]:  # noqa: ANN001
    """Thay trang tự scrape thất bại: trình duyệt thật, rồi Tavily (giữ thứ tự). Không lấy được -> giữ trang gốc."""
    reasons = {page.url: reason for page in pages if (reason := needs_fallback(page))}
    if not reasons:
        return pages
    if settings.scrape_browser_mode != "off":
        try:
            pages = _browser_stage(settings, pages, reasons, browser_fetch)
        except Exception as exc:  # noqa: BLE001 - lỗi trình duyệt không làm hỏng lệnh scrape
            logger.warning("Dự phòng trình duyệt lỗi: %s", exc)
    if not reasons or not settings.tavily_keys() or not settings.scrape_fallback_tavily:
        return pages
    try:
        contents = tavily_extract(settings, list(reasons), client)
    except (httpx.HTTPError, ValueError, TavilyKeysExhausted) as exc:
        logger.warning("Tavily extract thất bại cho %d URL: %s", len(reasons), exc)
        return pages
    out: list[ScrapedPage] = []
    for page in pages:
        markdown = contents.get(page.url)
        if markdown is None:
            out.append(page)
            continue
        text, headings, images = markdown_to_page(markdown, page.url)
        if len(text.strip()) <= len(page.text.strip()):
            out.append(page)  # Tavily không có hơn bản tự scrape
            continue
        out.append(page.model_copy(update={
            "text": text, "headings": headings or page.headings, "images": images or page.images,
            "content_hash": _hash_text(text), "error": None, "via": "tavily_extract",
            "fallback_reason": reasons[page.url][:500], "content_type": "text/markdown",
        }))
    logger.info("Tavily extract: %d/%d trang lấy được", sum(p.via == "tavily_extract" for p in out), len(reasons))
    return out
