from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from .config import Settings
from .models import PageImage, ScrapedPage, UrlCandidate
from .pdf import MAX_PDF_BYTES, MIN_PDF_TEXT_CHARS, is_pdf, pdf_to_text

MAX_RESPONSE_BYTES = 3_000_000
MAX_TEXT_CHARS = 120_000
MAX_PAGE_IMAGES = 40


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="ignore")).hexdigest()


# --- Lớp 1: bỏ khung giao diện (menu, header, footer, sidebar...) dựa trên CẤU TRÚC HTML ---
# Không dùng từ khóa nội dung: chỉ cắt phần "template" lặp lại trên mọi trang của website.

# Thẻ không bao giờ chứa nội dung bài.
_NEVER_CONTENT_TAGS = ["script", "style", "noscript", "svg", "template", "iframe",
                       "button", "select", "input", "textarea", "canvas", "video", "audio"]
# <form> chứa >= tỷ lệ này chữ của trang = form bọc CẢ trang (ASP.NET WebForms / SharePoint: cổng *.gov.vn,
# baohiemxahoi...) -> giữ nội dung; form nhỏ hơn (ô tìm kiếm, đăng nhập, bình luận) -> bỏ.
_PAGE_FORM_SHARE = 0.3
# Thẻ / role khung giao diện.
_LAYOUT_SELECTOR = (
    "nav, header, footer, aside, "
    "[role=navigation], [role=banner], [role=contentinfo], [role=complementary], [role=search]"
)
# Từ trong class/id của phần khung (so theo từng mảnh tách bởi - _ khoảng trắng).
_LAYOUT_CLASS_WORDS = {
    "menu", "menus", "nav", "navbar", "navigation", "breadcrumb", "breadcrumbs", "sidebar",
    "footer", "cookie", "cookies", "popup", "modal", "chat", "social", "share", "sharing",
    "related", "comment", "comments", "advert", "ads", "banner", "subscribe",
    "newsletter", "toc", "editsection", "navbox", "catlinks", "reflist", "references",
    "printfooter", "hatnote", "noprint", "sitesub", "jump", "hotline",
}
# Vùng nội dung chính (nếu có và chứa phần lớn chữ của trang thì chỉ lấy vùng này).
_MAIN_SELECTOR = "main, article, [role=main], #mw-content-text, .mw-parser-output"
# Lưới an toàn: khối chứa số kèm đơn vị (dữ liệu) không bị cắt dù nằm trong sidebar/widget.
_DATA_PATTERN = re.compile(
    r"\d[\d.,]*\s*(?:ha|km2|km²|km|m2|m²|m3|usd|vnđ|vnd|đồng|%|người|mva|kv|°c|tấn|mm)(?!\w)",
    re.IGNORECASE,
)
# Mẫu văn bản rác còn sót sau khi bỏ khung.
_TEXT_NOISE = [
    re.compile(r"\[\s*(?:\d+|cần dẫn nguồn|citation needed)\s*\]", re.IGNORECASE),
    re.compile(r"\[\s*sửa\s*\|\s*sửa mã nguồn\s*\]", re.IGNORECASE),
]
_NOISE_LINES = re.compile(
    r"^(?:hiện/ẩn mục .*|đóng mở mục lục|bước tới nội dung|đang xử lý, vui lòng đợi\.*"
    r"|copyright ©.*|© \d{4}.*|từ khóa:.*|tags?:.*|chia sẻ.*|share.*)$",
    re.IGNORECASE,
)


def _class_words(tag) -> set[str]:
    words: set[str] = set()
    for name in [*(tag.get("class") or []), tag.get("id") or ""]:
        parts = [w for w in re.split(r"[_\-]+", name.lower()) if w]
        if parts and parts[0] == "no":  # "no-sidebar", "no-footer": mô tả bố cục, không phải khung
            continue
        words.update(parts)
    return words


def _has_data(tag) -> bool:
    return tag.find("table") is not None or bool(_DATA_PATTERN.search(tag.get_text(" ")))


def _link_density(tag) -> float:
    text_len = len(tag.get_text(" ", strip=True))
    if not text_len:
        return 0.0
    link_len = sum(len(a.get_text(" ", strip=True)) for a in tag.find_all("a"))
    return link_len / text_len


def _strip_layout(soup: BeautifulSoup) -> None:
    for tag in soup(_NEVER_CONTENT_TAGS):
        tag.decompose()
    page_len = len((soup.body or soup).get_text(" ", strip=True)) or 1
    for form in soup.find_all("form"):
        if form.decomposed:
            continue
        if len(form.get_text(" ", strip=True)) >= _PAGE_FORM_SHARE * page_len:
            form.unwrap()
        else:
            form.decompose()
    # nav/menu: luôn cắt. header/footer/aside/sidebar/widget: cắt trừ khi chứa dữ liệu.
    for tag in soup.select(_LAYOUT_SELECTOR):
        if tag.decomposed:
            continue
        is_nav = tag.name == "nav" or tag.get("role") == "navigation"
        if is_nav or not _has_data(tag):
            tag.decompose()
    body_len = len((soup.body or soup).get_text(" ", strip=True)) or 1
    for tag in soup.find_all(True):
        if tag.decomposed or tag.name in ("html", "body", "main", "article"):
            continue
        if not _class_words(tag) & _LAYOUT_CLASS_WORDS or _has_data(tag):
            continue
        # khối chứa >30% chữ của trang gần như chắc chắn là nội dung (vd page builder đặt tên lạ)
        if len(tag.get_text(" ", strip=True)) > 0.3 * body_len:
            continue
        tag.decompose()
    # Khối gần như toàn link (menu không có thẻ chuẩn) -> cắt, trừ khi chứa dữ liệu.
    for tag in soup.find_all(["ul", "ol", "div", "section", "td"]):
        if tag.decomposed:
            continue
        text_len = len(tag.get_text(" ", strip=True))
        if text_len >= 40 and _link_density(tag) > 0.7 and not _has_data(tag):
            tag.decompose()


def _main_regions(soup: BeautifulSoup) -> list:
    """Vùng nội dung chính + các khối CÓ DỮ LIỆU nằm ngoài nó (vd khung "Thông tin nhanh"
    ở sidebar). Không có vùng chính chứa phần lớn chữ của trang -> lấy cả body."""
    body = soup.body or soup
    body_len = len(body.get_text(" ", strip=True)) or 1
    candidates = [tag for tag in soup.select(_MAIN_SELECTOR) if not tag.decomposed]
    best = max(candidates, key=lambda t: len(t.get_text(" ", strip=True)), default=None)
    if best is None or len(best.get_text(" ", strip=True)) < 0.4 * body_len:
        return [body]
    regions = [best]
    for tag in body.find_all(["aside", "section", "div", "table"]):
        if tag.decomposed or tag is best:
            continue
        # bỏ qua khối nằm trong / chứa vùng đã lấy
        if any(region in tag.parents or tag in region.parents for region in regions):
            continue
        if _has_data(tag):
            regions.append(tag)
    return regions


def _mark_structure(region, soup: BeautifulSoup) -> None:
    # Tiêu đề -> dòng "## Tên mục" để bước sau (extractor) biết ranh giới các mục.
    for heading in region.find_all(["h1", "h2", "h3", "h4"]):
        text = heading.get_text(" ", strip=True)
        level = int(heading.name[1])
        heading.replace_with(soup.new_string(f"\n{'#' * level} {text}\n" if text else "\n"))
    # Mỗi hàng bảng -> 1 dòng, các ô nối bằng " | " (giữ quan hệ hàng/cột của bảng).
    for row in region.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        row.replace_with(soup.new_string("\n" + " | ".join(cells) + "\n" if cells else "\n"))


# --- Ảnh trong vùng nội dung chính (ứng viên bản đồ quy hoạch; extractor tải + phân loại)
_IMG_SKIP = re.compile(
    r"\.svg|\.gif|logo|icon|favicon|qr[-_.]|qrcode|flag|avatar|sprite|loading|placeholder|_lang|lang\.|"
    r"zalo|messenger|facebook|youtube|google-play|app-store|base64",
    re.IGNORECASE,
)
# Hậu tố kích thước của cùng 1 ảnh (WordPress -1024x721, -scaled; iip x260x260x4; _small)
# -> coi là trùng.
_IMG_SIZE_SUFFIX = re.compile(
    r"(-\d{2,4}x\d{2,4}|x\d{2,4}x\d{2,4}x\d|_small|-scaled|-min)(?=\.\w+$)", re.IGNORECASE
)
_IMG_FILE = re.compile(r"\.(jpe?g|png|webp)(\?|$)", re.IGNORECASE)
_BG_URL = re.compile(r"url\(\s*['\"]?([^'\")]+)")


def _img_src(img) -> str:
    for attr in ("data-src", "data-lazy-src", "data-original", "data-full", "src"):
        value = img.get(attr)
        if value and not value.startswith("data:"):
            return value
    srcset = img.get("srcset") or img.get("data-srcset") or ""
    parts = [part.strip().split() for part in srcset.split(",") if part.strip()]
    return parts[-1][0] if parts and parts[-1] else ""  # ảnh lớn nhất trong srcset


def _img_caption(tag) -> str:
    figure = tag.find_parent("figure")
    if figure and figure.find("figcaption"):
        return figure.find("figcaption").get_text(" ", strip=True)[:200]
    parent = tag.parent
    for _ in range(2):
        if parent is None:
            break
        text = parent.get_text(" ", strip=True)
        if 0 < len(text) < 300:
            return text
        parent = parent.parent
    return ""


def _page_images(regions: list, base_url: str) -> list[PageImage]:
    """Ảnh / link ảnh / ảnh nền CSS trong các vùng nội dung chính.

    Bỏ logo/icon/svg và ảnh trùng (cùng ảnh, khác kích thước).
    """
    found = []
    for region in regions:
        for img in region.find_all("img"):
            alt = " ".join(filter(None, [img.get("alt"), img.get("title")]))
            found.append((_img_src(img), alt, img))
        for link in region.find_all("a", href=True):
            if _IMG_FILE.search(link["href"]):
                found.append((link["href"], link.get_text(" ", strip=True), link))
        for tag in region.find_all(style=_BG_URL):
            match = _BG_URL.search(tag["style"])
            if match:
                found.append((match.group(1), "", tag))
    images: list[PageImage] = []
    seen: set[str] = set()
    for src, alt, tag in found:
        url = urljoin(base_url, src.strip()) if src else ""
        if not url.startswith(("http://", "https://")) or _IMG_SKIP.search(url):
            continue
        key = _IMG_SIZE_SUFFIX.sub("", url.split("?")[0])
        if key in seen:
            continue
        seen.add(key)
        heading = tag.find_previous(["h1", "h2", "h3", "h4"])
        images.append(PageImage(
            url=url,
            alt=alt[:200],
            filename=urlparse(url).path.rsplit("/", 1)[-1][:200],
            caption=_img_caption(tag),
            heading=heading.get_text(" ", strip=True)[:150] if heading else "",
        ))
        if len(images) >= MAX_PAGE_IMAGES:
            break
    return images


def _clean_html(raw_html: str) -> tuple[str, str, list[str]]:
    return _clean_page(raw_html)[:3]


def _clean_page(
    raw_html: str, base_url: str = ""
) -> tuple[str, str, list[str], list[PageImage]]:
    """(title, text, headings, images).

    text: lớp 1 làm sạch; images: ảnh trong vùng nội dung chính (cần base_url).
    """
    soup = BeautifulSoup(raw_html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    headings = [
        item.get_text(" ", strip=True)
        for item in soup.select("h1, h2, h3")
        if item.get_text(" ", strip=True)
    ][:100]
    _strip_layout(soup)
    regions = _main_regions(soup)
    # Lấy ảnh TRƯỚC _mark_structure (bước đó thay tiêu đề / hàng bảng bằng chữ).
    images = _page_images(regions, base_url) if base_url else []
    for region in regions:
        _mark_structure(region, soup)
    raw_text = "\n".join(region.get_text("\n") for region in regions)
    for pattern in _TEXT_NOISE:
        raw_text = pattern.sub(" ", raw_text)
    lines: list[str] = []
    for line in raw_text.splitlines():
        line = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s+", " ", line)).strip()
        if not line or _NOISE_LINES.match(line):
            continue
        if lines and lines[-1] == line:  # dòng trùng liên tiếp
            continue
        lines.append(line)
        # khối nhiều dòng lặp lại liên tiếp (slider/carousel hiển thị cùng nội dung nhiều lần)
        for size in range(2, 9):
            if len(lines) >= 2 * size and lines[-size:] == lines[-2 * size : -size]:
                del lines[-size:]
                break
    text = "\n".join(lines)[:MAX_TEXT_CHARS]
    return title, text, headings, images


def _is_public_url(url: str) -> tuple[bool, str | None]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False, "URL không hợp lệ"
    host = parsed.hostname.casefold()
    if host == "localhost" or host.endswith((".local", ".test", ".internal")):
        return False, "Từ chối host nội bộ/kiểm thử"
    try:
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
        }
    except socket.gaierror:
        return False, "Không phân giải được tên miền"
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            return False, "Từ chối địa chỉ mạng riêng/không công khai"
    return True, None


class PageScraper(ABC):
    @abstractmethod
    def scrape(self, candidate: UrlCandidate) -> ScrapedPage:
        raise NotImplementedError


class HttpPageScraper(PageScraper):
    def __init__(self, settings: Settings):
        self.settings = settings

    def _fetch(self, url: str, *, verify: bool) -> httpx.Response:
        with httpx.Client(
            timeout=self.settings.request_timeout_seconds,
            follow_redirects=False,
            verify=verify,
            headers={
                "User-Agent": self.settings.user_agent,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
            },
        ) as client:
            return self._get_with_safe_redirects(client, url)

    def scrape(self, candidate: UrlCandidate) -> ScrapedPage:
        started = time.perf_counter()
        ssl_unverified = False
        try:
            try:
                response = self._fetch(candidate.url, verify=True)
            except httpx.ConnectError as exc:
                # Website thiếu chứng chỉ trung gian (trình duyệt tự bù, httpx thì không):
                # chỉ đọc trang công khai, không gửi dữ liệu nhạy cảm -> đọc lại 1 lần
                # KHÔNG kiểm tra chứng chỉ, đánh dấu ssl_unverified.
                if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
                    raise
                response = self._fetch(candidate.url, verify=False)
                ssl_unverified = True
            content_type = response.headers.get("content-type", "").split(";")[0].strip()
            if self.settings.scrape_pdf and is_pdf(content_type, response.content):
                return self._pdf_page(candidate, response, started, ssl_unverified)
            if content_type and not (
                content_type.startswith("text/")
                or content_type in {"application/xhtml+xml", "application/xml"}
            ):
                return self._error(
                    candidate,
                    f"Chưa hỗ trợ content-type {content_type}",
                    started,
                    status_code=response.status_code,
                    content_type=content_type,
                )
            if len(response.content) > MAX_RESPONSE_BYTES:
                return self._error(
                    candidate,
                    f"Nội dung vượt giới hạn {MAX_RESPONSE_BYTES} bytes",
                    started,
                    status_code=response.status_code,
                    content_type=content_type or "text/html",
                )
            title, text, headings, images = _clean_page(response.text, str(response.url))
            return ScrapedPage(
                url=str(response.url),
                website_name=candidate.website_name,
                title=title or candidate.title,
                status_code=response.status_code,
                content_type=content_type or "text/html",
                text=text,
                headings=headings,
                content_hash=_hash_text(text),
                elapsed_ms=int((time.perf_counter() - started) * 1_000),
                ssl_unverified=ssl_unverified,
                images=images,
            )
        except (httpx.HTTPError, UnicodeError, ValueError) as exc:
            return self._error(candidate, str(exc), started)

    def _pdf_page(
        self, candidate: UrlCandidate, response: httpx.Response, started: float, ssl_unverified: bool
    ) -> ScrapedPage:
        """PDF có lớp chữ -> văn bản (pdf.py). Lỗi giữ tiền tố "Chưa hỗ trợ content-type" / "Nội dung vượt giới hạn"
        -> fallback bỏ qua trình duyệt, lấy qua Tavily extract như trước khi có bộ đọc PDF (PDF scan, file hỏng)."""
        if len(response.content) > MAX_PDF_BYTES:
            return self._error(candidate, f"Nội dung vượt giới hạn {MAX_PDF_BYTES} bytes (PDF)", started,
                               status_code=response.status_code, content_type="application/pdf")
        try:
            text, title, pages = pdf_to_text(response.content, MAX_TEXT_CHARS)
        except Exception as exc:  # noqa: BLE001 - pdfplumber / pdfminer ném nhiều loại lỗi với file hỏng
            return self._error(candidate, f"Chưa hỗ trợ content-type application/pdf (đọc lỗi: {exc})", started,
                               status_code=response.status_code, content_type="application/pdf")
        if len(text) < MIN_PDF_TEXT_CHARS:
            return self._error(candidate, f"Chưa hỗ trợ content-type application/pdf (không có lớp chữ, {pages} trang"
                               " — có thể là bản scan)", started, status_code=response.status_code,
                               content_type="application/pdf")
        return ScrapedPage(
            url=str(response.url),
            website_name=candidate.website_name,
            title=candidate.title or title or str(response.url).rsplit("/", 1)[-1],
            status_code=response.status_code,
            content_type="application/pdf",
            text=text,
            content_hash=_hash_text(text),
            elapsed_ms=int((time.perf_counter() - started) * 1_000),
            ssl_unverified=ssl_unverified,
        )

    @staticmethod
    def _get_with_safe_redirects(client: httpx.Client, url: str) -> httpx.Response:
        current_url = url
        for _ in range(6):
            is_public, reason = _is_public_url(current_url)
            if not is_public:
                raise ValueError(reason or "URL redirect bị từ chối")
            response = client.get(current_url)
            if response.is_redirect:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("Redirect không có header Location")
                current_url = urljoin(current_url, location)
                continue
            response.raise_for_status()
            return response
        raise ValueError("Vượt quá 5 lần redirect")

    @staticmethod
    def _error(
        candidate: UrlCandidate,
        message: str,
        started: float,
        *,
        status_code: int | None = None,
        content_type: str = "text/html",
    ) -> ScrapedPage:
        return ScrapedPage(
            url=candidate.url,
            website_name=candidate.website_name,
            title=candidate.title,
            status_code=status_code,
            content_type=content_type,
            error=message[:1_000],
            elapsed_ms=int((time.perf_counter() - started) * 1_000),
        )


def scrape_batch(
    scraper: PageScraper,
    candidates: list[UrlCandidate],
    *,
    max_workers: int,
) -> list[ScrapedPage]:
    if not candidates:
        return []
    results: dict[str, ScrapedPage] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(candidates))) as executor:
        futures = {executor.submit(scraper.scrape, item): item for item in candidates}
        for future in as_completed(futures):
            candidate = futures[future]
            try:
                results[candidate.url] = future.result()
            except Exception as exc:  # defensive isolation between sources
                results[candidate.url] = ScrapedPage(
                    url=candidate.url,
                    website_name=candidate.website_name,
                    title=candidate.title,
                    error=f"Lỗi scraper không dự kiến: {exc}"[:1_000],
                )
    return [results[item.url] for item in candidates]
