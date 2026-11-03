from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import httpx

from .config import Settings
from .models import UrlCandidate


def website_name(url: str) -> str:
    host = (urlparse(url).hostname or "Nguồn không xác định").removeprefix("www.")
    return host


def classify_source(url: str, title: str = "") -> str:
    """Classify a URL into source quality tiers.

    Tiers (highest → lowest):
      premium_portal – kland.vn, wikipedia.org, danhbakhucongnghiep.com
                       (structured tables: diện tích, chủ đầu tư, giá thuê)
      government     – *.gov.vn, ban quản lý pages
      industry_portal – other industrial park portals
      other          – everything else
    """
    haystack = f"{url} {title}".casefold()
    # Tier 1: Premium data portals with structured tables
    if any(
        term in haystack
        for term in ("kland.vn", "wikipedia.org", "danhbakhucongnghiep")
    ):
        return "premium_portal"
    # Tier 2: Government sources
    if ".gov.vn" in haystack or "ban quản lý" in haystack:
        return "government"
    # Tier 3: Other industry portals
    if any(
        term in haystack
        for term in ("khucongnghiep", "industrial", "viettonkin")
    ):
        return "industry_portal"
    return "other"


SEARCH_ENGINE_HOSTS = {
    "google.com",
    "bing.com",
    "search.yahoo.com",
    "duckduckgo.com",
    "search.brave.com",
}


def normalize_result_url(value: str) -> str | None:
    """Keep only web pages, not API/search-result links or fragments."""
    parsed = urlparse(value.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname.casefold().removeprefix("www.")
    if host in SEARCH_ENGINE_HOSTS or host == "api.tavily.com":
        return None
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path or "/", "", parsed.query, ""))


TAVILY_ENDPOINT = "https://api.tavily.com/search"

# Domain ưu tiên theo loại thực thể: tỉnh -> Wikipedia, khu công nghiệp -> Kland.
PREFERRED_DOMAINS: dict[str, tuple[str, ...]] = {
    "province": ("wikipedia.org",),
    "industrial": ("kland.vn",),
}


def host_in_domains(url: str, domains: tuple[str, ...]) -> bool:
    """Host của URL là 1 trong `domains` hoặc tên miền con của nó (bỏ "www.")."""
    host = (urlparse(url).hostname or "").casefold().removeprefix("www.")
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


BANNED_DOMAINS_PATH = Path(__file__).resolve().parent / "banned_domains.txt"


@lru_cache(maxsize=4)
def _load_banned(path: str) -> tuple[str, ...]:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    return tuple(line.strip().casefold().removeprefix("www.") for line in lines if line.strip() and not line.startswith("#"))


def banned_domains() -> tuple[str, ...]:
    """Domain cấm (banned_domains.txt; đổi file bằng BANNED_DOMAINS_PATH)."""
    return _load_banned(os.getenv("BANNED_DOMAINS_PATH") or str(BANNED_DOMAINS_PATH))


def is_banned(url: str) -> bool:
    return host_in_domains(url, banned_domains())


def direct_search(
    settings: Settings,
    queries: list[str],
    entity_type: str,
    *,
    max_results: int = 5,
    include_preferred: bool = True,
    client: httpx.Client | None = None,
) -> list[UrlCandidate]:
    """Search exactly ``queries`` on Tavily, without rewriting them.

    Mỗi query gọi Tavily 2 lần: lần 1 giới hạn trong domain ưu tiên của
    ``entity_type`` và chỉ lấy 1 kết quả tốt nhất; lần 2 tìm tự do lấy
    ``max_results`` kết quả. Kết quả ưu tiên (của mọi query) đứng đầu, sau đó
    là kết quả tự do theo đúng thứ tự Tavily; URL trùng chỉ giữ lần xuất hiện đầu.
    ``include_preferred=False``: bỏ lần 1 (1 credit Tavily / query thay vì 2) — dùng cho tìm bổ sung.
    """
    if not settings.tavily_keys():
        raise ValueError("Thiếu TAVILY_API_KEY / TAVILY_API_KEYS cho tìm kiếm trực tiếp")
    keys = settings.key_pool()
    domains = PREFERRED_DOMAINS[entity_type]
    owns_client = client is None
    http = client or httpx.Client(
        timeout=settings.request_timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": settings.user_agent},  # key gắn theo từng request (keys.post — tự đổi key khi hết)
    )

    def tavily(query: str, limit: int, include_domains: list[str] | None) -> list[UrlCandidate]:
        body: dict[str, object] = {
            "query": query,
            "search_depth": "basic",
            "topic": "general",
            "max_results": limit,
            "include_answer": False,
            "include_raw_content": False,
        }
        if include_domains:
            body["include_domains"] = include_domains
        elif banned_domains():
            body["exclude_domains"] = list(banned_domains())
        response = keys.post(http, TAVILY_ENDPOINT, body)
        response.raise_for_status()
        found: list[UrlCandidate] = []
        for item in response.json().get("results", [])[:limit]:
            url = normalize_result_url(str(item.get("url", "")))
            if url is None or is_banned(url):  # lọc lại phòng Tavily để lọt domain cấm
                continue
            title = str(item.get("title", "")).strip()
            found.append(
                UrlCandidate(
                    url=url,
                    website_name=website_name(url),
                    title=title,
                    snippet=str(item.get("content", ""))[:500],
                    query=query,
                    score=min(1.0, max(0.0, float(item.get("score") or 0.0))),
                    source_type=classify_source(url, title),
                    preferred=host_in_domains(url, domains),
                )
            )
        return found

    best_preferred: list[UrlCandidate] = []
    free: list[UrlCandidate] = []
    try:
        for query in queries:
            if include_preferred:
                best_preferred.extend(tavily(query, 1, list(domains)))
            free.extend(tavily(query, max_results, None))
    finally:
        if owns_client:
            http.close()

    merged: list[UrlCandidate] = []
    seen: set[str] = set()
    for candidate in [*best_preferred, *free]:
        canonical = candidate.url.rstrip("/").casefold()
        if canonical not in seen:
            seen.add(canonical)
            merged.append(candidate)
    return merged
