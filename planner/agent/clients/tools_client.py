"""HTTP client async cho Tools API (search, scrape).

Mọi request ra ngoài đều được bọc bằng tenacity.retry: retry 3 lần với
exponential backoff (1s -> 2s -> 4s) khi gặp httpx.RequestError hoặc status 5xx.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)


class RetryableHTTPError(Exception):
    """Raised khi response trả về status 5xx, để tenacity biết cần retry."""


def _raise_for_retryable_status(response: httpx.Response) -> None:
    if response.status_code >= 500:
        raise RetryableHTTPError(
            f"Server error {response.status_code} từ {response.request.url}"
        )


_retry_policy = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    retry=retry_if_exception_type((httpx.RequestError, RetryableHTTPError)),
)


class ToolsClient:
    """Client gọi 2 API: search và scrape (localhost:8000 theo mặc định)."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @_retry_policy
    async def _post(self, path: str, json_body: dict[str, Any]) -> Any:
        url = f"{self._base_url}{path}"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(url, json=json_body)
            _raise_for_retryable_status(response)
            response.raise_for_status()
            return response.json()

    async def search(
        self, entity_type: str, queries: list[str], max_results: int = 5, preferred: bool = True
    ) -> dict[str, Any]:
        """Gọi POST /api/v1/search/{entity_type}.

        Tools tìm ĐÚNG các query truyền vào (không tự sinh thêm). Response:
        {entity_type, preferred_domains, queries, urls[]} — urls đã được tools
        sắp: 1 kết quả tốt nhất của domain ưu tiên đứng đầu, sau đó là kết quả
        tìm tự do theo thứ tự Tavily, đã bỏ trùng. Không sắp xếp lại phía client.
        preferred=False: tools bỏ lần gọi "domain ưu tiên" (1 request Tavily thay vì 2) — dùng cho tìm bổ sung.
        """
        logger.info("Gọi search/%s với queries=%r", entity_type, queries)
        return await self._post(
            f"/api/v1/search/{entity_type}",
            {"queries": queries, "max_results": max_results, "preferred": preferred},
        )

    async def scrape(self, urls: list[str]) -> list[dict[str, Any]]:
        """Gọi POST /api/v1/scrape. Trang bị chuyển hướng (tools trả `url` = URL đích) -> gắn `requested_url` = URL đã gửi
        (tools trả đúng thứ tự, 1 trang / URL — kể cả trang lấy qua Tavily dự phòng), để biết URL gửi đi đã được đọc."""
        logger.info("Gọi scrape cho %d URL", len(urls))
        result = await self._post("/api/v1/scrape", {"urls": urls})
        # API trả về 1 list ở top-level theo spec
        if isinstance(result, list):
            pages = result
        else:
            pages = result.get("results", []) if isinstance(result, dict) else []
        return tag_requested_urls(urls, pages)


def tag_requested_urls(urls: list[str], pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ghép trang với URL đã gửi theo thứ tự; số trang khác số URL -> không ghép (không đoán)."""
    if len(pages) != len(urls):
        logger.warning("scrape trả %d trang cho %d URL -> không gắn requested_url", len(pages), len(urls))
        return pages
    for url, page in zip(urls, pages):
        if isinstance(page, dict) and page.get("url") and page.get("url") != url:
            page["requested_url"] = url
    return pages
