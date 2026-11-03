"""HTTP client async cho Extractor API (/extract/province, /extract/industrial).

Mỗi request gắn với ĐÚNG 1 thực thể đích (`target_name`); response trả về
`entity` (1 bản ghi) hoặc null.

Chính sách thời gian chờ / retry:
  - Chờ tối đa `timeout` giây (mặc định 300s = 5 phút). Quá hạn hoặc lỗi
    -> raise, executor bỏ qua document đó. KHÔNG retry: extractor vẫn tiếp tục
    xử lý request cũ phía server, gửi lại chỉ làm trích trùng và tốn thêm LLM.
  - Chỉ retry khi KHÔNG kết nối được (httpx.ConnectError) — request chưa tới
    server nên gửi lại là an toàn.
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

_retry_on_connect_error = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    retry=retry_if_exception_type(httpx.ConnectError),
)


class ExtractorClient:
    """Client gọi 2 API extractor: province và industrial (localhost:8001 mặc định)."""

    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @_retry_on_connect_error
    async def _post(self, path: str, json_body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(url, json=json_body)
            response.raise_for_status()
            return response.json()

    async def extract(
        self, entity_type: str, document: dict[str, Any]
    ) -> dict[str, Any]:
        """Gọi extractor tương ứng theo entity_type ('province' | 'industrial').

        `document` phải có `target_name` (thực thể đích của task).
        """
        path = f"/extract/{entity_type}"
        logger.info(
            "Gọi extractor %s cho document_id=%s target=%r",
            path,
            document.get("document_id"),
            document.get("target_name"),
        )
        return await self._post(path, document)

    async def map_intermediate(self, entity_type: str, target_name: str, intermediate: dict[str, Any]) -> dict[str, Any]:
        """Tầng trung gian {đường dẫn: giá trị thô} -> schema (luật ánh xạ / đơn vị / tỷ giá của extractor, KHÔNG gọi LLM).
        Trả {"entity": {...nhóm..., raw_values, derivations}, "notes": [...]}."""
        return await self._post(f"/map/{entity_type}", {"target_name": target_name, "intermediate": intermediate})
