from __future__ import annotations

import httpx
from fastapi import FastAPI, HTTPException

from . import __version__
from .config import Settings
from .models import (
    DirectScrapeRequest,
    DirectSearchRequest,
    DirectSearchResponse,
    EntityType,
    ScrapedPage,
    UrlCandidate,
)
from .fallback import apply_fallback
from .scraper import HttpPageScraper, scrape_batch
from .search import PREFERRED_DOMAINS, direct_search, website_name
from .tavily_keys import TavilyKeysExhausted


def create_app(settings: Settings | None = None) -> FastAPI:
    base_settings = settings or Settings.from_env()
    scraper = HttpPageScraper(base_settings)

    app = FastAPI(
        title="PIVASIA Tools API",
        version=__version__,
        description="Tìm kiếm Tavily theo đúng truy vấn + scrape và làm sạch trang (lớp 1).",
    )
    app.state.settings = base_settings
    # Luồng nền kiểm Tavily /usage: chọn key khởi đầu còn credit, dùng lại key được cấp credit mới (tavily_keys.py)
    base_settings.key_pool().start_usage_monitor(base_settings.tavily_usage_check_hours)

    @app.get("/health", tags=["system"])
    def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "live_available": bool(base_settings.tavily_keys()),
            # số key, key đang dùng, key đã hết trong tháng (chỉ 4 ký tự cuối)
            "tavily_keys": base_settings.key_pool().status(),
        }

    @app.post(
        "/api/v1/search/{entity_type}",
        response_model=DirectSearchResponse,
        tags=["components"],
    )
    def search(entity_type: EntityType, request: DirectSearchRequest) -> DirectSearchResponse:
        """Tìm đúng các query được gửi vào (không tự sinh query), ưu tiên domain theo loại."""
        try:
            urls = direct_search(
                base_settings, request.queries, entity_type, max_results=request.max_results,
                include_preferred=request.preferred,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TavilyKeysExhausted as exc:
            raise HTTPException(status_code=503, detail=f"Tavily: {exc}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Tavily: {exc}") from exc
        return DirectSearchResponse(
            entity_type=entity_type,
            preferred_domains=list(PREFERRED_DOMAINS[entity_type]),
            queries=request.queries,
            urls=urls,
        )

    @app.post(
        "/api/v1/scrape",
        response_model=list[ScrapedPage],
        tags=["components"],
    )
    def scrape(request: DirectScrapeRequest) -> list[ScrapedPage]:
        candidates = [UrlCandidate(url=url, website_name=website_name(url)) for url in request.urls]
        pages = scrape_batch(scraper, candidates, max_workers=base_settings.max_scrape_workers)
        # Tự scrape thất bại (403, Cloudflare, rỗng, PDF…) -> nội dung Tavily đã thu thập
        return apply_fallback(base_settings, pages)

    return app


app = create_app()
