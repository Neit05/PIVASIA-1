"""Configuration loaded from environment and a replaceable YAML reliability map."""
from __future__ import annotations
from pathlib import Path
import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict


_SERVICE_DIR = Path(__file__).resolve().parents[1]  # extractor/
# .env chung ở gốc repo (chạy venv); .env trong thư mục đang chạy (nếu có) ghi đè. Docker: compose truyền qua env_file.
_ROOT_ENV = _SERVICE_DIR.parent / ".env"


def _config_file(path: str) -> Path:
    """Đường dẫn file cấu hình: tương đối với thư mục đang chạy, không có thì tương đối với extractor/."""
    candidate = Path(path)
    return candidate if candidate.exists() else _SERVICE_DIR / path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(_ROOT_ENV, ".env"), extra="ignore")
    llm_provider: str = "openai"  # openai | mock (mock: regex, cho test)
    openai_api_key: str | None = None
    openai_model: str = "gpt-6-luna"  # 2026-10-17: thay gpt-4o-mini (experiments/2026-10-17_model-compare)
    # Model suy luận (gpt-5*/gpt-6*/o*): none | low | medium | high | xhigh | max; rỗng = mặc định của model (Luna: medium).
    # Model suy luận không nhận temperature (trừ effort=none) -> llm_extractor.sampling_kwargs.
    openai_reasoning_effort: str = "medium"
    # Model đọc ảnh bản đồ (maps.py); rỗng = openai_model.
    openai_vision_model: str = ""
    max_retries: int = 2
    # Chạy song song 4 pass của 1 document (tắt nếu OpenAI trả 429 thường xuyên).
    parallel_passes: bool = True
    source_reliability_path: str = "config/source_reliability.yaml"
    model_prices_path: str = "config/model_prices.yaml"
    # Lớp 2: lọc nội dung theo mức liên quan trước khi gửi LLM (tắt: RELEVANCE_FILTER=false)
    relevance_filter: bool = True
    relevance_path: str = "config/relevance.yaml"
    # Bản đồ quy hoạch KCN từ ảnh của trang (app/extraction/maps.py; cần LLM_PROVIDER=openai).
    map_vision: bool = True
    # Đọc lại mặt bằng ở detail=high để đọc TỶ LỆ in trên ảnh (tắt -> mọi mặt bằng vào 1/2000 theo mặc định).
    map_vision_high: bool = True
    map_max_images_per_doc: int = 4

    def scoring_config(self) -> dict[str, object]:
        with _config_file(self.source_reliability_path).open(encoding="utf-8") as stream:
            return yaml.safe_load(stream) or {}

    def estimate_cost_usd(self, model: str | None, input_tokens: int, output_tokens: int,
                          cached_input_tokens: int = 0) -> float | None:
        """USD ước tính theo config/model_prices.yaml; None nếu không có giá cho model. Phần input đọc từ prompt cache
        tính theo giá `cached_input` (không khai báo -> giá input thường)."""
        path = _config_file(self.model_prices_path)
        if not model or not path.exists():
            return None
        with path.open(encoding="utf-8") as stream:
            prices = (yaml.safe_load(stream) or {}).get("model_prices", {})
        price = prices.get(model)
        if not price:
            return None
        cached = min(int(cached_input_tokens or 0), input_tokens)
        cost = ((input_tokens - cached) * float(price["input"]) + cached * float(price.get("cached_input", price["input"]))
                + output_tokens * float(price["output"]))
        return round(cost / 1_000_000, 6)

    def relevance_config_path(self) -> str:
        return str(_config_file(self.relevance_path))
