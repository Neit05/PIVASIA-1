"""Định nghĩa TypedDict cho AgentState và Task dùng xuyên suốt LangGraph pipeline."""

from typing import Any, Literal, NotRequired, TypedDict

EntityType = Literal["province", "industrial"]


class Task(TypedDict):
    question: str          # câu hỏi người dùng (đã chuẩn hóa) do Planner sinh ra
    entity_type: EntityType
    raw_question: str      # câu hỏi gốc từ terminal
    # Tên thực thể sạch ("Hà Tĩnh", "Khu công nghiệp VSIP Hải Phòng"); task từ LLM có thể chưa có.
    entity_name: NotRequired[str]
    # Query gửi sang tools search; thiếu/rỗng -> executor dùng [question].
    search_queries: NotRequired[list[str]]
    # Tên gọi khác (agent/aliases.py): gửi extractor (cổng mentions_target); alias đầu = tên tiếng Anh của KCN.
    aliases: NotRequired[list[str]]


class AgentState(TypedDict, total=False):
    # Input
    raw_question: str
    settings: dict[str, Any]            # cài đặt chạy (agent/run_settings.RunSettings) — web gửi; thiếu -> mặc định .env
    # Tìm kiếm một phần (agent/partial.seed_state): thông tin bản nền trong kho; có -> graph bỏ executor
    partial: dict[str, Any]

    # Sau planner
    task: Task

    # Sau executor - từng bước
    urls: list[dict[str, Any]]          # toàn bộ link kho link + urls[] từ tools search (cắt MAX_SOURCES), giữ thứ tự tools
    search_plan: dict[str, Any]         # {entity_type, queries, preferred_domains} đã gửi/nhận từ tools search
    scraped: list[dict[str, Any]]       # response từ /scrape
    extracted: list[dict[str, Any]]     # list các response từ Extractor (mỗi phần tử là 1 extraction response)
    claims: list[dict[str, Any]]        # lời của model (tìm nâng cao / tìm web) — record_merge.collect_claims

    # Sau validator
    retry_attempted: bool               # đã chạy vòng tìm bổ sung field thiếu hay chưa (chỉ chạy tối đa 1 lần)
    missing_fields: list[str]           # field cấp cao còn thiếu TÍNH ĐẾN THỜI ĐIỂM HIỆN TẠI (cuối chu kỳ = sau khi đã thử tìm bổ sung)
    validation_feedback: dict[str, Any] # required_fields, missing_fields_before_retry, missing_fields_after_retry, resolved_fields, retry_attempted...
    merged_entity: dict[str, Any]       # bản ghi cuối cùng sau khi gộp toàn bộ entity trích xuất được
    field_sources: dict[str, Any]       # trường -> {source_url, status, verification_level, evidence, candidates...}
    usage_summary: dict[str, Any]       # tổng token + chi phí ước tính LLM của extractor cho task (theo model)
    timings: dict[str, Any]             # giây theo bước (search/scrape/extract/supplement/advanced) + số lần search, request Tavily
    advanced_attempted: bool            # đã chạy lớp tìm 3 (tìm nâng cao) hay chưa (tối đa 1 lần)
    agent_usage: list[dict[str, Any]]   # token / chi phí của agent lớp 3 (cộng vào usage_summary)
    settings_used: dict[str, Any]       # phần cài đặt ảnh hưởng kết quả (run_settings.effective)
    settings_hash: str                  # dấu vân tay của settings_used — kho chỉ dùng lại kết quả cùng dấu

    # Output
    output_name: str                    # tên thư mục output của thực thể (KCN: "<tên> - <tỉnh>")
    final_output_path: str
    errors: list[str]
