"""FastAPI entry point with separate industrial and province extraction endpoints."""
from typing import Any, Literal
from fastapi import FastAPI
from pydantic import BaseModel
from app.agents.extractor_agent import ExtractorAgent, remap_intermediate
from app.schema_catalog import schema_for
from app.models.document import RawDocument
from app.models.result import IndustrialExtractionResult, ProvinceExtractionResult
app = FastAPI(title="Extractor Agent", version="2.0.0")
agent: ExtractorAgent | None = None

def get_agent() -> ExtractorAgent:
    global agent
    if agent is None: agent = ExtractorAgent()
    return agent

@app.get("/health")
def health() -> dict[str, str]: return {"status":"ok"}

@app.get("/schema/{kind}")
def schema(kind: Literal["province", "industrial"]) -> dict[str, Any]:
    """Nhóm/trường/nhãn tiếng Việt + pass phụ trách mỗi trường (dùng cho planner và giao diện web)."""
    return schema_for(kind)

class MapRequest(BaseModel):
    target_name: str
    intermediate: dict[str, Any]

@app.post("/map/{kind}")
def map_intermediate(kind: Literal["province", "industrial"], request: MapRequest) -> dict[str, Any]:
    """Ánh xạ lại tầng trung gian (entity.intermediate của 1 lần extract) -> schema cũ, KHÔNG gọi LLM."""
    return remap_intermediate(kind, request.target_name, request.intermediate)

@app.post("/extract/industrial", response_model=IndustrialExtractionResult)
def extract_industrial(document: RawDocument) -> IndustrialExtractionResult:
    return get_agent().extract_industrial(document)

@app.post("/extract/province", response_model=ProvinceExtractionResult)
def extract_province(document: RawDocument) -> ProvinceExtractionResult:
    return get_agent().extract_province(document)
