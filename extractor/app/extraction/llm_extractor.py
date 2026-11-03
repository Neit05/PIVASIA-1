"""LLM providers bound to ONE target entity per extraction (industrial or province)."""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from pydantic import BaseModel

from app.models.document import RawDocument
from app.models.entity import (
    ExtractedProvince,
    Identification,
    IndustrialEntity,
    LandScale,
    Location,
    OperatingPeriod,
)
from app.models.enums import EntityType
from app.models.evidence import FieldEvidence
from app.models.result import TokenUsage
from app.normalization.units import convert

from .entity_detector import core_name, fold
from .multipass import PASS_ENTITIES, merge_passes
from .prompts import PASS_PROMPTS, scope_rules

log = logging.getLogger(__name__)

# Model suy luận của OpenAI: không nhận temperature (400 "Unsupported parameter") trừ khi reasoning.effort = none.
_REASONING_MODEL = re.compile(r"^(o\d|gpt-5|gpt-6)")


def is_reasoning_model(model: str | None) -> bool:
    return bool(model and _REASONING_MODEL.match(model))


def sampling_kwargs(model: str | None, effort: str | None = None) -> dict:
    """Tham số lấy mẫu cho Responses API: model thường -> temperature=0 (giảm dao động/bịa); model suy luận ->
    reasoning.effort (nếu đặt) và chỉ kèm temperature=0 khi effort = none (2026-10-17, đo trên gpt-6-luna)."""
    if not is_reasoning_model(model):
        return {"temperature": 0}
    out: dict = {"reasoning": {"effort": effort}} if effort else {}
    if effort == "none":
        out["temperature"] = 0
    return out


# (entity | None, processing errors, token usage of this extraction)
IndustrialOutcome = tuple[Optional[IndustrialEntity], list[str], TokenUsage]
ProvinceOutcome = tuple[Optional[ExtractedProvince], list[str], TokenUsage]


def target_input(document: RawDocument) -> str:
    """User message: the target entity first (+ SCOPE line for a scope inference), then the document text."""
    scope = f"\nSCOPE: {document.scope_hint.name}" if document.scope_hint else ""
    return f"TARGET ENTITY: {document.target_name}{scope}\n\nDOCUMENT:\n{document.full_text}"


def system_prompt(document: RawDocument, kind: str, name: str) -> str:
    """Prompt của pass; request có scope_hint -> thêm khối SCOPE OVERRIDE (request thường: prompt không đổi)."""
    base = PASS_PROMPTS[kind][name]
    return base + scope_rules(document.scope_hint.type) if document.scope_hint else base


class LLMProvider:
    """4 pass LLM (song song) cho 1 thực thể đích -> gộp thành 1 entity. Lớp con chỉ cần cài `_chat_json_with_usage`
    (hoặc `_chat_json` nếu không báo token)."""

    parallel_passes: bool = True
    model: str | None = None

    def extract_industrial_entity(self, document: RawDocument) -> IndustrialOutcome:
        return self._run_multipass(document, "industrial")

    def extract_province_entity(self, document: RawDocument) -> ProvinceOutcome:
        return self._run_multipass(document, "province")

    def _run_multipass(self, document: RawDocument, kind: str):
        """Chạy các pass rồi gộp; 1 pass lỗi được ghi vào errors, không làm hỏng các pass khác.
        document.passes: chỉ chạy các pass được yêu cầu (tên pass đã được ExtractorAgent kiểm tra)."""
        names = [name for name in PASS_ENTITIES[kind] if not document.passes or name in document.passes]
        user_text = target_input(document)
        token_log: list[tuple] = []  # list.append là nguyên tử -> an toàn giữa các luồng

        def run(name: str) -> tuple[str, Optional[BaseModel], str | None]:
            model_cls = PASS_ENTITIES[kind][name]
            try:
                raw, tokens = self._chat_json_with_usage(
                    system_prompt(document, kind, name), user_text, model_cls.model_json_schema()
                )
                token_log.append(tokens)
                parsed, dropped = model_cls.salvage_validate_json(raw)
                note = (
                    f"{kind} pass '{name}': kept in raw_values (invalid type): {', '.join(dropped)}"
                    if dropped
                    else None
                )
                return name, parsed, note
            except Exception as exc:  # noqa: BLE001 - 1 pass lỗi không được làm hỏng các pass khác
                log.warning("%s multipass %s failed: %s", kind, name, exc)
                return name, None, f"{kind} pass '{name}' failed: {type(exc).__name__}: {exc}"[:500]

        if self.parallel_passes and len(names) > 1:
            with ThreadPoolExecutor(max_workers=len(names)) as pool:
                outcomes = list(pool.map(run, names))
        else:
            outcomes = [run(name) for name in names]
        parsed = {name: result for name, result, _ in outcomes}
        usage = TokenUsage(model=self.model)
        for tokens in token_log:  # (input, output[, cached_input[, reasoning]])
            usage.add(tokens[0], tokens[1], cached_input_tokens=tokens[2] if len(tokens) > 2 else 0,
                      reasoning_tokens=tokens[3] if len(tokens) > 3 else 0)
        entity = merge_passes(kind, document.target_name, *(parsed.get(name) for name in PASS_ENTITIES[kind]))
        return entity, [error for _, _, error in outcomes if error], usage

    def _chat_json(self, system_prompt: str, user_text: str, schema: dict) -> str:
        """Lớp con: gọi LLM, trả văn bản JSON."""
        raise NotImplementedError

    def _chat_json_with_usage(self, system_prompt: str, user_text: str, schema: dict) -> tuple[str, tuple]:
        """JSON text + (input, output[, cached_input[, reasoning]]) tokens. Providers reporting usage override this."""
        return self._chat_json(system_prompt, user_text, schema), (0, 0)


class MockProvider(LLMProvider):
    """Deterministic regex provider (tests, LLM_PROVIDER=mock): keeps only the match that is the target."""

    industrial_pattern = re.compile(
        r"(?P<prefix>Khu công nghiệp|KCN|Cụm công nghiệp|CCN)\s+(?P<name>[A-ZÀ-ỴĐ][\wÀ-ỹĐđ .\-]+?)"
        r"(?=\s+(?:thuộc|tại|ở|có|đang|do|diện|với|,|\.|;)|$)",
        re.I,
    )
    province_pattern = re.compile(
        r"(?:tỉnh|thành phố)\s+([A-ZÀ-ỴĐ][\wÀ-ỹĐđ .\-]+?)(?=\s+(?:có|với|là|thuộc|,|\.|;)|$)",
        re.I,
    )

    def extract_industrial_entity(self, document: RawDocument) -> IndustrialOutcome:
        text = document.full_text
        target = core_name(document.target_name)
        for m in self.industrial_pattern.finditer(text):
            prefix, name = m.group("prefix"), m.group("name").strip()
            if fold(name) != target:
                continue
            et = (
                EntityType.INDUSTRIAL_PARK
                if prefix.lower() in {"kcn", "khu công nghiệp"}
                else EntityType.INDUSTRIAL_CLUSTER
            )
            window = text[max(0, m.start()) : min(len(text), m.start() + 1200)]
            fields: dict[str, FieldEvidence] = {
                "identification.name": FieldEvidence(value=name, source_text=m.group(0), confidence=0.95)
            }
            area_ha = None
            area = re.search(
                r"diện tích\s+(\d+(?:[,.]\d+)?)\s*(km2|km²|ha|hectare|m2|m²)", window, re.I
            )
            if area:
                area_ha = convert(float(area.group(1).replace(",", ".")), area.group(2), "ha")
                fields["land_scale.total_area_ha"] = FieldEvidence(
                    value=area.group(1), source_text=area.group(0), confidence=0.92
                )
            province_m = self.province_pattern.search(window)
            province = province_m.group(1).strip() if province_m else None
            if province_m:
                fields["location.province"] = FieldEvidence(
                    value=province, source_text=province_m.group(0), confidence=0.9
                )
            investor_m = re.search(r"(?:do|chủ đầu tư là|nhà đầu tư là)\s+([^,.]+)", window, re.I)
            investor = investor_m.group(1).strip() if investor_m else None
            if investor_m:
                fields["land_scale.investor"] = FieldEvidence(
                    value=investor, source_text=investor_m.group(0), confidence=0.85
                )
            status_m = re.search(r"(đang hoạt động|đang xây dựng|đang triển khai)", window, re.I)
            status = status_m.group(1) if status_m else None
            if status_m:
                fields["operating_period.status"] = FieldEvidence(
                    value=status, source_text=status_m.group(0), confidence=0.9
                )
            entity = IndustrialEntity(
                identification=Identification(name=document.target_name, entity_type=et),
                location=Location(province=province),
                land_scale=LandScale(total_area_ha=area_ha, investor=investor),
                operating_period=OperatingPeriod(status=status),
                field_evidence=fields,
                source_url=document.url or "n/a",
                source_title=document.title,
                published_at=document.published_at,
                extraction_confidence=0.85,
            )
            return entity, [], TokenUsage()
        return None, [], TokenUsage()

    def extract_province_entity(self, document: RawDocument) -> ProvinceOutcome:
        text = document.full_text
        target = core_name(document.target_name)
        for m in self.province_pattern.finditer(text):
            if fold(m.group(1)) != target:
                continue
            window = text[max(0, m.start()) : min(len(text), m.start() + 2500)]
            evidence: dict[str, FieldEvidence] = {}
            groups: dict = {}
            area = re.search(r"diện tích\s+(\d+(?:[,.]\d+)?)\s*(km2|km²|ha)\b", window, re.I)
            if area:
                groups["geographic_economy"] = {
                    "area": {"value": float(area.group(1).replace(",", ".")), "unit": area.group(2)}
                }
                evidence["geographic_economy.area"] = FieldEvidence(
                    value=area.group(1), source_text=area.group(0), confidence=0.9
                )
            pop = re.search(r"dân số\s+(\d+(?:[,.]\d+)?)\s*(triệu|nghìn)?\s*người", window, re.I)
            if pop:
                groups.setdefault("human_resources", {})["population"] = {
                    "value": float(pop.group(1).replace(",", ".")),
                    "unit": f"{pop.group(2) + ' ' if pop.group(2) else ''}người",
                }
                evidence["human_resources.population"] = FieldEvidence(
                    value=pop.group(0), source_text=pop.group(0), confidence=0.9
                )
            if not groups:
                return None, [], TokenUsage()
            entity = ExtractedProvince(
                province=document.target_name,
                field_evidence=evidence,
                extraction_confidence=0.85,
                **groups,
            )
            return entity, [], TokenUsage()
        return None, [], TokenUsage()



class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str, model: str, parallel_passes: bool = True, reasoning_effort: str = "") -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.parallel_passes = parallel_passes
        self.sampling = sampling_kwargs(model, reasoning_effort or None)

    def _chat_json_with_usage(self, system_prompt: str, user_text: str, schema: dict) -> tuple[str, tuple]:
        response = self.client.responses.create(
            model=self.model,
            instructions=system_prompt,
            input=user_text,
            **self.sampling,  # model thường: temperature=0 (giảm dao động/bịa); model suy luận: reasoning.effort
            text={
                "format": {
                    "type": "json_schema",
                    "name": "extraction_payload",
                    "schema": schema,
                    "strict": False,
                }
            },
        )
        text = response.output_text
        if not text:
            raise ValueError("OpenAI returned no extraction text")
        usage = getattr(response, "usage", None)
        details = getattr(usage, "input_tokens_details", None) if usage else None
        out_details = getattr(usage, "output_tokens_details", None) if usage else None
        tokens = (
            (getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0,
             getattr(details, "cached_tokens", 0) or 0, getattr(out_details, "reasoning_tokens", 0) or 0)
            if usage
            else (0, 0, 0, 0)
        )
        return text, tokens
