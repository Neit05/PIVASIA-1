"""Extractor orchestration bound to ONE target entity (industrial or province) per document."""
from __future__ import annotations
import logging
from concurrent.futures import ThreadPoolExecutor
from app.config import Settings
from app.extraction.entity_detector import match_target_words, mentions_target
from app.extraction.relevance import filter_document, load_config
from app.extraction.multipass import PASS_ENTITIES, entity_from_intermediate
from app.extraction.maps import MapFindings, VisionClient, find_maps
from app.extraction.llm_extractor import LLMProvider, MockProvider, OpenAIProvider
from app.models.document import RawDocument
from app.models.entity import IndustrialEntity, ExtractedProvince, ProvinceEntity
from app.models.evidence import Evidence
from app.models.result import IndustrialExtractionResult, ProvinceExtractionResult, IndustrialExtractionItem, ProvinceExtractionItem, TokenUsage, InputFilterStats
from app.normalization.province import normalize_province
from app.normalization.status import normalize_status
from app.matching.entity_resolver import EntityResolver
from app.validation.validator import validate_entity
from app.scoring.confidence import calculate_confidence
from app.normalization.field_units import normalize_units
from app.normalization.units import event_messages, number_readings

log=logging.getLogger(__name__)

# Tên pass hợp lệ cho RawDocument.passes (khớp multipass của từng loại).
PASS_NAMES={kind: set(passes) for kind, passes in PASS_ENTITIES.items()}


def finalize_data(kind: str, data: dict, intermediate: dict | None = None) -> list[str]:
    """Bước cuối (tại chỗ) sau ánh xạ: chuẩn hóa tên tỉnh, trạng thái, đơn vị. Trả ghi chú cho document: đơn vị giữ
    nguyên + đọc số theo bảng của LLM (`_number_readings` của tầng trung gian; sự kiện bước ánh xạ ở `_number_checks`)."""
    if kind == "industrial":
        if data.get("location"):
            data["location"]["province"] = normalize_province(data["location"].get("province")) or data["location"].get("province")
        if data.get("operating_period"):
            data["operating_period"]["status"] = normalize_status(data["operating_period"].get("status")) or data["operating_period"].get("status")
    else:
        data["province"] = normalize_province(data.get("province")) or data.get("province")
    inter = intermediate if intermediate is not None else (data.get("intermediate") or {})
    events = list(inter.get("_number_checks") or [])
    # Đơn vị chuẩn của từng trường (config/field_units.yaml); không đổi được -> giữ đơn vị gốc + ghi chú.
    with number_readings(inter.get("_number_readings"), events):
        notes = normalize_units(kind, data)
    return [f"unit not normalized: {n}" for n in notes] + event_messages(events)

def remap_intermediate(kind: str, target_name: str, intermediate: dict) -> dict:
    """Ánh xạ lại tầng trung gian -> schema cũ (không gọi LLM). Trả dữ liệu entity (nhóm + raw_values + derivations)."""
    entity=entity_from_intermediate(kind, target_name, intermediate)
    data=entity.model_dump(exclude={"field_evidence","intermediate","extraction_confidence","source_url"})
    notes=finalize_data(kind, data, entity.intermediate)
    model=IndustrialEntity if kind=="industrial" else ExtractedProvince
    extra={"source_url":"n/a","extraction_confidence":0.5} if kind=="industrial" else {}
    checked=model(**data, **extra).model_dump(exclude={"field_evidence","intermediate","extraction_confidence","source_url","evidence","entity_id","source_title","published_at"})
    return {"entity": checked, "notes": notes}


class ExtractorAgent:
    def __init__(self, provider: LLMProvider|None=None, resolver: EntityResolver|None=None, settings: Settings|None=None,
                 vision: VisionClient|None=None, image_fetch=None):
        self.settings=settings or Settings(); self.provider=provider or self._provider(); self.resolver=resolver or EntityResolver()
        self.vision=vision; self.image_fetch=image_fetch  # tiêm cho test (mặc định: OpenAI + tải ảnh thật)
    def _provider(self) -> LLMProvider:
        p = self.settings.llm_provider.lower()
        if p == "mock":
            return MockProvider()
        if p == "openai":
            if not self.settings.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
            return OpenAIProvider(
                self.settings.openai_api_key,
                self.settings.openai_model,
                parallel_passes=self.settings.parallel_passes,
                reasoning_effort=self.settings.openai_reasoning_effort,
            )
        raise ValueError(f"Unsupported LLM_PROVIDER: {self.settings.llm_provider} (expected openai | mock)")

    @staticmethod
    def _normalize(kind: str, raw: IndustrialEntity | ExtractedProvince, doc: RawDocument
                   ) -> tuple[IndustrialEntity | ProvinceEntity, list[str]]:
        """Entity của LLM -> entity cuối (chuẩn hóa + nguồn + evidence kèm URL). Trả kèm ghi chú đơn vị giữ nguyên."""
        evidence=[Evidence(field_name=f,extracted_value=e.value,source_text=e.source_text,source_url=doc.url,confidence=e.confidence) for f,e in raw.field_evidence.items()]
        meta=dict(source_title=doc.title, published_at=doc.published_at, evidence=evidence)
        if kind=="industrial":
            data=raw.model_dump(exclude={"field_evidence","evidence","entity_id","source_url","source_title","published_at"})
            unit_notes=finalize_data(kind, data)
            return IndustrialEntity(**data, source_url=doc.url or "n/a", **meta), unit_notes
        data=raw.model_dump(exclude={"field_evidence","extraction_confidence"})
        unit_notes=finalize_data(kind, data)
        return ProvinceEntity(**data, source_url=doc.url, extraction_confidence=raw.extraction_confidence, **meta), unit_notes

    def _find_maps(self, document: RawDocument) -> tuple[MapFindings | None, list[str]]:
        """Bản đồ quy hoạch từ ảnh của trang (app/extraction/maps.py). Không đụng entity -> chạy SONG SONG với các pass
        văn bản (luồng phụ trong _run). Trả (kết quả | None nếu không đọc được ảnh, lỗi)."""
        vision=self.vision
        if vision is None:
            if self.settings.llm_provider.lower()!="openai" or not self.settings.openai_api_key:
                return None, ["map vision skipped: needs LLM_PROVIDER=openai"]
            vision=self.vision=VisionClient(self.settings.openai_api_key, self.settings.openai_vision_model or self.settings.openai_model, self.settings.openai_reasoning_effort)
        try:
            found=find_maps([img.model_dump() for img in document.images], document.url, document.target_name,
                            document.target_aliases, vision, max_images=self.settings.map_max_images_per_doc,
                            read_scale=self.settings.map_vision_high, fetch=self.image_fetch)
        except Exception as exc:  # noqa: BLE001 - lỗi đọc ảnh không được làm hỏng phần văn bản
            return None, [f"map vision failed: {type(exc).__name__}: {exc}"[:500]]
        return found, found.errors

    @staticmethod
    def _merge_maps(entity: IndustrialEntity, document: RawDocument, found: MapFindings) -> list[dict]:
        """Kết quả _find_maps -> entity.maps / derivations / raw_values / evidence (link từ văn bản được giữ)."""
        for path, url in found.values.items():
            attr=path.split(".")[-1]
            if getattr(entity.maps, attr):  # văn bản đã có link -> giữ
                continue
            setattr(entity.maps, attr, url)
            if path in found.derivations: entity.derivations[path]=found.derivations[path]
        for path, raw in found.raw_values.items():
            entity.raw_values.setdefault(path, raw)
        for ev in found.evidence:
            entity.evidence.append(Evidence(field_name=ev["field_name"], extracted_value=ev["value"], source_text=ev["source_text"],
                                            source_url=document.url, confidence=ev["confidence"]))
        return found.checked

    def _run(self, document, kind):
        result_type=IndustrialExtractionResult if kind=="industrial" else ProvinceExtractionResult
        item_type=IndustrialExtractionItem if kind=="industrial" else ProvinceExtractionItem
        base=dict(document_id=document.document_id, target_name=document.target_name)
        # Cổng: tài liệu không nhắc tới thực thể đích -> không tốn lượt gọi LLM. Có scope_hint (số của phạm vi khác,
        # planner gắn nhãn suy luận phạm vi) -> bỏ cổng: trang toàn quốc / toàn tỉnh thường không nhắc tên KCN.
        if document.scope_hint is None and not mentions_target(document.full_text, document.target_name, document.target_aliases):
            # KCN: dự phòng khớp từng chữ tên đích với tên trang (tiêu đề / tiêu đề lớn / đuôi URL), >= 60% + chặn số /
            # tỉnh / loại khu (entity_detector.match_target_words, 2026-11-14). Tỉnh: chỉ khớp nguyên cụm như cũ.
            word_match=(match_target_words(document.title, document.content, document.url, document.target_name,
                                           document.target_aliases) if kind=="industrial" else None)
            if word_match is None:
                return result_type(**base, processing_errors=[f"target '{document.target_name}' is not mentioned in the document"])
            base["target_match"]=word_match
        if document.passes:
            unknown=sorted(set(document.passes)-PASS_NAMES[kind])
            if unknown:
                return result_type(**base, processing_errors=[f"unknown {kind} passes: {unknown}; expected {sorted(PASS_NAMES[kind])}"])
        # Lớp 2: chỉ gửi cho LLM các dòng liên quan (app/extraction/relevance.py).
        llm_document=document
        if self.settings.relevance_filter:
            filtered=filter_document(document.content, kind, document.target_name, load_config(self.settings.relevance_config_path()), passes=document.passes)
            base["input_filter"]=InputFilterStats(original_chars=filtered.original_chars, sent_chars=filtered.sent_chars, applied=filtered.applied, reason=filtered.reason, truncated=filtered.truncated)
            llm_document=document.model_copy(update={"content": filtered.text})
        errors=[]; raw=None; retries=0
        usage=TokenUsage(model=getattr(self.provider,"model",None))
        # Bản đồ từ ảnh (maps.* thuộc pass cost) không phụ thuộc văn bản -> đọc ảnh SONG SONG với các pass LLM.
        want_maps=(kind=="industrial" and self.settings.map_vision and bool(document.images)
                   and (not document.passes or "cost" in document.passes))
        maps_pool=ThreadPoolExecutor(max_workers=1) if want_maps else None
        maps_future=maps_pool.submit(self._find_maps, document) if maps_pool else None
        extract=self.provider.extract_industrial_entity if kind=="industrial" else self.provider.extract_province_entity
        for retries in range(self.settings.max_retries+1):
            try:
                raw, pass_errors, call_usage=extract(llm_document)
                errors.extend(pass_errors); usage.add(call_usage.input_tokens, call_usage.output_tokens, call_usage.calls, call_usage.cached_input_tokens, call_usage.reasoning_tokens); break
            except Exception as exc:  # noqa: BLE001 - lỗi bất thường (lỗi từng pass đã được ghi trong pass_errors) -> thử lại
                errors.append(f"extraction attempt {retries+1}: {type(exc).__name__}")
        found, map_errors=None, []
        if maps_future is not None:
            found, map_errors=maps_future.result()
            maps_pool.shutdown()
            if found is not None and found.calls: usage.add(found.input_tokens, found.output_tokens, found.calls)
        usage.estimated_cost_usd=self.settings.estimate_cost_usd(usage.model, usage.input_tokens, usage.output_tokens, usage.cached_input_tokens) if usage.calls else None
        if raw is None:
            return result_type(**base, processing_errors=errors+map_errors, retry_count=retries, usage=usage)
        entity, unit_notes=self._normalize(kind, raw, document)
        errors.extend(unit_notes)
        if want_maps:
            errors.extend(map_errors)
            base["map_images"]=self._merge_maps(entity, document, found) if found is not None else []
        match=self.resolver.resolve(entity); validation=validate_entity(entity); confidence=calculate_confidence(entity,match,validation,self.settings.scoring_config())
        item=item_type(entity=entity,match=match,validation=validation,confidence=confidence)
        return result_type(**base, entity=item, processing_errors=errors, retry_count=retries, usage=usage)

    def extract_industrial(self, document): return self._run(document,"industrial")
    def extract_province(self, document): return self._run(document,"province")
