"""Thẩm định lời của agent lớp 3 bằng 1 lượt gọi model RIÊNG (lời gọi độc lập, không thấy hội thoại tìm kiếm của agent)
— 2026-10-24, người dùng chốt. Model: `VERIFIER_MODEL`, không đặt -> `OPENAI_MODEL` (GPT-6 Luna, người dùng chốt
2026-10-24: "dùng Luna chung cho toàn bộ"; trước đó mặc định GPT-6.1 Sol, ~20× giá).

Chỉ chạy khi đường thông thường (extractor + evidence nguyên văn / suy luận phạm vi) KHÔNG cho giá trị của trường. Đầu
vào: thực thể, trường (nhãn, đơn vị chuẩn), giá trị agent đưa (đã ánh xạ về schema + mục gốc), lập luận, phạm vi, các câu
trích đã kiểm NGUYÊN VĂN trong trang. Đầu ra: verdict ok | unclear | wrong + confidence 0–1. Chấp nhận khi ok và
confidence ≥ ACCEPT (0,8 — người dùng 2026-10-24; trước 0,9 "tầm 90% vẫn nhận") -> semantic_check "ok" -> mức
inferred_checked; ok nhưng < 0,8 -> "unclear" -> giữ lại (held_values); wrong -> loại.
"""
from __future__ import annotations

import json
import os
from typing import Any

ACCEPT = 0.8  # người dùng 2026-10-24: 0,9 -> 0,8
# USD / 1M token (chép từ extractor/config/model_prices.yaml; planner không đọc file của extractor)
PRICES = {"gpt-6.1-sol": (2.00, 0.10, 10.00), "gpt-6-luna": (0.10, 0.01, 0.50), "gpt-4o-mini": (0.15, 0.075, 0.60)}

INSTRUCTIONS = """Bạn là người thẩm định số liệu đầu tư của Việt Nam. Một trợ lý khác đã tìm web và đưa ra giá trị cho 1
trường thông tin của 1 thực thể, kèm lập luận và các câu trích NGUYÊN VĂN (hệ thống đã kiểm câu trích có thật trong trang).
Hãy đánh giá: giá trị có được câu trích ủng hộ không, có ĐÚNG NGHĨA của trường không (vd lệ phí hải quan ≠ giá dịch vụ
khai thuê; chi phí xây dựng ≠ giá thuê; nước thải ≠ phí môi trường; chỉ tiêu / kế hoạch ≠ số thực hiện), phạm vi khai báo
(của đúng thực thể / phạm vi lớn hơn / 1 KCN đại diện / trang ghi tên khác) có khớp câu trích không, kỳ (tháng / năm /
cả kỳ thuê) có hợp lý không. Chỉ dựa vào câu trích, không dùng kiến thức ngoài để thay số. Có "dinh_nghia_truong" -> so ĐÚNG định nghĩa đó
(phần "KHÔNG phải ..." là lỗi hay gặp: gặp đúng trường hợp đó -> "wrong").
- Đơn vị: hệ thống tự quy đổi khi được (VND ↔ USD theo tỷ giá cố định, tháng ↔ năm) và GIỮ đơn vị gốc khi không đổi được
  (vd giá gas theo bình cho trường nhiên liệu) — đơn vị khác "đơn vị chuẩn" KHÔNG phải lý do "wrong". Giá trị trộn
  đơn vị giữa các khóa con mà không rõ khóa nào đơn vị gì -> "unclear".
- Ước tính (lap_luan.type = "estimate", có formula / inputs / assumption): chấm (1) số đầu vào có trong câu trích và ĐÚNG
  khái niệm + phạm vi thực thể (thí sinh lớp 12 toàn tỉnh ≠ chỉ tiêu tuyển sinh, ≠ số của 1 trường); (2) giả định có hợp
  lý không; (3) công thức có đi từ đầu vào tới trường được hỏi không. Ước tính hợp lý -> "ok" dù chỉ gần đúng.
- Đếm (lap_luan.type = "count", có "he_thong_da_dem"): CODE đã đếm marker trong TOÀN trang — câu trích chỉ là vài
  dòng mẫu, không cần đủ N dòng; danh bạ doanh nghiệp không ghi "đang hoạt động" vẫn chấp nhận (giá trị = ít nhất N). Chấm marker có đúng chọn ĐỐI TƯỢNG của
  trường (vd dòng công ty FDI thuộc đúng KCN) không; danh sách có thể chưa đủ (ít nhất N) vẫn "ok" nếu đúng nghĩa.
- verdict "ok": giá trị dùng được cho trường này (chấp nhận gần đúng, không cần hoàn hảo).
- verdict "wrong": sai nghĩa trường, sai thực thể, hoặc con số mâu thuẫn / không có trong câu trích.
- verdict "unclear": không đủ căn cứ.
confidence: mức tin 0–1 rằng giá trị DÙNG ĐƯỢC cho trường này — KHÔNG phải xác suất con số đúng tuyệt đối. Ước tính
hợp lý từ đầu vào đúng khái niệm, giả định ghi rõ và hợp lý -> confidence cao dù chỉ là gần đúng; chỉ hạ khi
nghi ngờ đầu vào sai khái niệm / sai thực thể hoặc giả định không hợp lý. note: 1–2 câu lý do (tiếng Việt)."""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["verdict", "confidence", "note"],
    "properties": {"verdict": {"type": "string", "enum": ["ok", "unclear", "wrong"]},
                   "confidence": {"type": "number"}, "note": {"type": "string"}},
}


def verifier_model() -> str:
    return (os.getenv("VERIFIER_MODEL", "").strip() or os.getenv("OPENAI_MODEL", "").strip() or "gpt-6-luna")


def _cost(model: str, usage: Any) -> float:
    price_in, price_cached, price_out = PRICES.get(model, (0, 0, 0))
    cached = usage.input_tokens_details.cached_tokens if getattr(usage, "input_tokens_details", None) else 0
    return round(((usage.input_tokens - cached) * price_in + cached * price_cached + usage.output_tokens * price_out) / 1e6, 6)


async def verify_claim(client: Any, *, entity_label: str, field_label: str, unit: str | None, value: Any,
                       definition: str | None = None, count_check: dict[str, Any] | None = None,
                       items: list[dict[str, Any]], reasoning: dict[str, Any], scope: dict[str, Any] | None,
                       premises: list[dict[str, Any]]) -> dict[str, Any]:
    """-> {semantic_check, confidence, note, model, usage{...}}; lỗi gọi model -> semantic_check None (giữ lại)."""
    model = verifier_model()
    payload = {
        "thuc_the": entity_label, "truong": field_label, "dinh_nghia_truong": definition, "don_vi_chuan": unit,
        "gia_tri_he_thong": value, "muc_goc_cua_tro_ly": items, "lap_luan": reasoning,
        "pham_vi_khai_bao": scope or {"type": "entity"},
        "cau_trich": [{"url": p.get("url"), "quote": p.get("quote")} for p in premises],
    }
    if count_check:  # suy luận đếm: CODE đã đếm marker trong toàn trang (câu trích chỉ là vài dòng mẫu)
        payload["he_thong_da_dem"] = {"marker": count_check.get("marker"), "trang": count_check.get("url"),
                                      "so_lan_xuat_hien": count_check.get("found")}
    request: dict[str, Any] = {
        "model": model, "instructions": INSTRUCTIONS, "input": json.dumps(payload, ensure_ascii=False),
        "text": {"format": {"type": "json_schema", "name": "verdict", "schema": SCHEMA, "strict": True}},
    }
    effort = os.getenv("VERIFIER_REASONING_EFFORT", "medium").strip()
    if effort:
        request["reasoning"] = {"effort": effort}
    try:
        response = await client.responses.create(**request)
        verdict = json.loads(response.output_text)
    except Exception as exc:  # noqa: BLE001 - thẩm định lỗi -> không chấp nhận (giữ lại), không dừng lớp 3
        return {"semantic_check": None, "confidence": None, "note": f"verifier failed: {type(exc).__name__}: {exc}"[:300],
                "model": model, "usage": None}
    confidence = float(verdict.get("confidence") or 0)
    check = {"ok": "ok" if confidence >= ACCEPT else "unclear", "wrong": "wrong"}.get(verdict.get("verdict"), "unclear")
    u = response.usage
    usage = {"model": f"verifier:{model}", "calls": 1, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cached_input_tokens": u.input_tokens_details.cached_tokens if u.input_tokens_details else 0,
             "estimated_cost_usd": _cost(model, u)}
    return {"semantic_check": check, "confidence": round(confidence, 3), "note": verdict.get("note"), "model": model,
            "verdict": verdict.get("verdict"), "usage": usage}
