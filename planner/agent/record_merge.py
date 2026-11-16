"""Kiểm tra + gộp nhiều bản ghi extractor (mỗi document 1 bản) thành 1 bản ghi cho thực thể.

Hàm thuần (không gọi mạng) để validator dùng và dễ test.

Với mỗi trường lá của schema (schema_map.pass_fields — lấy từ extractor /schema):
  1. Gom ứng viên: giá trị khác rỗng từ từng document + evidence + nguồn.
  2. Kiểm tra từng ứng viên:
       ERROR  -> loại ứng viên: số âm, % > 100 (trường *_rate), năm phi lý, giá trị số không khớp evidence,
                 project_lifetime_years không ghi thời hạn "N năm".
       WARNING -> vẫn dùng nhưng xếp sau: không có evidence, evidence không có trong văn bản nguồn.
  3. Chọn ứng viên tốt nhất: hợp lệ > chưa kiểm chứng; trang CHỦ ĐẦU TƯ trong kho link > gov.vn >
     wikipedia/kland = trang DANH BẠ trong kho link (iip, idpvn) > khác;
     năm mới hơn; độ tin cậy evidence; thứ tự document.
     Trường danh sách (sân bay, ngành nghề...) -> HỢP các ứng viên hợp lệ, bỏ trùng.
  4. Mâu thuẫn: các giá trị số hợp lệ CÙNG đơn vị (extractor đã quy về đơn vị chuẩn) lệch nhau > 5% -> WARNING
     + `field_sources[path].conflict = True` (chỉ gắn cờ, không hạ mức).

Mức tin cậy (`field_sources[path].verification_level`, từ 2026-10-23) — 7 mức, cao -> thấp:
  evidence          Có bằng chứng: evidence nguyên văn trong trang hệ thống đã tải, số khớp evidence, chép thẳng.
  derived           Suy ra theo luật: như trên nhưng giá trị TÍNH theo công thức (derivation của extractor, hoặc suy luận
                    số học của model mà code tính lại khớp và số đầu vào có trong tiền đề).
  inferred_checked  Suy luận đã thẩm định: suy luận bằng lời của model, tiền đề nguyên văn trong trang, lớp thẩm định
                    ngữ nghĩa trả "ok".
  inferred          Suy luận chưa thẩm định: như trên nhưng chưa thẩm định (hoặc thẩm định "không rõ").
  unverified        Chưa kiểm chứng: có trang nhưng không đối chiếu được (thiếu evidence / evidence không có trong trang).
  model_claim       Chưa kiểm duyệt: chỉ có lời của model (không mở được trang, hoặc tiền đề không kiểm được).
  rejected          Bị loại: vi phạm luật ở bước 2 / thẩm định "sai" — chỉ còn trong cảnh báo.
  static            Điền sẵn (schema v2, 2026-10-30): giá trị cố định toàn quốc từ extractor config/static_values.yaml
                    (phí hải quan, biểu giá điện EVN) — chỉ điền khi trường TRỐNG sau khi gộp, phạm vi `national`.
Lời của model (`claims`, xem `collect_claims`) mức model_claim, và suy luận PHẠM VI trên trường không thuộc
general_scope_fields.json -> KHÔNG vào bản ghi, giữ trong `merged_entity.held_values` (không tính độ bao phủ).
Khi chọn ứng viên: evidence = derived (cùng tầng, giữ cách chọn cũ) > inferred_checked > inferred > unverified.

Schema v2 (2026-10-30, docs/agents/schema-v2.md): trường `tên : text` (shape named_text) HỢP theo khóa giữa các nguồn,
trùng khóa -> năm mới hơn thắng, cùng năm / không năm -> nguồn tốt hơn; mỗi mục gắn `source_url`; trích đoạn không có
trong văn bản trang bị bỏ. Danh sách giá / dòng T13–T14 (PICK_LIST_FIELDS) CHỌN 1 nguồn (không hợp), nguồn chỉ có "tin
rao" xếp dưới.
"""

from __future__ import annotations

import ast
import json
import operator
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .schema_map import all_fields, get_schema, pass_fields

CONFLICT_TOLERANCE = 0.05
FORMULA_TOLERANCE = 0.01  # suy luận số học: kết quả code tính lại lệch giá trị model đưa <= 1%

VERIFICATION_LEVELS = ("evidence", "derived", "static", "inferred_checked", "inferred", "unverified", "model_claim",
                       "rejected")
# Tầng khi chọn ứng viên (cao hơn thắng); model_claim / rejected không bao giờ được chọn.
_LEVEL_TIER = {"evidence": 4, "derived": 4, "inferred_checked": 3, "inferred": 2, "unverified": 1}
# direct: agent đọc thẳng số từ câu trích nhưng extractor không trích được; identity: trang ghi tên thực thể khác /
# thiếu số (2026-10-24, lớp tìm 3).
# estimate: ước tính từ dữ liệu một phần + giả định (vd HS lớp 12 × 3 ≈ HS THPT) — người dùng chọn phương án B 2026-10-24:
# agent tự ước tính, công thức tự do, CHỈ vào bản ghi khi thẩm định ok ≥ ACCEPT (0,8); không bao giờ lên mức derived.
# count: đếm dòng của danh sách / bảng trong nguồn (code đếm `count_marker`), giá trị = ít nhất N (2026-10-24).
INFERENCE_TYPES = ("arithmetic", "estimate", "count", "scope", "combination", "qualitative", "direct", "identity")

GENERAL_SCOPE_PATH = Path(__file__).resolve().parent / "general_scope_fields.json"


@lru_cache(maxsize=1)
def _general_scope_config() -> dict[str, Any]:
    if not GENERAL_SCOPE_PATH.exists():
        return {}
    return json.loads(GENERAL_SCOPE_PATH.read_text(encoding="utf-8"))


def general_scope_fields(kind: str) -> set[str]:
    """Trường "áp dụng chung": được nhận số cấp tỉnh / quốc gia cho thực thể (suy luận phạm vi)."""
    return set(_general_scope_config().get(kind) or [])


def issue(field_name: str | None, message: str, severity: str) -> dict[str, Any]:
    """Cùng định dạng issue với extractor: {field_name, message, severity}."""
    return {"field_name": field_name, "message": message, "severity": severity}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    text = re.sub(r"[|\[\]]", " ", text)
    return " ".join(text.split()).strip(" .;:")


def _digits(text: str) -> set[str]:
    return {re.sub(r"\D", "", m) for m in re.findall(r"\d[\d.,]*", text or "")} - {""}


def filled(value: Any) -> bool:
    if value in (None, "", [], {}):
        return False
    if isinstance(value, dict):
        return any(filled(v) for v in value.values())
    return True


def get_path(entity: dict, path: str) -> Any:
    group, _, name = path.partition(".")
    return (entity.get(group) or {}).get(name)


def set_path(entity: dict, path: str, value: Any) -> None:
    group, _, name = path.partition(".")
    entity.setdefault(group, {})[name] = value


def source_priority(url: str) -> int:
    host = (urlparse(url).hostname or "").removeprefix("www.")
    if host.endswith(".gov.vn") or host == "gov.vn":
        return 3
    if host.endswith("wikipedia.org") or host.endswith("kland.vn"):
        return 2
    return 1


@dataclass
class Candidate:
    path: str
    value: Any
    url: str
    order: int
    evidence: dict | None
    status: str = "ok"  # ok | unverified | rejected
    reasons: list[str] = field(default_factory=list)
    # Giá trị do extractor TÍNH theo luật ánh xạ: {formula, inputs, assumption} (None = chép từ nguồn).
    derivation: dict | None = None
    from_link_store: bool = False  # document lấy từ kho link (trang đã gán sẵn cho thực thể)
    link_source_type: str | None = None  # loại nguồn của link kho: investor | directory | government | other
    origin: str = "extraction"  # extraction (extractor trích từ trang) | model_claim | inference (lời của model)
    claim: dict | None = None  # lời của model (xem collect_claims)
    claim_level: str | None = None  # mức của lời model sau check_claim
    held: bool = False  # giữ lại, không vào bản ghi (suy luận phạm vi trên trường không "áp dụng chung")

    @property
    def level(self) -> str:
        if self.status == "rejected":
            return "rejected"
        if self.origin != "extraction":
            return self.claim_level or "model_claim"
        if self.status == "unverified":
            return "unverified"
        return "derived" if self.derivation else "evidence"

    @property
    def year(self) -> int:
        return (self.value.get("year") or 0) if isinstance(self.value, dict) else 0

    @property
    def confidence(self) -> float:
        return float((self.evidence or {}).get("confidence") or 0)


def _numeric(value: Any) -> tuple[float | None, str]:
    """(số, đơn vị) từ DataPoint hoặc số trần; None nếu không phải số."""
    if isinstance(value, dict) and "value" in value:
        raw, unit = value.get("value"), str(value.get("unit") or "")
    else:
        raw, unit = value, ""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, unit
    return float(raw), unit


def _significant(digits: str) -> str:
    return digits.strip("0")


def _matches_evidence(number: float, evidence_text: str) -> bool:
    """Chữ số có nghĩa của giá trị có xuất hiện trong evidence không.

    So "chữ số có nghĩa" (bỏ 0 đầu/cuối) để chấp nhận đổi thang hợp lệ: 500 ha ↔ "5 km2",
    1.632784 triệu ↔ "1.632.784", 5994.45 ↔ "5.994,45".
    """
    value_sig = _significant(re.sub(r"\D", "", f"{number:f}"))
    if not value_sig:
        # 0: phải là con số 0 đứng riêng trong evidence (LLM hay điền 0 kèm "không có thông tin" — số bịa)
        return bool(re.search(r"(?<![\d.,])0(?:[.,]0+)?(?![\d.,]*\d)", evidence_text or ""))
    evidence_sigs = {_significant(d) for d in _digits(evidence_text)}
    return any(value_sig in s or (len(s) >= 2 and s in value_sig) for s in evidence_sigs)


# Nhiệt độ hợp lý ở Việt Nam (°C): "thấp nhất" > 25 hoặc "cao nhất" < 20 = đặt nhầm trường (vd "cao kỷ lục 43,4" vào min).
_MIN_TEMPERATURE_CEILING = 25
_MAX_TEMPERATURE_FLOOR = 20


def evidence_in_page(evidence: str, page_text: str) -> bool:
    """Evidence có trong văn bản nguồn: nguyên đoạn, hoặc MỌI đoạn của nó (LLM hay ghép các ô bảng không liền nhau
    bằng " | " hoặc nối bằng "...") đều có trong trang."""
    ev, page = _norm(evidence), _norm(page_text)
    if ev in page:
        return True
    parts = [_norm(p) for p in re.split(r"\s\|\s|\.\.\.+|…", evidence)]
    parts = [p for p in parts if len(p) >= 3]
    return len(parts) >= 2 and all(p in page for p in parts)


_NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")
TABLE_MIN_LINES = 3  # câu trích ít dòng hơn -> không coi là bảng
TABLE_LINE_RATIO = 0.8  # tỷ lệ dòng tối thiểu phải có nguyên văn trong trang


def table_evidence_in_page(evidence: str, page_text: str) -> bool:
    """Câu trích nhiều dòng từ BẢNG (PDF vỡ tiêu đề nhiều dòng: LLM chép lại có bỏ / gộp mảnh tiêu đề — Hà Tĩnh CSG
    Q1/2023, 2026-11-13): coi là có trong trang khi MỌI con số của câu trích có trong trang (so nguyên con số, vd
    "114,15") và >= 80% số dòng (>= 3 dòng) có nguyên văn — từng dòng hoặc mọi ô " | " của dòng."""
    lines = [line for line in (evidence or "").splitlines() if len(_norm(line)) >= 3]
    if len(lines) < TABLE_MIN_LINES:
        return False
    numbers = set(_NUMBER_TOKEN.findall(evidence))
    page_numbers = set(_NUMBER_TOKEN.findall(page_text or ""))
    if len(numbers) < 2 or not numbers <= page_numbers:
        return False
    page = _norm(page_text)

    def seen(line: str) -> bool:
        if _norm(line) in page:
            return True
        cells = [_norm(p) for p in re.split(r"\s\|\s", line) if len(_norm(p)) >= 3]
        return len(cells) >= 2 and all(cell in page for cell in cells)

    return sum(1 for line in lines if seen(line)) >= TABLE_LINE_RATIO * len(lines)


def _check_plausibility(c: Candidate) -> None:
    """Luật giá trị hợp lý, không cần evidence (dùng cho cả ứng viên extractor lẫn lời của model)."""
    name = c.path.split(".")[-1]
    number, unit = _numeric(c.value)
    now = datetime.now(timezone.utc).year

    def reject(reason: str) -> None:
        c.status = "rejected"
        c.reasons.append(reason)

    if number is not None:
        if number < 0 and not name.endswith("_temperature"):  # nhiệt độ được âm (thấp kỷ lục -2 °C)
            reject("value is negative")
        if name == "min_temperature" and number > _MIN_TEMPERATURE_CEILING:
            reject(f"implausible minimum temperature {number:g} (a maximum put in the min field?)")
        if name == "max_temperature" and number < _MAX_TEMPERATURE_FLOOR:
            reject(f"implausible maximum temperature {number:g} (a minimum put in the max field?)")
        # chỉ trường TỶ LỆ mới giới hạn 100% (chỉ số như IIP "105,2%" hợp lệ)
        if "%" in unit and number > 100 and name.endswith("_rate"):
            reject("percentage greater than 100")
    if isinstance(c.value, dict) and c.value.get("year") not in (None, ""):
        year = c.value.get("year")
        if not isinstance(year, int) or not 1900 <= year <= now + 1:
            reject(f"invalid year {year}")
    if name == "founded_year" and number is not None and not 1900 <= number <= now + 1:
        reject(f"implausible founded_year {number:g}")


_FORMULA_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def eval_formula(formula: str) -> float | None:
    """Tính công thức số học đơn giản (+ − × ÷, ngoặc, số thập phân dấu chấm); không phải công thức số học -> None.
    Không dùng eval: chỉ duyệt cây AST với 4 phép toán."""
    text = formula.replace("÷", "/").replace("×", "*").replace("−", "-").replace("–", "-")

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _FORMULA_OPS:
            return _FORMULA_OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError("unsupported expression")

    try:
        return walk(ast.parse(text.strip(), mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None


def check_claim(c: Candidate, kind: str) -> None:
    """Gắn status / claim_level / held cho lời của model (không sửa giá trị).

    model_claim: luôn mức model_claim (không có trang để đối chiếu).
    inference: tiền đề (premises) phải là câu trích NGUYÊN VĂN mà bên tạo lời đã kiểm trong trang mở được
    (`verified: true`); thiếu -> hạ xuống model_claim. Thẩm định ngữ nghĩa "wrong" -> loại; "ok" -> inferred_checked.
    Suy luận số học có formula: code tính lại lệch giá trị > 1% -> loại; khớp + mọi số đầu vào có trong tiền đề
    -> derived. Suy luận phạm vi trên trường không "áp dụng chung" -> held (giữ lại, không vào bản ghi)."""
    claim = c.claim or {}
    c.status = "unverified"  # trạng thái cũ (ok | unverified | rejected) cho bên đọc chưa biết verification_level
    _check_plausibility(c)
    if c.status == "rejected":
        return

    def reject(reason: str) -> None:
        c.status = "rejected"
        c.reasons.append(reason)

    if c.origin == "model_claim":
        c.claim_level = "model_claim"
        c.reasons.append(claim.get("reason") or "source pages could not be checked")
        return

    premises = claim.get("premises") or []
    if not premises or not all(p.get("verified") for p in premises):
        c.claim_level = "model_claim"
        c.reasons.append("premises not verified verbatim in opened pages")
        return
    check = claim.get("semantic_check")
    if check == "wrong":
        reject(f"semantic check rejected the inference ({claim.get('semantic_note') or 'no note'})")
        return
    c.claim_level = "inferred_checked" if check == "ok" else "inferred"
    if check != "ok":
        c.reasons.append("inference not semantically checked" if check is None else "semantic check unclear")
        if claim.get("require_check"):  # lời của agent lớp 3 (đường thông thường không ra): phải được thẩm định ≥ ACCEPT (0,8)
            c.held = True
            c.reasons.append(f"not confirmed by verifier ({claim.get('semantic_note') or 'no verdict'})")
            return

    inference_type = claim.get("inference_type")
    if inference_type == "estimate":
        _check_estimate(c, claim, premises, reject)
        return
    if inference_type == "count":
        _check_count(c, claim, reject)
        return
    if inference_type == "scope" and c.path not in general_scope_fields(kind):
        c.held = True
        c.reasons.append("scope inference (province / national figure) not allowed for this field")
    if inference_type == "arithmetic" and claim.get("formula"):
        number, _ = _numeric(c.value)
        result = eval_formula(str(claim["formula"]))
        if number is None or result is None:
            c.reasons.append("formula could not be recomputed")
            return
        if abs(result - number) > FORMULA_TOLERANCE * max(abs(result), 1e-9):
            reject(f"formula {claim['formula']} = {result:g} does not match value {number:g}")
            return
        quotes = " ".join(p.get("quote") or "" for p in premises)
        inputs = [x for x in claim.get("inputs") or [] if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if inputs and all(_matches_evidence(float(x), quotes) for x in inputs):
            c.claim_level, c.status = "derived", "ok"
            c.reasons.clear()
            c.derivation = {"formula": claim["formula"], "inputs": inputs, "assumption": claim.get("claim")}
        else:
            c.reasons.append("formula inputs not found in premises")


def _check_estimate(c: Candidate, claim: dict, premises: list[dict], reject: Any) -> None:
    """Ước tính: code tính lại `formula` (lệch giá trị THÔ của agent > 1% -> loại); mọi số `inputs` phải có trong tiền đề
    nguyên văn và phải có `assumption` — thiếu -> giữ lại. Mức giữ nguyên inferred / inferred_checked (không derived)."""
    result = eval_formula(str(claim.get("formula") or ""))
    if result is None:
        c.held = True
        c.reasons.append("estimate without a computable formula")
        return
    number = claim.get("raw_value")
    if not isinstance(number, (int, float)) or isinstance(number, bool):
        number, _ = _numeric(c.value)
    if number is not None and abs(result - number) > FORMULA_TOLERANCE * max(abs(result), 1e-9):
        reject(f"estimate formula {claim['formula']} = {result:g} does not match value {number:g}")
        return
    quotes = " ".join(p.get("quote") or "" for p in premises)
    inputs = [x for x in claim.get("inputs") or [] if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if not inputs or not all(_matches_evidence(float(x), quotes) for x in inputs):
        c.held = True
        c.reasons.append("estimate inputs not found in premises")
        return
    if not (claim.get("assumption") or "").strip():
        c.held = True
        c.reasons.append("estimate without stated assumption")
        return
    c.derivation = {"formula": claim["formula"], "inputs": inputs, "assumption": claim.get("assumption"),
                    "kind": "estimate"}


def _check_count(c: Candidate, claim: dict, reject: Any) -> None:
    """Suy luận đếm: số agent đưa (`raw_value`) phải BẰNG số lần `count_marker` xuất hiện trong trang (`count_check`,
    code đếm); 0 / không có -> giữ lại; lệch -> loại. Mức inferred / inferred_checked (giá trị = ít nhất N)."""
    check = claim.get("count_check") or {}
    found, number = check.get("found") or 0, claim.get("raw_value")
    if not found:
        c.held = True
        c.reasons.append(f"count marker '{check.get('marker')}' not found in opened pages")
        return
    if not isinstance(number, (int, float)) or round(number) != found:
        reject(f"agent count {number} != {found} occurrences of '{check.get('marker')}' in {check.get('url')}")
        return
    c.derivation = {"formula": f"đếm '{check['marker']}' = {found}", "inputs": [found], "kind": "count",
                    "assumption": claim.get("assumption")}


def collect_claims(claims: list[dict], kind: str, start_order: int) -> dict[str, list[Candidate]]:
    """Lời của model (tìm nâng cao / tìm web) -> ứng viên. Mỗi lời:
      {path, value (đúng dạng schema), origin: "model_claim" | "inference", answer, cited_urls: [url],
       reason (vì sao không kiểm được, vd "403 Forbidden"),
       — inference: inference_type (arithmetic | scope | combination | qualitative), claim (câu lập luận),
         premises: [{url, quote, verified}], formula + inputs (arithmetic), semantic_check (ok | unclear | wrong | None),
         semantic_note; scope (inference_type scope): {type: parent | child, name} = phạm vi thật của số liệu}
    Xếp sau mọi document của extractor (`start_order`)."""
    by_path: dict[str, list[Candidate]] = {}
    known = set(all_fields(kind))
    for i, claim in enumerate(claims or []):
        path = claim.get("path")
        if path not in known or not filled(claim.get("value")):
            continue
        origin = claim.get("origin") if claim.get("origin") in {"model_claim", "inference"} else "model_claim"
        premises = claim.get("premises") or []
        url = (premises[0].get("url") if premises else None) or next(iter(claim.get("cited_urls") or []), "") or ""
        quotes = " | ".join(p.get("quote") or "" for p in premises if p.get("quote"))
        cand = Candidate(path, claim["value"], url, start_order + i,
                         {"source_text": quotes, "confidence": 0} if quotes else None,
                         origin=origin, claim=claim)
        check_claim(cand, kind)
        by_path.setdefault(path, []).append(cand)
    return by_path


def named_text_fields(kind: str) -> set[str]:
    """Trường dạng `tên : text` (schema v2) — theo shape của extractor /schema."""
    return {f["path"] for g in get_schema(kind).get("groups") or [] for f in g.get("fields") or []
            if f.get("shape") == "named_text"}


def ranking_fields(kind: str) -> set[str]:
    """Trường dạng xếp hạng (shape `ranking` từ /schema): PCI, PAPI, PAR Index, SIPAS, DTI... — công bố mỗi năm 1 lần."""
    return {f["path"] for g in get_schema(kind).get("groups") or [] for f in g.get("fields") or []
            if f.get("shape") == "ranking"}


def _drop_unseen_excerpts(c: Candidate, page_text: str) -> None:
    """`tên : text`: trích đoạn không có trong văn bản trang (evidence_in_page) -> bỏ mục đó (ghi lý do); dữ liệu cũ
    (from_legacy) giữ."""
    kept, dropped = {}, []
    for key, item in c.value.items():
        text = item.get("text") if isinstance(item, dict) else None
        if isinstance(item, dict) and item.get("from_legacy") or (text and evidence_in_page(str(text), page_text)):
            kept[key] = item
        else:
            dropped.append(key)
    if dropped:
        c.reasons.append(f"excerpts not found in source text dropped: {', '.join(dropped)}")
    c.value = kept
    if not kept:
        c.status = "rejected"


def check_candidate(c: Candidate, page_text: str | None, kind: str, image_urls: set[str] | None = None) -> None:
    """Gắn status/reasons cho ứng viên (không sửa giá trị — trừ `tên : text`: bỏ trích đoạn không có trong trang)."""
    if c.path.startswith("maps.") and image_urls is not None:
        # Link bản đồ lấy từ ẢNH của trang (extractor maps.py), không có trong văn bản -> chống bịa link bằng cách đối
        # chiếu với danh sách ảnh tools scraper trả về cho chính trang đó.
        if c.value not in image_urls:
            c.status = "rejected"
            c.reasons.append("map url is not an image of the source page")
        return
    ev_text = (c.evidence or {}).get("source_text") or ""
    name = c.path.split(".")[-1]
    number, _ = _numeric(c.value)

    def reject(reason: str) -> None:
        c.status = "rejected"
        c.reasons.append(reason)

    if number is not None:
        if c.derivation:
            # Giá trị tính ra (vd 110 ÷ 41 năm) không có nguyên văn trong evidence -> đối chiếu SỐ ĐẦU VÀO của công thức.
            inputs = [x for x in c.derivation.get("inputs") or [] if isinstance(x, (int, float))]
            if ev_text and inputs and not any(_matches_evidence(float(x), ev_text) for x in inputs):
                reject(f"inputs of derived value ({c.derivation.get('formula')}) do not match evidence")
        elif ev_text and not _matches_evidence(number, ev_text):
            reject(f"value {number:g} does not match evidence")
    _check_plausibility(c)
    if name == "project_lifetime_years" and not c.derivation and not re.search(r"\d+\s*năm|\d+\s*years?", _norm(ev_text)):
        reject("lifetime is not stated as a duration (must not be computed from dates)")

    if c.status == "rejected":
        return
    if page_text is not None and isinstance(c.value, dict) and c.path in named_text_fields(kind):
        _drop_unseen_excerpts(c, page_text)
        if c.status == "rejected":
            return
    if not c.evidence:
        c.status = "unverified"
        c.reasons.append("no evidence")
    elif page_text is not None and not (evidence_in_page(ev_text, page_text)
                                        or table_evidence_in_page(ev_text, page_text)):
        c.status = "unverified"
        c.reasons.append("evidence not found in source text")


def collect_candidates(records: list[dict], kind: str) -> dict[str, list[Candidate]]:
    """records: [{"url", "entity", "page_text"}] theo thứ tự ưu tiên document."""
    by_path: dict[str, list[Candidate]] = {}
    for order, rec in enumerate(records):
        entity = rec["entity"]
        evidence = {e.get("field_name"): e for e in entity.get("evidence") or []}
        for path in all_fields(kind):
            value = get_path(entity, path)
            if not filled(value):
                continue
            cand = Candidate(path, value, rec["url"], order, evidence.get(path),
                             derivation=(entity.get("derivations") or {}).get(path),
                             from_link_store=bool(rec.get("from_link_store")),
                             link_source_type=rec.get("link_source_type"))
            check_candidate(cand, rec.get("page_text"), kind, rec.get("image_urls"))
            by_path.setdefault(path, []).append(cand)
        if kind == "industrial":
            _check_areas(entity, by_path, order)
    return by_path


def _rank(c: Candidate) -> tuple:
    # Trang chủ đầu tư trong kho link đứng trên mọi nguồn; trang danh bạ trong kho ngang wiki / kland (dưới gov.vn).
    investor = c.from_link_store and c.link_source_type == "investor"
    priority = max(source_priority(c.url), 2) if c.from_link_store else source_priority(c.url)
    return (_LEVEL_TIER.get(c.level, 0), investor, priority, c.year, c.confidence, -c.order)


def _rank_newest_first(c: Candidate) -> tuple:
    """Như `_rank` nhưng năm đứng TRƯỚC loại nguồn — cho trường xếp hạng: bảng xếp hạng năm mới thay hẳn năm cũ, không có
    số "một phần năm" (vd PCI 2024 trên báo tỉnh thắng PCI 2021 trên trang .gov.vn; Hà Tĩnh 2026-11-13). Trường khác GIỮ
    loại nguồn trước năm: năm mới ở đó hay là số 6 / 9 tháng, số ước, số tăng trưởng (mô phỏng trên output: Hưng Yên)."""
    tier, investor, priority, year, confidence, order = _rank(c)
    return (tier, investor, year, priority, confidence, order)


def _usable(cands: list[Candidate]) -> list[Candidate]:
    """Ứng viên được vào bản ghi (bỏ bị loại, lời model chưa kiểm duyệt, suy luận bị giữ lại), tốt nhất trước."""
    return sorted((c for c in cands if c.level in _LEVEL_TIER and not c.held), key=_rank, reverse=True)


def _source_entry(c: Candidate, candidates: int) -> dict[str, Any]:
    entry = {
        "source_url": c.url,
        "status": c.status,
        "verification_level": c.level,
        "evidence": (c.evidence or {}).get("source_text"),
        "candidates": candidates,
        "derivation": c.derivation,
        "from_link_store": c.from_link_store,
        "link_source_type": c.link_source_type,
    }
    if c.reasons:
        entry["level_reasons"] = list(c.reasons)
    if c.claim:
        entry["claim"] = _claim_summary(c)
    return entry


def _claim_summary(c: Candidate) -> dict[str, Any]:
    keys = ("origin", "answer", "inference_type", "claim", "premises", "formula", "inputs", "semantic_check",
            "semantic_note", "cited_urls", "reason", "scope", "reasoning", "confidence", "map_derivation", "assumption",
            "count_check")
    return {k: v for k, v in {**(c.claim or {}), "origin": c.origin}.items() if k in keys and v not in (None, "", [])}


_AREA_FIELDS = ("land_scale.total_area_ha", "land_scale.industrial_area_ha", "land_scale.leased_industrial_area_ha")


def _check_areas(entity: dict, by_path: dict[str, list[Candidate]], order: int) -> None:
    """Luật hợp lý giữa các diện tích CỦA CÙNG 1 bản ghi (KCN): < 1 ha -> loại (thường là diện tích xưởng / lô
    trong tin rao); đã cho thuê > đất công nghiệp (hoặc tổng); đất công nghiệp > tổng -> loại trường lớn hơn."""
    def value(path: str) -> float | None:
        v = get_path(entity, path)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def reject(path: str, reason: str) -> None:
        for c in by_path.get(path, []):
            if c.order == order and c.status != "rejected":
                c.status = "rejected"
                c.reasons.append(reason)

    total, industrial, hired = (value(p) for p in _AREA_FIELDS)
    for path, area in zip(_AREA_FIELDS, (total, industrial, hired)):
        if area is not None and area < 1:
            reject(path, f"zone area {area:g} ha is implausibly small (listing / factory size?)")
    if industrial and total and industrial > total * 1.01:
        reject("land_scale.industrial_area_ha", f"industrial area {industrial:g} ha exceeds total area {total:g} ha")
    base = industrial if industrial and industrial >= 1 else total
    if hired and base and base >= 1 and hired > base * 1.01:
        reject("land_scale.leased_industrial_area_ha", f"leased area {hired:g} ha exceeds zone area {base:g} ha")


def _cross_check_areas(merged: dict, candidates: dict[str, list[Candidate]], sources: dict, warnings: list) -> None:
    """Sau khi gộp (các diện tích có thể đến từ trang KHÁC nhau): đất công nghiệp > tổng diện tích, hoặc đã cho thuê >
    đất công nghiệp (hoặc tổng nếu thiếu) -> thử ứng viên kế tiếp hợp lý; không có thì bỏ trường + cảnh báo."""
    def current(path: str) -> float | None:
        v = get_path(merged, path)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    def enforce(path: str, limit: float | None, limit_name: str) -> None:
        value = current(path)
        if value is None or limit is None or value <= limit * 1.01:
            return
        usable = _usable(candidates.get(path, []))
        for c in usable:
            if isinstance(c.value, (int, float)) and c.value <= limit * 1.01:
                set_path(merged, path, c.value)
                old = sources.get(path, {})
                sources[path] = {**_source_entry(c, old.get("candidates", len(usable))),
                                 **({"conflict": True} if old.get("conflict") else {})}
                warnings.append(issue(path, f"value {value:g} ha exceeds {limit_name} {limit:g} ha; "
                                            f"used {c.value:g} ha from {c.url}", "WARNING"))
                return
        group, _, name = path.partition(".")
        merged.get(group, {}).pop(name, None)
        sources.pop(path, None)
        warnings.append(issue(path, f"value {value:g} ha exceeds {limit_name} {limit:g} ha; field dropped", "WARNING"))

    enforce("land_scale.industrial_area_ha", current("land_scale.total_area_ha"), "total area")
    base = current("land_scale.industrial_area_ha")
    enforce("land_scale.leased_industrial_area_ha", base if base is not None else current("land_scale.total_area_ha"),
            "industrial area" if base is not None else "total area")


def _union_list(cands: list[Candidate]) -> list:
    seen, out = set(), []
    for c in cands:
        for item in c.value:
            key = (item.get("name") or item.get("road_type") or json.dumps(item, sort_keys=True)) if isinstance(item, dict) else str(item)
            key = _norm(str(key))
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


# Trường dict "danh mục" (tên -> số | chữ): HỢP mục của mọi nguồn dùng được, nguồn tốt nhất thắng khi trùng khóa
# (2026-10-24: tiện ích / dịch vụ nhận chữ -> mỗi nguồn 1 phần danh mục; lấy 1 nguồn làm mất mục của nguồn khác).
# Schema v2: mọi trường `tên : text` (named_text_fields) cũng hợp theo khóa (năm mới hơn thắng, _union_named_text).
UNION_DICT_FIELDS = {"social_infrastructure.facilities", "support_services.services"}
NAMED_TEXT_MAX_KEYS = 10

# Danh sách CHỌN 1 nguồn (không hợp các nguồn): dòng giá T13 / T14 (người dùng chốt 2026-10-28) + giá giữ đơn vị gốc
# KCN (K1 / K2 — các mức giá của 1 trang đi cùng nhau, hợp nhiều trang dễ lẫn kỳ / phân khu).
PICK_LIST_FIELDS = {
    "business_premises_cost.business_premises_cost", "housing_cost.housing_price",
    "rental_and_infrastructure_fees.serviced_land_rent", "rental_and_infrastructure_fees.state_land_rent",
    "rental_and_infrastructure_fees.infrastructure_usage_fee",
}
LISTING_FIELDS = {"business_premises_cost.business_premises_cost", "housing_cost.housing_price"}


def _union_dict(cands: list[Candidate]) -> dict:
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for c in cands:  # đã xếp tốt -> kém
        for key, item in c.value.items():
            norm = _norm(str(key))
            if norm not in seen:
                seen.add(norm)
                out[key] = item
    return out


def _union_named_text(cands: list[Candidate]) -> dict:
    """`tên : text`: hợp theo khóa (so trùng sau chuẩn hóa hoa thường / dấu cách); trùng khóa -> `year` mới hơn thắng,
    cùng năm / không năm -> nguồn tốt hơn (cands đã xếp tốt -> kém) — phương án a, 2026-10-30. Mỗi mục gắn source_url;
    tối đa NAMED_TEXT_MAX_KEYS khóa (giữ khóa của nguồn tốt hơn trước)."""
    chosen: dict[str, tuple[str, dict, int]] = {}  # norm -> (khóa, mục, thứ tự xuất hiện)
    for c in cands:
        for key, item in c.value.items():
            if not isinstance(item, dict):
                continue
            entry = {k: v for k, v in {**item, "source_url": item.get("source_url") or c.url or None}.items()
                     if v not in (None, "")}
            norm = _norm(str(key))
            old = chosen.get(norm)
            if old is None:
                chosen[norm] = (key, entry, len(chosen))
            elif (entry.get("year") or 0) > (old[1].get("year") or 0):
                chosen[norm] = (old[0], entry, old[2])
    ordered = sorted(chosen.values(), key=lambda x: x[2])[:NAMED_TEXT_MAX_KEYS]
    return {key: entry for key, entry, _ in ordered}


def _is_listing(c: Candidate) -> bool:
    """Danh sách dòng giá chỉ gồm tin rao (1 căn / 1 mặt bằng đang rao) -> xếp dưới nguồn giá trung bình / chính thức."""
    rows = c.value if isinstance(c.value, list) else []
    return bool(rows) and all("tin rao" in str((r or {}).get("note") or "").casefold() for r in rows if isinstance(r, dict))


def _apply_static_values(kind: str, merged: dict, sources: dict, raw_values: dict[str, list[dict]]) -> None:
    """Điền sẵn (extractor config/static_values.yaml, qua /schema): trường TRỐNG sau gộp -> giá trị cố định, mức `static`,
    phạm vi `national`. `when_raw`: chỉ điền khi raw_values của trường khớp (vd nguồn chỉ ghi "theo biểu giá EVN")."""
    for path, spec in (get_schema(kind).get("static_values") or {}).items():
        if path in sources or filled(get_path(merged, path)):
            continue
        if spec.get("when_raw"):
            pattern = re.compile(spec["when_raw"], re.I)
            texts = [json.dumps(e.get("value"), ensure_ascii=False) for key, entries in raw_values.items()
                     if key == path or key.startswith(path + ".") for e in entries]
            if not any(pattern.search(t) for t in texts):
                continue
        set_path(merged, path, spec["value"])
        sources[path] = {
            "source_url": None, "status": "static", "verification_level": "static", "scope": "national",
            "evidence": None, "candidates": 0, "static_source": spec.get("source"), "checked": spec.get("checked"),
            "derivation": {"formula": f"điền sẵn: {spec.get('source')}", "inputs": [],
                           "assumption": "giá trị cố định toàn quốc, chỉ điền khi nguồn không có",
                           "items": spec.get("derivations") or {}},
        }


def merge_records(
    records: list[dict], kind: str, target_name: str, claims: list[dict] | None = None
) -> dict[str, Any]:
    """Gộp các bản ghi thành 1. Trả về merged_entity, field_sources, issues, coverage.

    `claims`: lời của model (xem collect_claims) — đi qua cùng bước chọn với ứng viên extractor theo mức tin cậy."""
    candidates = collect_candidates(records, kind)
    for path, extra in collect_claims(claims or [], kind, len(records)).items():
        candidates.setdefault(path, []).extend(extra)
    merged: dict[str, Any] = {"province": target_name} if kind == "province" else {
        "identification": {"name": target_name}
    }
    sources: dict[str, Any] = {}
    held: dict[str, list[dict[str, Any]]] = {}
    errors: list[dict] = []
    warnings: list[dict] = []

    for path, cands in candidates.items():
        for c in cands:
            if c.status == "rejected":
                warnings.append(issue(path, f"discarded value from {c.url}: {'; '.join(c.reasons)}", "WARNING"))
                if c.claim:  # lời model bị loại (thẩm định "wrong", công thức lệch...): vẫn hiện ở held_values (2026-10-24)
                    held.setdefault(path, []).append({
                        "value": c.value, "verification_level": "rejected", "reasons": list(c.reasons),
                        "source_url": c.url or None, "claim": _claim_summary(c),
                    })
            elif c.level == "model_claim" or c.held:
                held.setdefault(path, []).append({
                    "value": c.value, "verification_level": c.level, "reasons": list(c.reasons),
                    "source_url": c.url or None, **({"claim": _claim_summary(c)} if c.claim else {}),
                })
        usable = _usable(cands)
        if not usable:
            continue
        if path in ranking_fields(kind):  # xếp hạng: năm mới hơn thắng trước loại nguồn (_rank_newest_first)
            usable.sort(key=_rank_newest_first, reverse=True)
        if path in LISTING_FIELDS:  # cùng tầng tin cậy: nguồn chỉ có tin rao xếp dưới (sort ổn định giữ thứ tự _rank)
            usable.sort(key=lambda c: (-_LEVEL_TIER.get(c.level, 0), _is_listing(c)))
        best = usable[0]
        if isinstance(best.value, list) and path in PICK_LIST_FIELDS:
            value = best.value
        elif isinstance(best.value, list):
            value = _union_list([c for c in usable if isinstance(c.value, list)])
        elif isinstance(best.value, dict) and path in named_text_fields(kind):
            value = _union_named_text([c for c in usable if isinstance(c.value, dict)])
        elif isinstance(best.value, dict) and path in UNION_DICT_FIELDS:
            value = _union_dict([c for c in usable if isinstance(c.value, dict)])
        else:
            value = best.value
        set_path(merged, path, value)
        sources[path] = _source_entry(best, len(usable))
        if best.level not in {"evidence", "derived"}:
            warnings.append(issue(path, f"value could not be verified by evidence (level {best.level}: "
                                        f"{'; '.join(best.reasons)})", "WARNING"))
        # Extractor đã quy về đơn vị chuẩn của trường; chỉ so các giá trị CÙNG đơn vị (đơn vị gốc không quy
        # đổi được, vd USD vs VND, không bị coi là mâu thuẫn).
        by_unit: dict[str, list[tuple[Candidate, float]]] = {}
        for c in usable:
            n, u = _numeric(c.value)
            if n is not None:
                by_unit.setdefault(u.casefold().strip(), []).append((c, n))
        numbers = max(by_unit.values(), key=len, default=[])
        if len(numbers) >= 2:
            lo, hi = min(v for _, v in numbers), max(v for _, v in numbers)
            if hi > 0 and (hi - lo) / hi > CONFLICT_TOLERANCE:
                detail = ", ".join(f"{v:g} ({c.url})" for c, v in numbers)
                warnings.append(issue(path, f"conflicting values across sources: {detail}", "WARNING"))
                sources[path]["conflict"] = True

    if kind == "industrial":
        _cross_check_areas(merged, candidates, sources, warnings)

    if not records:
        errors.append(issue(None, "no extracted record for the target entity", "ERROR"))

    total = sum(len(fields) for fields in pass_fields(kind).values())
    counted = {f for fields in pass_fields(kind).values() for f in fields}
    # Giá trị extractor không đưa được về kiểu/đơn vị của trường: giữ hết, kèm nguồn (không gộp, không loại).
    raw_values: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        for path, value in (rec["entity"].get("raw_values") or {}).items():
            raw_values.setdefault(path, []).append({"value": value, "source_url": rec["url"]})
    _apply_static_values(kind, merged, sources, raw_values)  # cả khi không trang nào trích được (giá trị toàn quốc)
    coverage = {
        p: {"filled": sum(1 for f in fields if f in sources), "total": len(fields)}
        for p, fields in pass_fields(kind).items()
    }
    got = sum(v["filled"] for v in coverage.values())
    by_level = {level: 0 for level in VERIFICATION_LEVELS if level in _LEVEL_TIER or level == "static"}
    for path, source in sources.items():
        if path in counted:
            by_level[source["verification_level"]] += 1
    if raw_values:
        merged["raw_values"] = raw_values
    # Lời model chưa kiểm duyệt / suy luận bị giữ lại: không mất, nhưng không thuộc bản ghi (không tính độ bao phủ).
    if held:
        merged["held_values"] = held

    return {
        "merged_entity": merged,
        "field_sources": sources,
        "validation": {"is_valid": not errors, "errors": errors, "warnings": warnings},
        "coverage": {"filled": got, "total": total, "ratio": round(got / total, 3) if total else 0,
                     "by_pass": coverage, "by_level": by_level,
                     "held": sum(1 for path in held if path in counted and path not in sources)},
        "valid_fields_by_url": valid_fields_by_url(candidates, counted),
    }


def valid_fields_by_url(candidates: dict[str, list[Candidate]], counted: set[str]) -> dict[str, list[str]]:
    """url -> trường schema mà trang trích được giá trị QUA KIỂM TRA (evidence / derived), kể cả khi giá trị thua nguồn
    khác lúc gộp — "giá trị nguồn" (agent/source_value.py). Lời model (lớp 3) không tính: không phải trang tự có."""
    by_url: dict[str, set[str]] = {}
    for path, cands in candidates.items():
        if path not in counted:
            continue
        for c in cands:
            if c.origin == "extraction" and c.level in {"evidence", "derived"} and not c.held and c.url:
                by_url.setdefault(c.url, set()).add(path)
    return {url: sorted(paths) for url, paths in by_url.items()}


def apply_english_name(merged: dict[str, Any], kind: str, aliases: list[str]) -> None:
    """KCN: `identification.name_en` = alias đầu ("Yen Phong 1 Industrial Park") khi nguồn không ghi tên tiếng Anh.

    Giá trị SINH theo quy tắc (không trích từ nguồn) -> field_sources ghi status "generated" + công thức.
    Tỉnh: schema không có trường tên tiếng Anh -> không làm gì.
    """
    if kind != "industrial" or not aliases:
        return
    ident = merged["merged_entity"].setdefault("identification", {})
    if ident.get("name_en"):
        return
    ident["name_en"] = aliases[0]
    merged["field_sources"]["identification.name_en"] = {
        "source_url": None, "status": "generated", "verification_level": "derived", "evidence": None, "candidates": 0,
        "derivation": {"formula": "alias: tên bỏ dấu + loại khu dịch tiếng Anh", "inputs": [], "assumption": None},
    }


def missing_passes(merged_entity: dict, kind: str, key_fields: dict[str, list[str]]) -> dict[str, list[str]]:
    """pass -> các trường then chốt còn thiếu (chỉ các pass có thiếu)."""
    out = {}
    for pass_name, fields in key_fields.items():
        missing = [f for f in fields if not filled(get_path(merged_entity, f))]
        if missing:
            out[pass_name] = missing
    return out
