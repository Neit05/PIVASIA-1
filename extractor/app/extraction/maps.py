"""Bản đồ quy hoạch KCN (maps.map_url_500 / 2000 / 10000) từ ẢNH của trang — không lấy từ văn bản.

Thiết kế + số đo: experiments/2026-10-10_map-candidates (bước 1–2 lọc rẻ, bước 3 đọc ảnh).
1. Tải ảnh ứng viên (tools đã giữ ảnh trong vùng nội dung chính): host công khai, image/*, <= 10 MB; bỏ < 15 KB
   hoặc cạnh ngắn < 400 px; tải tối đa MAX_DOWNLOADS ảnh đầu.
2. Lọc "đồ họa" (0 USD): bản vẽ ít màu, nhiều vùng phẳng — top10 >= 0,7 hoặc flat >= 0,8 — hoặc chữ đi kèm có từ
   khóa bản đồ. Giữ tối đa `max_images` ảnh, điểm đồ họa cao trước.
3. Đọc ảnh detail=low (~0,0005 USD/ảnh; các ảnh song song): loại ảnh + tên khu ghi trên ảnh. Câu hỏi KHÔNG chứa tên KCN đích (mô hình
   hay chép lại tên trong câu hỏi) — code tự so tên với tên đích / alias.
4. Mặt bằng tốt nhất -> đọc lại detail=high (~0,0037 USD/ảnh) CHỈ để đọc tỷ lệ in trên ảnh (low bịa tỷ lệ).
5. Tỷ lệ 1/500 | 1/2000 | 1/10000 -> trường tương ứng; không ghi tỷ lệ -> map_url_2000 + derivation (giả định mặc
   định, người dùng chốt 2026-10-10); tỷ lệ khác -> raw_values (không mất link).
"""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import logging
import re
import socket
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
from PIL import Image

from app.extraction.entity_detector import core_name, fold

log = logging.getLogger(__name__)

SCALE_FIELDS = {"500": "maps.map_url_500", "2000": "maps.map_url_2000", "10000": "maps.map_url_10000"}
DEFAULT_SCALE = "2000"
DEFAULT_ASSUMPTION = "Ảnh không ghi tỷ lệ -> mặc định 1/2000 (KCN thường được phê duyệt quy hoạch tỷ lệ 1/2000)"
MIN_BYTES, MAX_BYTES, MIN_SIDE = 15_000, 10_000_000, 400
TOP10_MIN, FLAT_MIN = 0.7, 0.8
MAX_DOWNLOADS = 24  # mặt bằng có thể nằm sau (szl: ảnh thứ 21, kland: thứ 13)
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"

TEXT_SIGNAL = re.compile(
    r"quy\s*ho[aạ]ch|quy-hoach|m[aặ]t\s*b[aằ]ng|mat-bang|master\s*-?plan|masterplan|layout|site\s*-?plan|"
    r"b[aả]n\s*đ[oồ]|ban-do|\bmap\b|ph[aâ]n\s*khu",
    re.IGNORECASE,
)
SCALE_TEXT = re.compile(r"(?<![\d/])1\s*[/:]\s*(\d+(?:[.,\s]\d{3})*)(?!\d)")
# Từ chung trong tên khu ghi trên ảnh (không phân biệt khu này với khu khác).
_GENERIC = re.compile(
    r"\b(?:khu|cong|nghiep|kcn|ccn|ip|industrial|park|zone|estate|phase|giai|doan|mo|rong|expansion|"
    r"master|plan|map|so|do|ban|mat|bang|quy|hoach|tong|the|tinh|province)\b"
)

CLASSIFY_PROMPT = """You classify ONE image taken from a web page about a Vietnamese industrial park. Return JSON only:
{"kind": "site_plan" | "location_map" | "render" | "photo" | "other", "zone_name_on_image": string | null}
- site_plan: a 2D planning drawing / master plan / layout OF A PARK (plots, internal roads, land-use colours, legend),
  including official zoning drawings ("quy hoạch phân khu / chi tiết").
- location_map: a regional map showing where a park is relative to cities, ports, airports, highways.
- render: a 3D perspective / bird's-eye illustration.  photo: a real photograph (even with labels drawn on it).
- other: logo, banner, brochure page, infographic, icon, anything else.
zone_name_on_image: the park name WRITTEN on the image, copied exactly as written; null if no name is written."""

SCALE_PROMPT = """This image is a planning drawing of an industrial park. Return JSON only:
{"scale": string | null, "zone_name_on_image": string | null}
scale: the map scale PRINTED on the drawing (e.g. "TỶ LỆ 1/2000", "Scale 1:500", in the title block or legend), copied
as written; null if no scale is printed. Never infer a scale from the drawing size or content.
zone_name_on_image: the park name WRITTEN on the drawing, copied exactly; null if none."""


@dataclass
class MapImage:
    url: str
    alt: str = ""
    filename: str = ""
    caption: str = ""
    heading: str = ""
    data: bytes = b""
    width: int = 0
    height: int = 0
    top10: float = 0.0
    flat: float = 0.0

    @property
    def text(self) -> str:
        return " ".join(filter(None, [self.alt, self.filename, self.caption]))

    @property
    def text_signal(self) -> bool:
        return bool(TEXT_SIGNAL.search(self.text))

    @property
    def graphic(self) -> bool:
        return self.top10 >= TOP10_MIN or self.flat >= FLAT_MIN


@dataclass
class MapFindings:
    values: dict[str, str] = field(default_factory=dict)
    derivations: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_values: dict[str, Any] = field(default_factory=dict)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    errors: list[str] = field(default_factory=list)
    checked: list[dict[str, Any]] = field(default_factory=list)  # nhật ký từng ảnh (gỡ lỗi / output)


# ---------------------------------------------------------------- tải + lọc rẻ
def is_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.casefold()
    if host == "localhost" or host.endswith((".local", ".test", ".internal")):
        return False
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    return all(ipaddress.ip_address(info[4][0]).is_global for info in infos)


def graphic_metrics(data: bytes) -> tuple[int, int, float, float]:
    """(width, height, top10, flat): tỷ lệ điểm ảnh thuộc 10 màu phổ biến nhất / trùng màu điểm bên phải
    (ảnh thu về <= 200 px, 16 mức mỗi kênh). Bản vẽ ~0,85–0,95; ảnh chụp ~0,15–0,55."""
    image = Image.open(io.BytesIO(data))
    width, height = image.size
    image = image.convert("RGB")
    image.thumbnail((200, 200))
    data = image.get_flattened_data() if hasattr(image, "get_flattened_data") else image.getdata()
    pixels = [(r >> 4, g >> 4, b >> 4) for r, g, b in data]
    n = len(pixels) or 1
    row = image.size[0]
    top10 = sum(count for _, count in Counter(pixels).most_common(10)) / n
    flat = sum(1 for i in range(n - 1) if (i + 1) % row and pixels[i] == pixels[i + 1]) / n
    return width, height, round(top10, 3), round(flat, 3)


def download(client: httpx.Client, url: str, referer: str | None) -> bytes | None:
    if not is_public_url(url):
        return None
    try:
        with client.stream("GET", url, headers={"Referer": referer} if referer else None) as response:
            if response.status_code != 200 or not response.headers.get("content-type", "").startswith("image/"):
                return None
            chunks, size = [], 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > MAX_BYTES:
                    return None
                chunks.append(chunk)
            return b"".join(chunks)
    except httpx.HTTPError:
        return None


def select_candidates(images: list[dict[str, Any]], page_url: str | None, max_images: int,
                      fetch: Callable[[str, str | None], bytes | None] | None = None) -> list[MapImage]:
    """Tải tối đa MAX_DOWNLOADS ảnh, giữ ảnh đủ lớn và (đồ họa | có tín hiệu chữ); điểm đồ họa cao trước."""
    items = [MapImage(**{k: (img.get(k) or "") for k in ("url", "alt", "filename", "caption", "heading")})
             for img in images[:MAX_DOWNLOADS] if img.get("url")]
    if fetch is None:
        client = httpx.Client(headers={"User-Agent": UA}, follow_redirects=True, timeout=15.0, verify=False)
        fetch = lambda url, referer: download(client, url, referer)  # noqa: E731
    with ThreadPoolExecutor(max_workers=6) as pool:
        datas = list(pool.map(lambda item: fetch(item.url, page_url), items))
    kept = []
    for item, data in zip(items, datas):
        if not data or len(data) < MIN_BYTES:
            continue
        try:
            item.width, item.height, item.top10, item.flat = graphic_metrics(data)
        except Exception:  # noqa: BLE001 - định dạng ảnh lạ / hỏng
            continue
        if min(item.width, item.height) < MIN_SIDE or not (item.graphic or item.text_signal):
            continue
        item.data = data
        kept.append(item)
    kept.sort(key=lambda m: (m.graphic, m.top10 + m.flat), reverse=True)
    return kept[:max_images]


# ---------------------------------------------------------------- tên + tỷ lệ
def _zone_core(text: str) -> str:
    text = re.sub(r"\d+(?:[.,]\d+)?\s*(?:ha|m2|m)\b", " ", fold(text))
    return " ".join(_GENERIC.sub(" ", text).split())


def zone_matches(name_on_image: str | None, target: str, aliases: list[str] | None = None) -> bool | None:
    """True: tên trên ảnh là KCN đích; False: rõ là khu khác; None: không có tên / không chắc.

    So theo TỪ PHÂN BIỆT (đã bỏ dấu, bỏ từ chung "KCN / IP / industrial park / 168 ha"); từ gần giống (≥ 0,86 — "Thạnh" ≠ "Thuận", lỗi đọc
    chữ) coi là trùng. Mọi từ của tên đích có trên ảnh -> True; mọi từ trên ảnh nằm trong tên đích (ảnh ghi thiếu, vd
    "Yên Phong" với đích "Yên Phong 2C") -> None; còn lại (vd "Phú Hà" với đích "Phù Ninh") -> False."""
    seen = _zone_core(name_on_image or "").split()
    if not seen:
        return None

    def present(word: str, words: list[str]) -> bool:
        return any(word == w or SequenceMatcher(None, word, w).ratio() >= 0.86 for w in words)

    partial = False
    for name in [target, *(aliases or [])]:
        core = _zone_core(core_name(name)).split()
        if not core:
            continue
        if all(present(w, seen) for w in core):
            return True
        if all(present(w, core) for w in seen):
            partial = True
    return None if partial else False


def parse_scale(text: str | None) -> str | None:
    """'TỶ LỆ : 1/2000' -> '2000'; '1:10.000' -> '10000'; không có -> None."""
    match = SCALE_TEXT.search(text or "")
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    return digits.lstrip("0") or None


# ---------------------------------------------------------------- đọc ảnh
class VisionClient:
    """Gọi OpenAI chat.completions với 1 ảnh; trả (json, input_tokens, output_tokens)."""

    def __init__(self, api_key: str, model: str, reasoning_effort: str = ""):
        from openai import OpenAI

        from .llm_extractor import sampling_kwargs

        self.client = OpenAI(api_key=api_key)
        self.model = model
        # chat.completions: model suy luận nhận `reasoning_effort` thay cho `reasoning`; temperature như Responses API.
        sampling = sampling_kwargs(model, reasoning_effort or None)
        effort = sampling.pop("reasoning", {}).get("effort")
        self.sampling = {**sampling, **({"reasoning_effort": effort} if effort else {})}

    def ask(self, prompt: str, image: MapImage, detail: str) -> tuple[dict[str, Any], int, int]:
        picture = Image.open(io.BytesIO(image.data)).convert("RGB")
        picture.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=88)
        b64 = base64.b64encode(buffer.getvalue()).decode()
        response = self.client.chat.completions.create(
            model=self.model, **self.sampling, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": detail}},
            ]}],
        )
        usage = response.usage
        return json.loads(response.choices[0].message.content or "{}"), usage.prompt_tokens, usage.completion_tokens


def find_maps(images: list[dict[str, Any]], page_url: str, target: str, aliases: list[str] | None,
              vision: VisionClient, *, max_images: int = 4, read_scale: bool = True,
              fetch: Callable[[str, str | None], bytes | None] | None = None) -> MapFindings:
    found = MapFindings()
    candidates = select_candidates(images, page_url, max_images, fetch)

    def call(prompt: str, image: MapImage, detail: str) -> tuple[tuple | None, str | None]:
        """Gọi vision (chạy được trong luồng phụ: không ghi gì vào `found`)."""
        try:
            return vision.ask(prompt, image, detail), None
        except Exception as exc:  # noqa: BLE001 - lỗi 1 ảnh không chặn document
            return None, f"map vision ({detail}) failed for {image.url}: {type(exc).__name__}"

    def record(outcome: tuple[tuple | None, str | None]) -> dict[str, Any] | None:
        """Cộng token / lỗi vào `found` (chỉ ở luồng chính)."""
        answer, error = outcome
        if error:
            found.errors.append(error)
            return None
        answer, tok_in, tok_out = answer
        found.input_tokens += tok_in
        found.output_tokens += tok_out
        found.calls += 1
        return answer

    def ask(prompt: str, image: MapImage, detail: str) -> dict[str, Any] | None:
        return record(call(prompt, image, detail))

    # Đọc low mọi ứng viên SONG SONG (độc lập nhau); kết quả xử lý theo đúng thứ tự ứng viên.
    lows = []
    if candidates:
        with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            lows = list(pool.map(lambda image: call(CLASSIFY_PROMPT, image, "low"), candidates))
    plans: list[tuple[MapImage, bool | None]] = []
    for image, low in zip(candidates, lows):
        answer = record(low) or {}
        match = zone_matches(answer.get("zone_name_on_image"), target, aliases)
        found.checked.append({"url": image.url, "kind": answer.get("kind"), "zone_name": answer.get("zone_name_on_image"),
                              "is_target": match, "top10": image.top10, "flat": image.flat})
        if answer.get("kind") == "site_plan" and match is not False:
            plans.append((image, match))
    # Ảnh ghi đúng tên KCN đích trước, rồi ảnh lớn hơn (rõ chữ hơn).
    plans.sort(key=lambda p: (p[1] is True, p[0].width * p[0].height), reverse=True)

    for image, match in plans[:2]:
        scale_text = None
        if read_scale:
            answer = ask(SCALE_PROMPT, image, "high")
            if answer is not None:
                if zone_matches(answer.get("zone_name_on_image"), target, aliases) is False:
                    found.checked.append({"url": image.url, "dropped": "other zone on high-detail read",
                                          "zone_name": answer.get("zone_name_on_image")})
                    continue  # đọc rõ hơn thấy là khu khác -> thử mặt bằng kế tiếp
                scale_text = answer.get("scale")
        scale = parse_scale(scale_text)
        label = image.caption or image.alt or image.heading or image.filename or "image"
        source_text = f"[ảnh bản đồ] {label}" + (f" | tỷ lệ in trên ảnh: {scale_text}" if scale_text else "")
        evidence = {"value": image.url, "source_text": source_text[:500], "confidence": 0.85 if match else 0.7}
        if scale in SCALE_FIELDS:
            path = SCALE_FIELDS[scale]
        elif scale is None:
            path = SCALE_FIELDS[DEFAULT_SCALE]
            found.derivations[path] = {"formula": "default scale 1/2000", "inputs": [], "assumption": DEFAULT_ASSUMPTION}
        else:  # tỷ lệ khác (1/1000, 1/5000...) — không có trường -> giữ link ở raw_values
            found.raw_values[SCALE_FIELDS[DEFAULT_SCALE]] = {"value": image.url, "reason": f"unsupported map scale 1/{scale}"}
            break
        found.values[path] = image.url
        found.evidence.append({"field_name": path, **evidence})
        break
    return found
