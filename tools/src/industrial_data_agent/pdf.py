"""Đọc PDF có lớp chữ (pdfplumber, chế độ GIỮ BỐ CỤC) -> văn bản giống lớp 1.

Chế độ layout xếp chữ theo tọa độ trang -> ô cùng hàng của bảng nằm trên cùng 1 dòng (khảo sát 2026-10-23, pitchbook BW
VSIP Hải Phòng: "Hai Phong Port | 1,800,000 | 600,000"; chế độ thường tách nhãn khỏi số). Dãy ≥ 3 khoảng trắng (khoảng
cách giữa cột) -> " | " như bảng HTML của lớp 1, 2 khoảng trắng -> 1; bỏ dòng trống; mỗi trang mở đầu bằng "## Trang N".
Hạn chế còn lại: trang 2 cột -> 2 cột chung 1 dòng (ngăn bởi " | "); tiêu đề cột bảng có thể lệch 1 dòng so với số;
PDF scan (không có lớp chữ) -> văn bản gần rỗng (scraper trả lỗi -> Tavily extract dự phòng); chữ xoay có thể thiếu.
Ký tự cách CHỒNG lên chữ số (lỗi file: báo cáo SCOLI 2023 của TCTK in "9 0.08" cho 90,08 — 51 chỗ) bị bỏ trước khi lấy
văn bản (2026-10-31, `_digit_split_spaces`); chỉ khi nằm giữa 2 chữ số / chữ số với "." "," — không đụng dấu cách giữa chữ.
"""
from __future__ import annotations

import bisect
import io
import re

MAX_PDF_BYTES = 20_000_000
MAX_PDF_PAGES = 80
MIN_PDF_TEXT_CHARS = 200  # ít hơn -> coi như PDF scan (= fallback.MIN_TEXT_CHARS)
_COLUMN_GAP = re.compile(r" {3,}")


_NUMERIC = set("0123456789")
_NUMERIC_JOIN = _NUMERIC | {".", ","}


def _digit_split_spaces(chars: list[dict]) -> set[int]:
    """Chỉ số (trong `chars`) của ký tự cách GIẢ chen vào 1 con số (2026-10-31: SCOLI 2023 "9 0.08" = 90,08; văn bản Sở
    Xây dựng Hậu Giang gõ số đè dãy dấu cách "1 5 1" = 151). Điều kiện, tất cả theo HÌNH HỌC cùng dòng:
      1. dấu cách chồng > 50% bề rộng lên 1 chữ số (dấu cách giữa các từ nằm ở khoảng trống, không chồng chữ);
      2. 2 chữ kề vị trí dấu cách (theo tâm chữ) là chữ số / "." "," — hoặc giữa chúng đã có khoảng trống rộng (chế độ giữ
         bố cục tự chèn khoảng trắng theo vị trí, bỏ dấu cách thừa không làm dính). Chữ cái sát chữ số ("ngày|26") -> giữ.
    """
    lines: dict[int, list[dict]] = {}
    for c in chars:
        if c["text"].strip():
            lines.setdefault(round(c["top"]), []).append(c)
    for glyphs in lines.values():
        glyphs.sort(key=lambda g: (g["x0"] + g["x1"]) / 2)
    centers = {key: [(g["x0"] + g["x1"]) / 2 for g in glyphs] for key, glyphs in lines.items()}
    drop: set[int] = set()
    for i, c in enumerate(chars):
        if c["text"] != " ":
            continue
        width = max(c["x1"] - c["x0"], 0.01)
        mid = (c["x0"] + c["x1"]) / 2
        key = next((k for k in (round(c["top"]), round(c["top"]) - 1, round(c["top"]) + 1) if k in lines), None)
        if key is None:
            continue
        glyphs = lines[key]
        if not any(g["text"] in _NUMERIC and min(c["x1"], g["x1"]) - max(c["x0"], g["x0"]) > 0.5 * width
                   for g in glyphs if g["x0"] < c["x1"] and g["x1"] > c["x0"]):
            continue
        k = bisect.bisect_left(centers[key], mid)
        left = glyphs[k - 1] if k > 0 else None
        right = glyphs[k] if k < len(glyphs) else None
        size = float(c.get("size") or width * 3)
        wide_gap = left is None or right is None or right["x0"] - left["x1"] >= 0.5 * size
        if wide_gap or (left["text"] in _NUMERIC_JOIN and right["text"] in _NUMERIC_JOIN):
            drop.add(i)
    return drop


def _without_digit_split_spaces(page):
    chars = page.chars
    drop = {id(chars[i]) for i in _digit_split_spaces(chars)}
    return page.filter(lambda obj: id(obj) not in drop) if drop else page


def is_pdf(content_type: str, content: bytes) -> bool:
    return content_type == "application/pdf" or content[:5] == b"%PDF-"


def pdf_to_text(content: bytes, max_chars: int, fix_digit_spaces: bool = True) -> tuple[str, str | None, int]:
    """(văn bản, tiêu đề trong metadata, số trang của file). Đọc tối đa MAX_PDF_PAGES trang đầu, cắt ở max_chars."""
    import pdfplumber  # nhập muộn: chỉ cần khi gặp PDF

    parts: list[str] = []
    used = 0
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        title = (pdf.metadata or {}).get("Title")
        total = len(pdf.pages)
        for number, page in enumerate(pdf.pages[:MAX_PDF_PAGES], start=1):
            source = _without_digit_split_spaces(page) if fix_digit_spaces else page
            raw = source.extract_text(layout=True) or ""
            page.close()  # giải phóng bộ đệm đối tượng của trang (file nhiều trang)
            # 2 khoảng trắng = giãn chữ của layout ("PHÁP  LUẬT") -> 1; ≥ 3 = ranh giới cột -> " | "
            lines = [_COLUMN_GAP.sub(" | ", line.strip()).replace("  ", " ") for line in raw.splitlines()]
            body = "\n".join(line for line in lines if line)
            if not body:
                continue
            parts.append(f"## Trang {number}\n{body}")
            used += len(parts[-1])
            if used >= max_chars:
                break
    if total > MAX_PDF_PAGES and used < max_chars:
        parts.append(f"[... chỉ đọc {MAX_PDF_PAGES}/{total} trang đầu]")
    title = title.strip() if isinstance(title, str) and title.strip() else None
    return "\n\n".join(parts)[:max_chars], title, total
