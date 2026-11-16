"""Process chung: link gốc của 1 nguồn -> trang chi tiết KCN / tỉnh -> gán vào thực thể -> bảng `entity_links`.

Không gọi LLM (0 USD). Với mỗi nguồn (agent/link_sources.json) thử lần lượt:
  1. sitemap   — robots.txt / sitemap_index.xml / wp-sitemap.xml / sitemap.xml (cả ở thư mục của link gốc);
  2. listing   — trang danh sách: link trên trang chủ / menu có chữ "danh bạ", "dự án", "khu công nghiệp"... và
                 `hints.listing_urls`; tự dò phân trang (?page=N, /page/N/) hoặc theo `hints.pagination`;
  3. external  — domain bên ngoài được trỏ tới từ trang giới thiệu / công ty thành viên (vd sonadezi -> szl):
                 chạy lại bước 1–2 cho domain đó (1 tầng);
  4. crawl     — dự phòng khi 1–3 không ra gì: đi nông từ trang chủ (giới hạn số trang).
Sau đó: lọc trang KCN (mẫu URL / tiêu đề) -> lấy tên (chữ link / tiêu đề / đường dẫn) + gợi ý tỉnh -> so khớp với
735 mục của web_static/provinces.json + alias (agent/aliases.json), tỉnh cũ -> mới (agent/province_map.json):
  matched (chắc) | review (chờ duyệt) | unmatched (không khớp — có thể là KCN chưa có trong danh sách).

CLI: python -m agent.link_discovery run [--source NAME] [--dry-run]
"""

from __future__ import annotations

import csv
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
from html import unescape
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse, urlunparse

import httpx

from .aliases import load as load_aliases
from .aliases import strip_accents

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
SOURCES_PATH = _HERE / "link_sources.json"
PROVINCE_MAP_PATH = _HERE / "province_map.json"
PROVINCES_PATH = _HERE / "web_static" / "provinces.json"
REPORT_DIR = _HERE.parents[1] / "logs" / "link_discovery"  # output/ chỉ chứa thư mục theo thực thể

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
MATCHED, REVIEW = 0.9, 0.75  # ngưỡng điểm so khớp

# Trang chi tiết KCN (theo đường dẫn) / trang có thể là dự án (cần đọc tiêu đề) / trang chắc chắn không phải.
_KCN_PATH = re.compile(
    r"khu-cong-nghiep|(?<![a-z])kcn(?![a-z])|cum-cn|cum-cong-nghiep|(?<![a-z])ccn(?![a-z])|industrial-(park|zone|cluster)"
    r"|khu-che-xuat|export-processing|khu-cong-nghe-cao|hi-?tech-park", re.I)
_PROJECT_PATH = re.compile(r"/(du-an|du_an|project|projects|realestate)/[^/]+", re.I)
_EXCLUDE_PATH = re.compile(
    r"/(tag|category|author|feed|wp-json|wp-content|tuyen-dung|recruitment|shareholder)(/|$)"
    r"|tin-tuc|news|co-dong|danh-sach|thang-\d|-20\d\d(-|/|$)|/(ja|ko|kr|jp|cn|zh|zh-hans|zh-cn)/"
    r"|thuc-hien-cong-khai|giay-phep-moi-truong|/page/\d+|\.(jpg|jpeg|png|gif|pdf|zip|docx?|xlsx?)$|\?s=", re.I)
_HUB_TEXT = re.compile(r"danh bạ|dự án|khu công nghiệp|cụm công nghiệp|bất động sản công nghiệp|industrial park|projects?\b",
                       re.I)
_ABOUT = re.compile(r"about|gioi-thieu|cong-ty-thanh-vien|thanh-vien|subsidiar|he-thong|member|don-vi", re.I)
_SKIP_HOSTS = re.compile(r"facebook|youtube|youtu\.be|google|zalo|linkedin|twitter|x\.com|instagram|tiktok|pinterest"
                         r"|dunsregistered|gov\.vn$|wordpress|gravatar|w3\.org|schema\.org|bit\.ly"
                         r"|^bao|^news\.|^tin|\.edu\.vn$|cloudstorage|vr360|^cdn\.|^static\.", re.I)
_PAGE_LINK = re.compile(r"[?&]page=(\d+)|/page/(\d+)/?$", re.I)

# Từ chỉ loại khu / hành chính bỏ khi so tên (đã bỏ dấu, chữ thường) — cụm dài trước.
_TYPE_WORDS = [
    "khu che xuat va cong nghiep", "khu cong nghiep", "cum cong nghiep", "khu che xuat", "khu cong nghe cao",
    "khu nha xuong", "khu kinh te", "khu do thi cong nghiep va dich vu", "khu do thi cong nghiep",
    "industrial park", "industrial zone", "industrial cluster", "export processing zone", "hi tech park",
    "hitech park", "eco smart ip", "du an", "project", "kcn", "ccn", "ip", "province", "city", "tinh", "thanh pho",
]
_ROMAN = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8"}


# ---------------------------------------------------------------------------
# Chuẩn hóa tên / tỉnh
# ---------------------------------------------------------------------------


def fold(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", strip_accents(text or "").casefold()).split())


def name_key(text: str) -> str:
    """Khóa so tên: bỏ dấu, bỏ loại khu / hành chính, số La Mã -> số, bỏ mã số cuối (iip "-288246")."""
    key = f" {fold(text)} "
    key = re.sub(r" (phase|giai doan|gd) \d+ ", " ", key)  # phân kỳ của cùng 1 KCN ("Sông Công 2 phase 2")
    for word in _TYPE_WORDS:
        key = key.replace(f" {word} ", " ")
    tokens = [_ROMAN.get(t, t) for t in key.split()]
    while tokens and tokens[-1].isdigit() and len(tokens[-1]) >= 5:
        tokens.pop()
    return " ".join(tokens)


@lru_cache(maxsize=1)
def province_lookup() -> dict[str, str]:
    """fold(tên tỉnh cũ / mới / alias) -> tên tỉnh mới (khóa provinces.json)."""
    data = json.loads(PROVINCE_MAP_PATH.read_text(encoding="utf-8"))
    out = {fold(k): v for k, v in {**data["map"], **data.get("aliases", {})}.items()}
    for new in json.loads(PROVINCES_PATH.read_text(encoding="utf-8")):
        out[fold(new)] = new
        out[fold(re.sub(r"^Thành phố ", "", new))] = new
    return out


def detect_province(*texts: str) -> str | None:
    """Tỉnh MỚI nhắc trong chữ link / tiêu đề / URL (tên dài khớp trước)."""
    lookup = province_lookup()
    names = sorted(lookup, key=len, reverse=True)
    for text in texts:
        hay = f" {fold(text)} "
        for name in names:
            if len(name) >= 3 and f" {name} " in hay:
                return lookup[name]
    return None


def strip_province(key: str) -> str:
    """Bỏ tên tỉnh ở CUỐI khóa tên ("song cong 2 thai nguyen" -> "song cong 2")."""
    for name in sorted(province_lookup(), key=len, reverse=True):
        if key.endswith(" " + name) and len(key) > len(name) + 2:
            return key[: -len(name)].strip()
    return key


def key_variants(text: str) -> set[str]:
    """Khóa tên + bản bỏ tên tỉnh ở cuối (tên có thể chứa tỉnh thật: "VSIP Hải Phòng") + bản bỏ phần trong ngoặc
    + phần trong ngoặc ("VSIP 2 - Bắc Ninh (Yên Phong 2A)" -> "vsip 2 bac ninh", "vsip 2", "yen phong 2a")."""
    texts = [text, re.sub(r"\([^)]*\)", " ", text), *re.findall(r"\(([^)]*)\)", text)]
    keys = {name_key(t) for t in texts}
    stripped = {strip_province(k) for k in keys}
    # bỏ tỉnh mà chỉ còn 1 từ ("vsip hai phong" -> "vsip") thì không dùng: quá chung, khớp nhầm KCN khác
    return (keys | {k for k in stripped if len(k.split()) >= 2}) - {""}


# ---------------------------------------------------------------------------
# Danh sách thực thể + so khớp
# ---------------------------------------------------------------------------


@dataclass
class Entity:
    entity_type: str
    province: str
    name: str
    keys: set[str]


@lru_cache(maxsize=1)
def entities() -> list[Entity]:
    provinces: dict[str, list[str]] = json.loads(PROVINCES_PATH.read_text(encoding="utf-8"))
    aliases = load_aliases()
    out = []
    for province, parks in provinces.items():
        names = [province, *(aliases.get("province", {}).get(province) or [])]
        out.append(Entity("province", province, province, {name_key(n) for n in names} - {""}))
        for park in parks:
            names = [park, *((aliases.get("industrial", {}).get(province) or {}).get(park) or [])]
            out.append(Entity("industrial", province, park, set().union(*(key_variants(n) for n in names))))
    return out


@dataclass
class Match:
    status: str  # matched | review | unmatched
    entity: Entity | None
    score: float
    candidates: list[dict[str, Any]]
    entities: list[Entity] = field(default_factory=list)  # mọi thực thể được gán (luật cùng gốc tên: có thể > 1)
    rule: str = "score"  # score | same_base

    def __post_init__(self) -> None:
        if self.entity and not self.entities:
            self.entities = [self.entity]


def _digits(text: str) -> list[str]:
    return re.findall(r"\d+", text)


# Loại khu (đã bỏ dấu) — cụm cụ thể trước "khu cong nghiep".
_CATEGORIES = ["khu cong nghe cao", "khu che xuat", "cum cong nghiep", "khu nha xuong", "khu kinh te", "khu cong nghiep",
               "kcn", "ccn"]
_CATEGORY_ABBR = {"kcn": "khu cong nghiep", "ccn": "cum cong nghiep"}


def category(text: str) -> str | None:
    """Loại khu nhắc ĐẦU TIÊN trong tên ("Khu công nghệ cao Đà Nẵng" -> khu cong nghe cao)."""
    hay = f" {fold(text)} "
    found = sorted((hay.find(f" {c} "), c) for c in _CATEGORIES if f" {c} " in hay)
    return _CATEGORY_ABBR.get(found[0][1], found[0][1]) if found else None


def _base(key: str) -> str:
    return " ".join(t for t in key.split() if not t.isdigit())


def _phase(name: str) -> list[str]:
    """Số giai đoạn trong tên thực thể (name_key đã bỏ "giai đoạn N" khỏi khóa)."""
    return re.findall(r"\b(?:phase|giai doan|gd) (\d+)\b", fold(name))


def _same_base_group(cands: set[str], pool: list[Entity], page_category: str | None) -> list[Entity]:
    """Tên trang và tên thực thể chỉ khác ở số thứ tự / giai đoạn, 1 bên có số, bên kia không:
    - trang KHÔNG số -> các giai đoạn của cùng KCN ("KCN Sông Mây" -> giai đoạn 1 VÀ 2), hoặc mục số 1 (tên không số
      thường là KCN đầu tiên: "Yên Phong" = Yên Phong 1, "VSIP Bắc Ninh" = VSIP 1; Đồng An 2 là KCN khác);
    - trang CÓ số, danh sách chỉ có tên chung, không mục nào mang đúng số đó ("VSIP Hải Phòng I" -> "VSIP Hải Phòng").
    Gốc tên (bỏ số) phải >= 2 từ; khác loại khu (KCN / khu công nghệ cao...) không gom."""
    numbered = {(_base(k), tuple(_digits(k) or _phase(e.name))) for e in pool for k in e.keys}
    group = []
    for e in pool:
        if page_category and category(e.name) not in (None, page_category):
            continue
        phase = _phase(e.name)
        for c, k in ((c, k) for c in cands for k in e.keys):
            base = _base(c)
            if len(base.split()) < 2 or _base(k) != base:
                continue
            dc, dk = _digits(c), _digits(k) or phase
            # "Long Hậu 3 giai đoạn 1": số riêng (3) quyết định, không xét số giai đoạn
            first = dk == ["1"] if _digits(k) else bool(phase)
            if (not dc and dk and first) or (dc and not dk and (base, tuple(dc)) not in numbered):
                group.append(e)
                break
    return group


def _score(cand: str, keys: set[str]) -> float:
    """Độ giống chuỗi; số phân kỳ khác nhau ("Sông Công 1" vs "2") bị trừ mạnh, 1 bên thiếu số bị trừ nhẹ."""
    best = 0.0
    for key in keys:
        if cand == key or sorted(cand.split()) == sorted(key.split()):
            return 1.0
        score = max(SequenceMatcher(None, cand, key).ratio(),
                    SequenceMatcher(None, " ".join(sorted(cand.split())), " ".join(sorted(key.split()))).ratio())
        # Từ (không tính số) phải trùng: "long phuoc" vs "long duc" giống ký tự nhưng khác tên.
        wc = {t for t in cand.split() if not t.isdigit()}
        wk = {t for t in key.split() if not t.isdigit()}
        if wc and wk:
            score *= 0.5 + 0.5 * len(wc & wk) / max(len(wc), len(wk))
        dc, dk = _digits(cand), _digits(key)
        if dc and dk and dc != dk:
            score *= 0.7
        elif bool(dc) != bool(dk):
            score *= 0.95
        best = max(best, score)
    return best


def _match_province(names: Iterable[str]) -> Match:
    """Trang TỈNH: 1 tên đọc được (chữ link / tiêu đề / slug, bỏ "tỉnh / thành phố / thủ đô") trùng ĐÚNG tên 1 trong 34
    tỉnh mới. Không dùng tên tỉnh cũ (tiêu đề hay ghi "(Bắc Ninh, Bắc Giang cũ)" -> dễ gán nhầm)."""
    current = {}
    for province in json.loads(PROVINCES_PATH.read_text(encoding="utf-8")):
        current[fold(province)] = province
        current[fold(re.sub(r"^Thành phố ", "", province))] = province
    hits = set()
    for name in names:
        bare = re.sub(r"(?i)^\s*(tỉnh|thành phố|thủ đô|tp\.?)\s+", "", name or "")
        if fold(bare) in current:
            hits.add(current[fold(bare)])
    by_name = {e.name: e for e in entities() if e.entity_type == "province"}
    top = [{"entity": p, "province": p, "score": 1.0} for p in sorted(hits)]
    if len(hits) == 1:
        return Match("matched", by_name[next(iter(hits))], 1.0, top)
    if hits:  # trang nhắc nhiều tỉnh -> người duyệt
        return Match("review", by_name[sorted(hits)[0]], 0.8, top)
    return Match("unmatched", None, 0.0, [])


def match_entity(names: Iterable[str], entity_type: str, province: str | None, hint_provinces: list[str]) -> Match:
    """So các tên đọc được của 1 trang với danh sách thực thể (cùng tỉnh nếu biết tỉnh)."""
    if entity_type == "province":
        return _match_province(names)
    lookup = province_lookup()
    # bỏ phần tên chỉ là tên tỉnh ("VSIP I – Bình Dương" -> phần "Bình Dương" không phải tên KCN)
    names = [n for n in names if n and fold(n) not in lookup and fold(re.sub(r"(?i)^(tỉnh|thành phố)\s+", "", n)) not in lookup]
    cands = set().union(*(key_variants(n) for n in names)) if names else set()
    if not cands:
        return Match("unmatched", None, 0.0, [])
    pool = [e for e in entities() if e.entity_type == entity_type]
    if province:
        pool = [e for e in pool if e.province == province] or pool
    scored = []
    for e in pool:
        s = max(_score(c, e.keys) for c in cands)
        if not province and e.province in hint_provinces:
            s = min(1.0, s + 0.02)  # tỉnh gợi ý của nguồn: chỉ ưu tiên nhẹ khi hòa điểm
        scored.append((s, e))
    scored.sort(key=lambda x: -x[0])
    top = [{"entity": e.name, "province": e.province, "score": round(s, 3)} for s, e in scored[:3]]
    best_score, best = scored[0] if scored else (0.0, None)
    runner_up = scored[1][0] if len(scored) > 1 else 0.0
    if best_score >= MATCHED and best_score - runner_up >= 0.05:
        return Match("matched", best, best_score, top)
    page_category = category(" ".join(names))
    if page_category and best_score >= MATCHED:  # hòa điểm: bỏ ứng viên khác loại khu ("KCN Đà Nẵng" vs khu CNC)
        same = [(s, e) for s, e in scored if category(e.name) in (None, page_category)]
        if same and same[0][0] == best_score and best_score - (same[1][0] if len(same) > 1 else 0.0) >= 0.05:
            return Match("matched", same[0][1], best_score, top)
    group = _same_base_group(cands, pool, page_category)
    if group:
        score_of = {id(e): s for s, e in scored}
        group.sort(key=lambda e: -score_of[id(e)])
        return Match("matched", group[0], score_of[id(group[0])], top, group, "same_base")
    if best_score >= REVIEW:
        return Match("review", best, best_score, top)
    return Match("unmatched", None, best_score, top)


# ---------------------------------------------------------------------------
# Tải trang (lịch sự: robots.txt + giãn cách theo domain)
# ---------------------------------------------------------------------------


class Fetcher:
    def __init__(self, delay: float = 1.0, max_requests: int = 400, client: httpx.Client | None = None,
                 respect_robots: bool = True) -> None:
        self.delay, self.max_requests, self.count = delay, max_requests, 0
        # False chỉ khi nguồn khai `hints.ignore_robots` (người dùng quyết định riêng cho nguồn đó).
        self.respect_robots = respect_robots
        self.client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True,
                                             timeout=30.0, verify=False)
        self._last: dict[str, float] = {}
        self._robots: dict[str, list[str]] = {}

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urlparse(url)
        host = parts.netloc
        if host not in self._robots:
            rules: list[str] = []
            try:
                text = self._raw(f"{parts.scheme}://{host}/robots.txt")
                active = False
                for line in (text or "").splitlines():
                    k, _, v = line.partition(":")
                    k, v = k.strip().casefold(), v.strip()
                    if k == "user-agent":
                        active = v == "*"
                    elif k == "disallow" and active and v:
                        rules.append(v)
            except httpx.HTTPError:
                pass
            self._robots[host] = rules
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        for rule in self._robots[host]:
            pattern = re.escape(rule).replace(r"\*", ".*")
            if re.match(pattern, path):
                return False
        return True

    def _raw(self, url: str) -> str | None:
        host = urlparse(url).netloc
        wait = self.delay - (time.monotonic() - self._last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()
        self.count += 1
        for attempt in range(3):
            try:
                response = self.client.get(url)
                return response.text if response.status_code == 200 else None
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout):
                time.sleep(3 * (attempt + 1))
        return None

    def get(self, url: str) -> str | None:
        if self.count >= self.max_requests or not self.allowed(url):
            return None
        return self._raw(url)


def links_of(html: str, base: str) -> list[tuple[str, str]]:
    """(URL tuyệt đối không fragment, chữ link) — chữ link lấy cả alt/title của ảnh bên trong."""
    out = []
    for m in re.finditer(r"<a\b([^>]*)>(.*?)</a>", html or "", re.S | re.I):
        href = re.search(r'href\s*=\s*["\']([^"\'#]+)', m.group(1))
        if not href or href.group(1).startswith(("mailto:", "tel:", "javascript:")):
            continue
        inner = m.group(2)
        text = " ".join(re.sub(r"<[^>]+>", " ", inner).split())
        if not text:
            alt = re.search(r'(?:alt|title)\s*=\s*["\']([^"\']+)', inner + m.group(1))
            text = alt.group(1) if alt else ""
        url = urlunparse(urlparse(urljoin(base, unescape(href.group(1).strip())))._replace(fragment=""))
        out.append((url, unescape(text)))
    return out


def title_of(html: str) -> str:
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", html or "", re.S | re.I)
    title = re.search(r"<title[^>]*>(.*?)</title>", html or "", re.S | re.I)
    pick = h1 or title
    return unescape(" ".join(re.sub(r"<[^>]+>", " ", pick.group(1)).split())) if pick else ""


# ---------------------------------------------------------------------------
# Tìm trang ứng viên của 1 domain / 1 nguồn
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    url: str
    method: str  # sitemap | listing | external | crawl
    anchor: str = ""
    path: list[str] = field(default_factory=list)  # đường đi tìm ra (để kiểm chứng)


def is_candidate_url(url: str, strict: bool = False) -> bool:
    """Trang có thể là trang chi tiết KCN. `strict` (domain ngoài): đường dẫn phải có từ chỉ loại khu."""
    path = urlparse(url).path + ("?" + urlparse(url).query if urlparse(url).query else "")
    if _EXCLUDE_PATH.search(path):
        return False
    slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    if slug.count("-") >= 8:  # tiêu đề bài viết dài, không phải trang chi tiết
        return False
    if strict:
        return bool(_KCN_PATH.search(path))
    return bool(_KCN_PATH.search(path) or _PROJECT_PATH.search(path))


def accepts(url: str, hints: dict[str, Any], strict: bool = False) -> bool:
    """Trang chi tiết của nguồn? `hints.detail_url_pattern` (regex trên đường dẫn, vd tỉnh: "^/province/[^/]+/?$") thay
    cho luật mặc định theo từ chỉ loại khu (KCN) — dùng cho nguồn có mẫu URL cố định / nguồn tỉnh."""
    pattern = hints.get("detail_url_pattern")
    if pattern:
        return bool(re.search(pattern, urlparse(url).path))
    return is_candidate_url(url, strict or bool(hints.get("strict")))


def sitemap_urls(fetcher: Fetcher, root: str, max_files: int = 60) -> list[str]:
    parts = urlparse(root)
    base = f"{parts.scheme}://{parts.netloc}"
    starts = []
    robots = fetcher.get(base + "/robots.txt") or ""
    starts += re.findall(r"(?im)^\s*sitemap:\s*(\S+)", robots)
    for prefix in {base, root.rstrip("/")}:
        starts += [f"{prefix}/sitemap_index.xml", f"{prefix}/wp-sitemap.xml", f"{prefix}/sitemap.xml"]
    seen, urls, queue = set(), [], list(dict.fromkeys(starts))
    while queue and len(seen) < max_files:
        sm = queue.pop(0)
        if sm in seen:
            continue
        seen.add(sm)
        text = fetcher.get(sm)
        if not text or "<loc>" not in text:
            continue
        for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", text):
            loc = unescape(loc)
            if loc.endswith(".xml") or "sitemap" in loc.rsplit("/", 1)[-1]:
                queue.append(loc)
            else:
                urls.append(loc)
        if urls and not queue:
            break
    return list(dict.fromkeys(urls))


def discover_domain(fetcher: Fetcher, root: str, hints: dict[str, Any], via: list[str]) -> tuple[list[Candidate], list[str], str]:
    """Bước 1–2 (+4 dự phòng) cho 1 domain. Trả (ứng viên, URL đã biết của domain, html trang gốc).
    `hints.strict` (domain ngoài): chỉ nhận đường dẫn có từ chỉ loại khu."""
    host = urlparse(root).netloc
    strict = bool(hints.get("strict"))
    found: dict[str, Candidate] = {}
    known: list[str] = []
    if not hints.get("skip_sitemap"):
        known = sitemap_urls(fetcher, root)
        for url in known:
            if urlparse(url).netloc == host and accepts(url, hints, strict):
                found.setdefault(url, Candidate(url, "sitemap", path=[*via, "sitemap"]))
    home = fetcher.get(root) or ""
    hubs = list(hints.get("listing_urls") or [])
    for url, text in links_of(home, root):
        if urlparse(url).netloc == host and (_HUB_TEXT.search(text) or re.search(r"danh-ba|du-an|projects|realestates",
                                                                                  url, re.I)):
            hubs.append(url)
    hubs = [h for h in dict.fromkeys(hubs) if not _EXCLUDE_PATH.search(urlparse(h).path)][:12]
    for hub in hubs:
        for cand in _listing(fetcher, hub, hints, [*via, hub]):
            found.setdefault(cand.url, cand)
    if not found:  # bước 4: đi nông từ trang chủ
        for cand in _crawl(fetcher, root, home, max_pages=int(hints.get("max_crawl_pages", 40)), via=via,
                           hints=hints):
            found.setdefault(cand.url, cand)
    return list(found.values()), known, home


def _listing(fetcher: Fetcher, hub: str, hints: dict[str, Any], via: list[str]) -> list[Candidate]:
    """Link ứng viên trên 1 trang danh sách + phân trang (tự dò ?page=N, /page/N/ hoặc theo hints.pagination)."""
    host = urlparse(hub).netloc
    out: dict[str, Candidate] = {}
    # Phân trang theo gợi ý chỉ áp cho trang danh sách đã khai (listing_urls), không cho mọi trang menu.
    pagination = hints.get("pagination") if hub in (hints.get("listing_urls") or []) else None
    page, empty_streak, max_pages = 1, 0, int(hints.get("max_listing_pages", 60))
    pages_seen: set[str] = set()
    queue, failures = [hub], 0
    while queue and len(pages_seen) < max_pages:
        url = queue.pop(0)
        if url in pages_seen:
            continue
        pages_seen.add(url)
        html = fetcher.get(url)
        if not html:
            failures += 1
            if failures >= 3 or not pagination:
                break
            time.sleep(10)  # server ngắt kết nối khi gọi dồn (iip): nghỉ rồi đi tiếp trang sau
            page += 1
            queue.append(hub.split("?")[0] + pagination.format(n=page))
            continue
        failures = 0
        new = 0
        for link, text in links_of(html, url):
            if urlparse(link).netloc == host and accepts(link, hints)                     and link not in out and link != hub:
                out[link] = Candidate(link, "listing", anchor=text, path=via)
                new += 1
            m = _PAGE_LINK.search(link)
            if m and urlparse(link).netloc == host and urlparse(link).path == urlparse(hub).path:
                queue.append(link)
        if pagination:
            empty_streak = empty_streak + 1 if new == 0 else 0
            if empty_streak >= 2:
                break
            page += 1
            queue.append(hub.split("?")[0] + pagination.format(n=page))
    return list(out.values())


def _crawl(fetcher: Fetcher, root: str, home: str, max_pages: int, via: list[str],
           hints: dict[str, Any] | None = None) -> list[Candidate]:
    hints = hints or {}
    host = urlparse(root).netloc
    out: dict[str, Candidate] = {}
    queue = [u for u, _ in links_of(home, root) if urlparse(u).netloc == host]
    seen = {root}
    while queue and len(seen) < max_pages:
        url = queue.pop(0)
        if url in seen or _EXCLUDE_PATH.search(urlparse(url).path):
            continue
        seen.add(url)
        if accepts(url, hints, True):
            out.setdefault(url, Candidate(url, "crawl", path=[*via, "crawl"]))
            continue
        for link, text in links_of(fetcher.get(url) or "", url):
            if urlparse(link).netloc == host:
                if accepts(link, hints, True):
                    out.setdefault(link, Candidate(link, "crawl", anchor=text, path=[*via, url]))
                else:
                    queue.append(link)
    return list(out.values())


def related_domains(fetcher: Fetcher, root: str, known: list[str], home: str, max_pages: int = 6) -> list[str]:
    """Bước 3: domain ngoài được trỏ tới từ trang giới thiệu / công ty thành viên của nguồn."""
    host = urlparse(root).netloc.removeprefix("www.")
    pages = [u for u in known if _ABOUT.search(urlparse(u).path)]
    pages += [u for u, t in links_of(home, root) if _ABOUT.search(urlparse(u).path) or re.search(
        r"giới thiệu|công ty thành viên|về chúng tôi|about", t, re.I)]
    domains: dict[str, str] = {}
    for page in list(dict.fromkeys(pages))[:max_pages]:
        for link, _ in links_of(fetcher.get(page) or "", page):
            h = urlparse(link).netloc.removeprefix("www.")
            if h and h != host and not _SKIP_HOSTS.search(h) and "." in h:
                domains.setdefault(h, f"{urlparse(link).scheme}://{urlparse(link).netloc}/")
    return list(domains.values())


# ---------------------------------------------------------------------------
# Chạy 1 nguồn
# ---------------------------------------------------------------------------


@dataclass
class LinkResult:
    source: str
    source_type: str
    root_url: str
    entity_type: str
    url: str
    method: str
    title: str
    province: str | None
    match: Match
    path: list[str]


_RANK = {"unmatched": 0, "review": 1, "matched": 2}


# ---------------------------------------------------------------------------
# Bộ tách riêng: chỉ số giá xây dựng các tỉnh (kinhtexaydung.gov.vn, `hints.adapter = "kinhtexaydung_csg"`)
# ---------------------------------------------------------------------------

_MERGER = (2025, 7)  # sáp nhập tỉnh 1/7/2025: kỳ từ tháng 7/2025 trên trang tỉnh mới = số của TOÀN tỉnh mới
_CSG_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4}
_CSG_ROW = re.compile(r"<tr>\s*<td>\s*<a[^>]+href=\"([^\"]+)\"[^>]*>(.*?)</a>\s*</td>", re.S)
_ATTACHMENT = re.compile(r"href=\"(https?://[^\"]+?\.(?:pdf|xlsx?|docx?))\"", re.I)


def csg_period(title: str) -> tuple[int, int, int] | None:
    """Kỳ MỚI NHẤT ghi trong tiêu đề: (năm, tháng cuối kỳ, 1 nếu là quý). "Quý III năm 2025", "Quý II/2025" -> (2025, 9 | 6,
    1); "tháng 8 năm 2025", "tháng 03/2025", "tháng 1, 2 năm 2025" -> (2025, 8 | 3 | 2, 0). Không đọc được kỳ: tiêu đề có
    "tháng / quý" -> (năm, 1, 0) (thận trọng — không coi là sau sáp nhập); chỉ có năm -> (năm, 12, 0)."""
    t = fold(title)
    found = []
    for m in re.finditer(r"\bquy\s+(iv|iii|ii|i|[1-4])\b[^0-9]{0,15}?(20\d{2})", t):
        q = _CSG_ROMAN.get(m.group(1)) or int(m.group(1))
        found.append((int(m.group(2)), 3 * q, 1))
    # fold: "03/2025" -> "03 2025"; nhiều tháng: "tháng 1, 2 năm 2025", "tháng 1 và 2 năm 2025"
    for m in re.finditer(r"\bthang\s+((?:\d{1,2}\s+(?:va\s+)?)+)(?:nam\s+)?(20\d{2})", t):
        found.append((int(m.group(2)), max(int(x) for x in re.findall(r"\d{1,2}", m.group(1))), 0))
    if not found:
        month = 1 if re.search(r"\b(thang|quy)\b", t) else 12
        found = [(int(y), month, 0) for y in re.findall(r"\b(20\d{2})\b", t)]
    return max(found) if found else None


def csg_area(title: str, olds: list[str]) -> str | None:
    """Văn bản sau sáp nhập công bố riêng 1 địa bàn tỉnh cũ: "(KV 2 – Địa bàn Bình Thuận cũ)", "(KV Đắk Nông cũ)" -> tên
    tỉnh cũ (trong `olds`); không có -> None (toàn tỉnh)."""
    t = fold(title)
    for old in sorted(olds, key=len, reverse=True):
        if re.search(rf"\b(?:dia ban|kv)\s+(?:\d+\s+)?(?:tinh\s+|thanh pho\s+)?{re.escape(fold(old))}\s+cu\b", t):
            return old
    return None


def _old_province_of(slug: str) -> str | None:
    """Slug trang tỉnh ("tinh-hoa-binh", "thanh-pho-ho-chi-minh") -> tên tỉnh CŨ (khóa của province_map.json)."""
    bare = fold(re.sub(r"^(tinh|thanh-pho)-", "", slug).replace("-", " "))
    old = json.loads(PROVINCE_MAP_PATH.read_text(encoding="utf-8"))["map"]
    return next((name for name in old if fold(name) == bare), None)


def run_kinhtexaydung_csg(source: dict[str, Any], fetcher: Fetcher) -> tuple[list[LinkResult], dict[str, Any]]:
    """Trang chỉ mục -> trang tỉnh (63, cả tỉnh cũ) -> văn bản "chỉ số giá xây dựng" có KỲ mới nhất -> file đính kèm
    (ưu tiên phụ lục "-PL"). Gán cho tỉnh MỚI (province_map). `matched` (pipeline dùng ngay) khi số là của toàn tỉnh mới:
    tỉnh không sáp nhập, hoặc trang cùng tên tỉnh mới với kỳ từ 7/2025; còn lại = số của 1 tỉnh CŨ -> `review` (pipeline
    KHÔNG dùng: người dùng 2026-10-30 bỏ chia bảng chỉ số theo tỉnh cũ — khi tỉnh mới công bố, link toàn tỉnh tự thay),
    nhãn trong `method` = "csg:tinh-cu:<tên>"."""
    root = source["url"]
    stats: dict[str, Any] = {"source": source["name"], "steps": {}}
    index = fetcher.get(root) or ""
    pages = sorted({u for u, _ in links_of(index, root) if re.search(r"/tinh-thanh/[^/]+/?$", urlparse(u).path)})
    stats["steps"]["province_pages"] = len(pages)
    mapping = json.loads(PROVINCE_MAP_PATH.read_text(encoding="utf-8"))["map"]
    by_name = {e.name: e for e in entities() if e.entity_type == "province"}
    newest: dict[tuple[str, str | None], tuple] = {}  # (tỉnh mới, tỉnh cũ | None) -> (kỳ, link)
    for page in pages:
        old = _old_province_of(urlparse(page).path.rstrip("/").rsplit("/", 1)[-1])
        new = mapping.get(old) if old else None
        if not new or new not in by_name:
            stats.setdefault("unknown_pages", []).append(page)
            continue
        olds = [o for o, n in mapping.items() if n == new]
        unchanged = len(olds) == 1
        same_name = fold(re.sub(r"^Thành phố ", "", new)) == fold(old)
        latest: dict[str | None, tuple] = {}  # địa bàn (tỉnh cũ; None = cả trang) -> văn bản kỳ mới nhất
        for url, raw_title in _CSG_ROW.findall(fetcher.get(page) or ""):
            title = " ".join(unescape(re.sub(r"<[^>]+>", " ", raw_title)).split())
            period = csg_period(title)
            if period and "chi so gia xay dung" in fold(title):
                area = None if unchanged else csg_area(title, olds)
                latest[area] = max(latest.get(area, (period, title, "")), (period, title, urljoin(page, url)))
        for area, (period, title, post) in latest.items():
            files = list(dict.fromkeys(_ATTACHMENT.findall(fetcher.get(post) or "")))
            files = [f for f in files if re.search(r"[-_]PL\b|phu-?luc", f, re.I)] or \
                [f for f in files if not re.search(r"[-_]QD\b", f, re.I)] or files
            if not files:
                continue
            whole = area is None and (unchanged or (same_name and period[:2] >= _MERGER))
            scope_old = None if whole else (area or old)
            candidate = {"entity": new, "province": new, "score": 1.0, "old_province": scope_old,
                         "period": f"{period[1]:02d}/{period[0]}"}
            match = Match("matched" if whole else "review", by_name[new], 1.0 if whole else 0.8, [candidate])
            link = LinkResult(source["name"], source.get("source_type", "government"), root, "province", files[0],
                              "csg:toan-tinh" if whole else f"csg:tinh-cu:{scope_old}",
                              f"{title} [{'toàn tỉnh' if whole else f'tỉnh cũ: {scope_old}'}]", new, match,
                              [root, page, post])
            # 1 phạm vi (tỉnh mới, tỉnh cũ | toàn tỉnh) có thể đến từ 2 trang (trang tỉnh cũ + văn bản theo khu vực của
            # trang tỉnh mới) -> giữ kỳ mới nhất
            key = (new, scope_old)
            if key not in newest or period > newest[key][0]:
                newest[key] = (period, link)
    results = [link for _, link in newest.values()]
    stats["requests"] = fetcher.count
    stats["candidates"] = len(results)
    for status in ("matched", "review", "unmatched"):
        stats[status] = sum(1 for r in results if r.match.status == status)
    return results, stats


def run_source(source: dict[str, Any], fetcher: Fetcher | None = None) -> tuple[list[LinkResult], dict[str, Any]]:
    hints = source.get("hints") or {}
    fetcher = fetcher or Fetcher(delay=float(hints.get("delay_seconds", 1.0)),
                                 max_requests=int(hints.get("max_pages", 600)),
                                 respect_robots=not hints.get("ignore_robots", False))
    if hints.get("ignore_robots"):
        logger.warning("Nguồn %s: BỎ QUA robots.txt (hints.ignore_robots — người dùng quyết định)", source["name"])
    if hints.get("adapter") == "kinhtexaydung_csg":
        return run_kinhtexaydung_csg(source, fetcher)
    root = source["url"]
    stats: dict[str, Any] = {"source": source["name"], "steps": {}}
    cands, known, home = discover_domain(fetcher, root, hints, [root])
    stats["steps"]["own_domain"] = len(cands)
    if hints.get("follow_external", True):
        externals = related_domains(fetcher, root, known, home)
        stats["external_domains"] = externals
        for ext in externals:
            ext_cands, _, _ = discover_domain(fetcher, ext, {"max_crawl_pages": 15, "strict": True}, [root, ext])
            for c in ext_cands:
                c.method = "external+" + c.method
            cands += ext_cands
        stats["steps"]["external"] = len(cands) - stats["steps"]["own_domain"]

    results = []
    entity_type = source.get("entity_type", "industrial")
    hint_provinces = source.get("provinces") or []
    for c in {c.url: c for c in cands}.values():
        if not fetcher.allowed(c.url):  # link lấy từ sitemap / danh sách cũng phải được robots.txt cho phép
            continue
        # bỏ đuôi tệp (2026-11-13: "kcn-hoa-khanh-mo-rong.html" -> khóa "... html" chỉ đạt 0,785; đuôi "html" còn chặn
        # bước bỏ mã số cuối của iipvietnam "-895031.html" -> 0 / 529 trang KCN khớp)
        slug = re.sub(r"\.(?:html?|php|aspx?)$", "", urlparse(c.url).path.rstrip("/").rsplit("/", 1)[-1], flags=re.I)
        slug = slug.replace("-", " ").replace("_", " ")
        title = ""
        if not c.anchor and not _KCN_PATH.search(urlparse(c.url).path):
            title = title_of(fetcher.get(c.url) or "")  # trang dự án không lộ tên trong URL -> đọc tiêu đề
        names = [c.anchor, title]
        for text in (c.anchor, title):  # "KCN X - Tỉnh Y", "X – VSIP Group": thử từng phần
            names += [part for part in re.split(r"\s[|–—-]\s", text) if part]
        province = detect_province(c.anchor, title, urlparse(c.url).path.replace("-", " "))
        match = match_entity(names, entity_type, province, hint_provinces)
        if match.status != "matched":
            # slug chỉ dùng khi chữ link / tiêu đề chưa đủ: số cuối slug có thể là hậu tố chống trùng của WordPress
            # ("VSIP I – Bình Dương" ở /du-an/vsip-binh-duong-3/ -> hòa điểm với VSIP 3)
            with_slug = match_entity([*names, slug], entity_type, province, hint_provinces)
            if _RANK[with_slug.status] > _RANK[match.status]:
                match = with_slug
        results.append(LinkResult(source["name"], source.get("source_type", "other"), root, entity_type, c.url, c.method,
                                  title or c.anchor, province, match, c.path))
    stats["requests"] = fetcher.count
    stats["candidates"] = len(results)
    for status in ("matched", "review", "unmatched"):
        stats[status] = sum(1 for r in results if r.match.status == status)
    return results, stats


# ---------------------------------------------------------------------------
# Ghi kho + báo cáo
# ---------------------------------------------------------------------------


def save_links(results: list[LinkResult], conn=None, replace_sources: Iterable[str] = ()) -> None:  # noqa: ANN001
    """Ghi kho link theo nguồn (root_url), 1 dòng cho mỗi (URL, thực thể). Link KHÔNG KHỚP không lưu (chỉ có trong báo
    cáo CSV); dòng không khớp cũ (chưa duyệt) của các nguồn vừa chạy bị xóa. URL đã có dòng người duyệt: giữ nguyên
    việc gán, chỉ cập nhật thông tin trang; còn lại: bỏ dòng (chưa duyệt) gán cho thực thể không còn khớp.
    `replace_sources` (nguồn có `hints.replace_previous`, vd file chỉ số giá đổi mỗi quý): bỏ MỌI dòng chưa duyệt của nguồn
    mà lần chạy này không còn thấy URL."""
    from . import store

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with store._db(conn) as db, db:
        for source in {r.source for r in results}:
            db.execute("DELETE FROM entity_links WHERE source = ? AND match_status = 'unmatched' AND reviewed = 0",
                       (source,))
        for source in set(replace_sources):
            urls = [r.url for r in results if r.source == source]
            db.execute(f"DELETE FROM entity_links WHERE source = ? AND reviewed = 0 AND url NOT IN "
                       f"({', '.join('?' for _ in urls) or 'NULL'})", (source, *urls))
        for r in results:
            if r.match.status == "unmatched":
                continue
            page = {"last_seen_at": now, "title": r.title, "method": r.method,
                    "path": json.dumps(r.path, ensure_ascii=False), "source": r.source, "source_type": r.source_type,
                    "root_url": r.root_url, "candidates": json.dumps(r.match.candidates, ensure_ascii=False)}
            if db.execute("SELECT 1 FROM entity_links WHERE url = ? AND reviewed = 1", (r.url,)).fetchone():
                db.execute(f"UPDATE entity_links SET {', '.join(f'{k} = ?' for k in page)} WHERE url = ?",
                           (*page.values(), r.url))
                continue
            ids = [store._entity_id(db, e.entity_type, e.name, e.province) for e in r.match.entities]
            # link pipeline tự lưu (agent/source_value.py) của thực thể khác: giữ — gán theo kết quả chạy thật
            db.execute(f"DELETE FROM entity_links WHERE url = ? AND source != ? "
                       f"AND entity_id NOT IN ({', '.join('?' for _ in ids)})", (r.url, store.LINK_VALUE_SOURCE, *ids))
            for e, entity_id in zip(r.match.entities, ids):
                db.execute(
                    f"""INSERT INTO entity_links (url, entity_id, entity_type, entity_name, province, match_status, score,
                           discovered_at, reviewed, {', '.join(page)})
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, {', '.join('?' for _ in page)})
                       ON CONFLICT(url, entity_id) DO UPDATE SET
                         {', '.join(f'{k} = excluded.{k}' for k in page)},
                         match_status = excluded.match_status, score = excluded.score""",
                    (r.url, entity_id, e.entity_type, e.name, e.province, r.match.status, round(r.match.score, 3), now,
                     *page.values()),
                )


def write_report(results: list[LinkResult], stats: list[dict[str, Any]]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = REPORT_DIR / f"link_discovery_{stamp}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["status", "rule", "score", "source", "method", "url", "title", "province", "entity",
                         "candidates"])
        order = {"review": 0, "unmatched": 1, "matched": 2}
        for r in sorted(results, key=lambda r: (order[r.match.status], r.source, r.url)):
            writer.writerow([r.match.status, r.match.rule, round(r.match.score, 3), r.source, r.method, r.url, r.title,
                             r.province, "; ".join(e.name for e in r.match.entities),
                             "; ".join(f"{c['entity']} ({c['province']}) {c['score']}" for c in r.match.candidates)])
    (REPORT_DIR / f"link_discovery_{stamp}.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="python -m agent.link_discovery")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Tìm link cho các nguồn trong link_sources.json và gán vào entity_links")
    run.add_argument("--source", action="append", help="Chỉ chạy nguồn này (lặp lại được)")
    run.add_argument("--dry-run", action="store_true", help="Không ghi kho, chỉ báo cáo")
    args = parser.parse_args(argv)

    import warnings

    warnings.filterwarnings("ignore")
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))["sources"]
    if args.source:
        sources = [s for s in sources if s["name"] in args.source]
    all_results, all_stats = [], []
    for source in sources:
        start = time.monotonic()
        logger.info("Nguồn %s: %s", source["name"], source["url"])
        results, stats = run_source(source)
        stats["seconds"] = round(time.monotonic() - start)
        logger.info("  %s", {k: stats[k] for k in ("candidates", "matched", "review", "unmatched", "requests", "seconds")})
        all_results += results
        all_stats.append(stats)
    if not args.dry_run:
        save_links(all_results, replace_sources=[s["name"] for s in sources if (s.get("hints") or {}).get("replace_previous")])
    covered = len({r.match.entity.name + r.match.entity.province for r in all_results
                   if r.match.status == "matched" and r.match.entity})
    report = write_report(all_results, all_stats)
    print(f"Báo cáo: {report}")
    print(f"Thực thể có ≥1 link khớp chắc: {covered}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
