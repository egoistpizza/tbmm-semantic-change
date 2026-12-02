#!/usr/bin/env python3
"""00 - Scrape TBMM plenary transcripts (Genel Kurul Tutanakları), terms 21-28.

Site structure (verified 2026-10):
  index   https://www.tbmm.gov.tr/Tutanaklar/DoneminTutanakMetinleri?Donem=<term>&YasamaYili=<yy>
          -> table rows: <a href="/Tutanaklar/Tutanak?Id=<uuid>"> N . Birleşim</a> | date | status
  sitting https://www.tbmm.gov.tr/Tutanaklar/Tutanak?Id=<uuid>
          -> links to cdn.tbmm.gov.tr: .html (Word export), .docx, .pdf
  The .html file (Word export, windows-1252 + HTML entities) is downloaded and converted to
  paragraph text. The verbatim HTML is archived (gzip) for reproducibility.

Output: data/raw/tbmm_term<NN>.jsonl.gz (one JSON record per sitting, appended incrementally)
        fields: session_date, year, term_no, session_no, raw_text (+ provenance fields)
        data/raw/manifest.csv, data/raw/failed.jsonl
Re-running resumes: sittings already present in the shards are skipped.

Usage:
  python 00_scrape_tbmm.py --contact "your.name@university.edu"
  python 00_scrape_tbmm.py --terms 27 --limit 3 --verbose        # quick test
  python 00_scrape_tbmm.py --to-parquet                          # also write one Parquet file
  python 00_scrape_tbmm.py --verify-samples                      # check 2 sittings (2000, 2024/25) first
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import html
import json
import logging
import random
import re
import sys
import time
import urllib.robotparser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests

from lsc_common import SPEAKER_LINE_RE, load_config, path_of, setup_logging

TR_MONTHS = {
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6, "temmuz": 7,
    "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
}

ROW_RE = re.compile(
    r'<a[^>]+href="(?P<href>/Tutanaklar/Tutanak\?Id=[0-9a-fA-F-]+)"[^>]*>\s*(?P<sess>\d+)\s*\.\s*Birleşim\s*</a>'
    r'\s*</td>\s*<td>\s*(?P<date>[^<]+?)\s*</td>\s*<td>\s*(?:<b>)?\s*(?P<status>[^<]*?)\s*(?:</b>)?\s*</td>',
    re.S)
HTML_LINK_RE = re.compile(r'href="(https?://cdn\.tbmm\.gov\.tr/[^"]+?\.html?)"[^>]*title="Html', re.I)
ANY_HTML_LINK_RE = re.compile(r'href="(https?://cdn\.tbmm\.gov\.tr/[^"]+?\.html?)"', re.I)
# Soft hyphens (U+00AD) appear inside words in Word exports ("Açıl\xadma"); zero-width marks too.
INVISIBLE_RE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
CHARSET_RE = re.compile(rb'charset\s*=\s*["\']?([\w-]+)', re.I)

log = logging.getLogger("tbmm_lsc")
FAILED_INDEXES: list[str] = []  # index pages that could not be read (discovery incomplete)


@dataclass
class Sitting:
    term_no: int
    legislative_year: int
    session_no: int
    session_date: str          # ISO date
    status: str
    page_url: str
    html_url: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.term_no, self.legislative_year, self.session_no)


class ServiceUnavailable(RuntimeError):
    """The site served its 'service unavailable' image instead of the requested page."""


class PoliteSession:
    """requests.Session with robots.txt checks, per-host delays and retries."""

    def __init__(self, cfg: dict, contact: str | None):
        sc = cfg["scrape"]
        self.base_delay = self.delay = float(sc.get("delay_seconds", 1.5))
        self.max_delay = float(sc.get("max_delay_seconds", 15))
        self.jitter = float(sc.get("jitter_seconds", 0.5))
        self.timeout = float(sc.get("timeout_seconds", 60))
        self.max_retries = int(sc.get("max_retries", 5))
        self.soft_error_retries = int(sc.get("soft_error_retries", 3))
        self.throttle_pause = int(sc.get("throttle_pause_seconds", 300))
        self._consecutive_soft_failures = 0
        self.probe_url = sc.get("base_url", "https://www.tbmm.gov.tr") + "/Tutanaklar/TutanakMetinleri"
        self.respect_robots = bool(sc.get("respect_robots_txt", True))
        ua = "TR-LSC-research-crawler/1.0 (academic research on parliamentary language"
        ua += f"; contact: {contact})" if contact else ")"
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": ua, "Accept-Language": "tr,en;q=0.8"})
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def _allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        host = urlparse(url).scheme + "://" + urlparse(url).netloc
        if host not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.s.get(host + "/robots.txt", timeout=self.timeout)
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                    self._robots[host] = rp
                else:  # no robots.txt (404) means no restrictions
                    self._robots[host] = None
            except requests.RequestException as exc:
                log.warning("robots.txt unavailable for %s (%s); proceeding politely", host, exc)
                self._robots[host] = None
        rp = self._robots[host]
        return True if rp is None else rp.can_fetch(self.s.headers["User-Agent"], url)

    def _wait(self, host: str) -> None:
        last = self._last.get(host, 0.0)
        wait = self.delay + random.uniform(0, self.jitter) - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        self._last[host] = time.monotonic()

    def _site_is_up(self) -> bool:
        """Probe a page that is normally available (the transcript index)."""
        try:
            self._wait(urlparse(self.probe_url).netloc)
            r = self.s.get(self.probe_url, timeout=self.timeout)
            return r.status_code == 200 and r.headers.get("Content-Type", "").lower().startswith("text/html")
        except requests.RequestException:
            return False

    def get(self, url: str, expect_html: bool = True) -> requests.Response:
        """GET with retries.

        Two failure kinds are handled differently:
        * network errors and HTTP 429/5xx: exponential backoff, up to `max_retries`;
        * the TBMM "service unavailable" page (HTTP 200 + PNG "Şu an servislerimize
          erişilememektedir"): some sitting pages return it permanently while their neighbours
          load fine, so a URL gets only `soft_error_retries` attempts before it is recorded as
          failed. If several *different* URLs return it in a row, the site itself is throttling:
          the crawler then slows down and pauses before continuing.
        """
        if not self._allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        host = urlparse(url).netloc
        backoff = 5.0
        soft_errors = 0
        for attempt in range(1, self.max_retries + 1):
            self._wait(host)
            try:
                r = self.s.get(url, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                log.warning("Network error on %s (attempt %d/%d): %s", url, attempt, self.max_retries, exc)
            else:
                ctype = r.headers.get("Content-Type", "").lower()
                if r.status_code == 200 and expect_html and not ctype.startswith("text/html"):
                    soft_errors += 1
                    log.warning("Service-unavailable page (%s) for %s (try %d/%d)",
                                ctype or "no content type", url, soft_errors, self.soft_error_retries)
                    if soft_errors >= self.soft_error_retries:
                        self._consecutive_soft_failures += 1
                        if self._consecutive_soft_failures >= 3 and self._site_is_up():
                            # A page that normally works still loads: these are individually broken
                            # pages, not throttling. No pause.
                            log.info("Probe page loads fine: treating %s as a broken page, not throttling", url)
                            self._consecutive_soft_failures = 0
                        elif self._consecutive_soft_failures >= 3:
                            # Several different pages unavailable in a row: real throttling.
                            self.delay = min(self.delay * 1.5, self.max_delay)
                            log.warning("%d pages in a row unavailable: pausing %ds, delay now %.1fs",
                                        self._consecutive_soft_failures, self.throttle_pause, self.delay)
                            time.sleep(self.throttle_pause)
                        raise ServiceUnavailable(f"{url} returned the service-unavailable page "
                                                 f"{soft_errors} times")
                    time.sleep(20 * soft_errors + random.uniform(0, 5))
                    continue
                if r.status_code == 200:
                    self._consecutive_soft_failures = 0
                    self.delay = max(self.base_delay, self.delay * 0.97)  # recover slowly
                    return r
                if r.status_code in (429, 500, 502, 503, 504):
                    retry_after = r.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        backoff = max(backoff, float(retry_after))
                    self.delay = min(self.delay * 1.5, self.max_delay)
                    log.warning("HTTP %d on %s (attempt %d/%d)", r.status_code, url, attempt, self.max_retries)
                else:
                    r.raise_for_status()
            time.sleep(backoff + random.uniform(0, 2))
            backoff = min(backoff * 2, 300)
        raise RuntimeError(f"Giving up on {url} after {self.max_retries} attempts")


def parse_tr_date(text: str) -> dt.date:
    """'17 Temmuz 2021 Cumartesi' -> date(2021, 7, 17)."""
    parts = text.replace("\xa0", " ").split()
    if len(parts) < 3:
        raise ValueError(f"Unrecognised date: {text!r}")
    day, month_name, year = parts[0], parts[1], parts[2]
    month = TR_MONTHS.get(month_name.replace("I", "ı").replace("İ", "i").lower())
    if month is None:
        raise ValueError(f"Unknown Turkish month in {text!r}")
    return dt.date(int(year), month, int(day))


def parse_index(page: str, term: int, yy: int, base_url: str) -> list[Sitting]:
    sittings = []
    for m in ROW_RE.finditer(page):
        try:
            date = parse_tr_date(html.unescape(m.group("date")))
        except ValueError as exc:
            log.warning("Term %d/%d sitting %s: %s", term, yy, m.group("sess"), exc)
            continue
        sittings.append(Sitting(
            term_no=term, legislative_year=yy, session_no=int(m.group("sess")),
            session_date=date.isoformat(), status=html.unescape(m.group("status")).strip(),
            page_url=urljoin(base_url, html.unescape(m.group("href")))))
    return sittings


def dedupe_by_status(sittings: list[Sitting], preference: list[str]) -> list[Sitting]:
    rank = {s: i for i, s in enumerate(preference)}
    best: dict[tuple, Sitting] = {}
    for s in sittings:
        cur = best.get(s.key)
        if cur is None or rank.get(s.status, 99) < rank.get(cur.status, 99):
            best[s.key] = s
    dropped = len(sittings) - len(best)
    if dropped:
        log.info("Dropped %d duplicate listings (same sitting, less preferred status)", dropped)
    return sorted(best.values(), key=lambda s: s.key)


def decode_html(raw: bytes) -> tuple[str, str, int]:
    """Decode Word-exported HTML. Returns (text, encoding, n_replacement_chars)."""
    m = CHARSET_RE.search(raw[:5000])
    declared = m.group(1).decode("ascii", "ignore").lower() if m else "utf-8"
    candidates = [declared] + [e for e in ("utf-8", "windows-1254", "cp1252") if e != declared]
    best = None
    for enc in candidates:
        try:
            text = raw.decode(enc, errors="replace")
        except LookupError:
            continue
        bad = text.count("�")
        if best is None or bad < best[2]:
            best = (text, enc, bad)
        if bad == 0:
            break
    text, enc, bad = best
    # Some files declare windows-1252 but are encoded in windows-1254 (Turkish). Both decode
    # without errors; the giveaway is the six letters where the code pages differ: Turkish
    # ı ş İ Ş ğ Ğ appear as ý þ Ý Þ ð Ð, which do not occur in Turkish text.
    if enc.replace("cp", "windows-") == "windows-1252":
        mojibake = sum(text.count(c) for c in "ýþÝÞðÐ")
        if mojibake > 20:
            text, enc, bad = raw.decode("windows-1254", errors="replace"), "windows-1254 (declared 1252)", 0
    return text, enc, bad


def html_to_paragraphs(doc: str) -> str:
    """Convert Word HTML into one paragraph per line, preserving the transcript's own text."""
    doc = re.sub(r"(?is)<(script|style|xml|head)\b.*?</\1>", " ", doc)
    doc = re.sub(r"(?s)<!--.*?-->", " ", doc)
    blocks = re.split(r"(?i)</p>|<br[^>]*>|</h\d>|</tr>|</li>|</div>", doc)
    out = []
    for block in blocks:
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", block))
        text = INVISIBLE_RE.sub("", text.replace("\xa0", " "))
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            out.append(text)
    return "\n".join(out)


def is_misdecoded(text: str) -> bool:
    """Turkish text decoded with the wrong code page (ı ş İ ... shown as ý þ Ý ...)."""
    return sum(text.count(c) for c in "ýþÝÞðÐ") > 20


def load_done_keys(raw_dir: Path) -> set[tuple[int, int, int]]:
    done, redo = set(), set()
    for shard in sorted(raw_dir.glob("tbmm_term*.jsonl.gz")):
        try:
            with gzip.open(shard, "rt", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, 1):
                    try:
                        rec = json.loads(line)
                        key = (rec["term_no"], rec["legislative_year"], rec["session_no"])
                        if is_misdecoded(rec.get("raw_text", "")):
                            redo.add(key)  # stored before the code-page fix: download again
                            continue
                        done.add(key)
                    except (json.JSONDecodeError, KeyError):
                        log.warning("Skipping corrupt line %d in %s", line_no, shard.name)
        except (OSError, EOFError) as exc:  # truncated gzip member after a crash
            log.warning("Shard %s is truncated (%s); records before the damage are kept", shard.name, exc)
    redo -= done  # a corrected copy may already exist
    if redo:
        log.warning("%d stored sittings have code-page damage and will be downloaded again: %s",
                    len(redo), sorted(redo))
    return done


def append_record(raw_dir: Path, rec: dict) -> None:
    shard = raw_dir / f"tbmm_term{rec['term_no']:02d}.jsonl.gz"
    with gzip.open(shard, "at", encoding="utf-8") as fh:  # appends a new gzip member
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def discover(http: PoliteSession, cfg: dict, terms: list[int]) -> list[Sitting]:
    base = cfg["scrape"]["base_url"]
    max_yy = int(cfg["scrape"].get("max_legislative_years", 6))
    found: list[Sitting] = []
    for term in terms:
        for yy in range(1, max_yy + 1):
            url = f"{base}/Tutanaklar/DoneminTutanakMetinleri?Donem={term}&YasamaYili={yy}"
            try:
                page = http.get(url).text
            except Exception as exc:  # noqa: BLE001 - log and continue with other years
                log.error("Index %s failed: %s", url, exc)
                FAILED_INDEXES.append(url)
                continue
            rows = parse_index(page, term, yy, base)
            if not rows:
                log.debug("No sittings for term %d legislative year %d", term, yy)
                continue
            log.info("Term %d, legislative year %d: %d sittings listed", term, yy, len(rows))
            found.extend(rows)
    return found


def fetch_sitting(http: PoliteSession, s: Sitting, cfg: dict, html_dir: Path | None) -> dict:
    page = http.get(s.page_url).text
    m = HTML_LINK_RE.search(page) or ANY_HTML_LINK_RE.search(page)
    if not m:
        raise LookupError("no HTML transcript link on sitting page")
    s.html_url = html.unescape(m.group(1))
    raw = http.get(s.html_url).content
    text, enc, n_bad = decode_html(raw)
    raw_text = html_to_paragraphs(text)
    if n_bad:
        log.warning("%s: %d undecodable characters (encoding %s)", s.key, n_bad, enc)
    has_markers = bool(re.search(r"Açılma\s*Saati", raw_text)) and bool(re.search(r"Kapanma\s*Saati", raw_text))
    if "irleşim" not in raw_text and "İRLEŞİM" not in raw_text:
        raise ValueError(f"not a plenary transcript ({len(raw_text)} chars)")
    if len(raw_text) < 2000 and not has_markers:
        raise ValueError(f"transcript looks incomplete ({len(raw_text)} chars, no opening/closing markers)")
    if len(raw_text) < 8000:
        # Genuine short sittings exist (e.g. closed after one minute for lack of quorum).
        log.info("%s: short sitting (%d chars)", s.key, len(raw_text))
    if html_dir is not None:
        out = html_dir / f"{s.term_no:02d}" / f"{s.legislative_year}_{s.session_no:03d}.html.gz"
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out, "wb") as fh:
            fh.write(raw)
    date = dt.date.fromisoformat(s.session_date)
    return {
        "session_date": s.session_date,
        "year": date.year,
        "term_no": s.term_no,
        "session_no": s.session_no,
        "raw_text": raw_text,
        "legislative_year": s.legislative_year,
        "status": s.status,
        "page_url": s.page_url,
        "html_url": s.html_url,
        "encoding": enc,
        "n_chars": len(raw_text),
        "short_sitting": len(raw_text) < 8000,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "scraped_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def write_manifest(raw_dir: Path, sittings: list[Sitting], outcome: dict) -> None:
    path = raw_dir / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["term_no", "legislative_year", "session_no", "session_date", "status",
                    "page_url", "html_url", "outcome"])
        for s in sittings:
            w.writerow([s.term_no, s.legislative_year, s.session_no, s.session_date, s.status,
                        s.page_url, s.html_url or "", outcome.get(s.key, "pending")])


def to_parquet(raw_dir: Path) -> Path:
    import pandas as pd
    frames = []
    for shard in sorted(raw_dir.glob("tbmm_term*.jsonl.gz")):
        frames.append(pd.read_json(shard, lines=True, compression="gzip", dtype=False))
    if not frames:
        raise FileNotFoundError(f"No shards in {raw_dir}")
    df = pd.concat(frames, ignore_index=True)
    bad = df.raw_text.map(is_misdecoded)
    if bad.any():
        log.warning("Dropping %d mis-decoded copies (corrected copies are kept)", int(bad.sum()))
    df = df[~bad].drop_duplicates(["term_no", "legislative_year", "session_no"], keep="last")
    df = df.sort_values(["session_date", "term_no", "session_no"])
    out = raw_dir / "tbmm_transcripts.parquet"
    df.to_parquet(out, index=False)
    return out


# ------------------------------------------------------------------------------------------
# Sample verification (--verify-samples)
# ------------------------------------------------------------------------------------------

# (term, legislative years to search, acceptable calendar years)
SAMPLE_TARGETS = [
    (21, [2, 3], {2000}),
    (28, [2, 3, 4], {2024, 2025}),
]
MOJIBAKE_RE = re.compile(r"Ã[\x80-\xbfœžŸ¼½¾§¶]|Ä[±Ÿž°]|Å[Ÿž]|â€[™œ\x9d“”˜¦]|�")
STAGE_RE = re.compile(r"\([^()]*(?:alkış|Gürültü|Mikrofon|sıralarından)[^()]*\)", re.I)


def candidate_sittings(sittings: list[Sitting], years: set[int]) -> list[Sitting]:
    """Mid-year printed/full sittings first (opening sittings of a term are oath ceremonies),
    ordered outward from the middle of the year so retries stay representative."""
    cands = [s for s in sittings if int(s.session_date[:4]) in years and s.session_no > 5]
    pref = [s for s in cands if s.status in ("Basılmış", "Tam")] or cands
    pref.sort(key=lambda s: s.session_date)
    mid = len(pref) // 2
    order = sorted(range(len(pref)), key=lambda i: abs(i - mid))
    return [pref[i] for i in order]


def quality_checks(raw_text: str) -> dict:
    """Heuristics that catch encoding and extraction failures before full ingestion."""
    paras = raw_text.split("\n")
    opens = [i for i, p in enumerate(paras) if re.search(r"Açılma\s*Saati", p)]
    closes = [i for i, p in enumerate(paras) if re.search(r"Kapanma\s*Saati", p)]
    body = paras[opens[0]:closes[-1] + 1] if opens and closes and closes[-1] > opens[0] else []
    speakers = [p for p in body if SPEAKER_LINE_RE.match(p)]
    tr_chars = sum(raw_text.count(c) for c in "ğışçöüĞİŞÇÖÜ")
    letters = sum(c.isalpha() for c in raw_text) or 1
    checks = {
        "n_chars": len(raw_text),
        "n_paragraphs": len(paras),
        "replacement_chars": raw_text.count("�"),
        "mojibake_hits": len(MOJIBAKE_RE.findall(raw_text)),
        "soft_hyphens_left": raw_text.count("­"),
        "html_tags_left": len(re.findall(r"<[a-zA-Z/][^>]{0,80}>", raw_text)),
        "entities_left": len(re.findall(r"&(?:#\d+|#x[0-9a-f]+|[a-z]+);", raw_text, re.I)),
        "turkish_char_ratio": round(tr_chars / letters, 4),
        "has_opening_marker": bool(opens),
        "has_closing_marker": bool(closes),
        "n_sessions_opened": len(opens),
        "n_speaker_turns": len(speakers),
        "n_chair_turns": sum(p.startswith("BAŞKAN") for p in speakers),
        "n_stage_directions": len(STAGE_RE.findall(raw_text)),
        "max_paragraph_len": max((len(p) for p in paras), default=0),
    }
    problems = []
    if checks["replacement_chars"] or checks["mojibake_hits"]:
        problems.append("encoding damage (replacement characters or mojibake)")
    if checks["soft_hyphens_left"]:
        problems.append("soft hyphens not removed")
    if checks["html_tags_left"] or checks["entities_left"]:
        problems.append("HTML tags or entities left in text")
    if checks["turkish_char_ratio"] < 0.03:
        problems.append("too few Turkish letters (wrong decoding?)")
    if not (checks["has_opening_marker"] and checks["has_closing_marker"]):
        problems.append("Açılma/Kapanma Saati markers missing")
    if checks["n_speaker_turns"] < 10:
        problems.append("fewer than 10 speaker turns detected")
    checks["problems"] = problems
    checks["ok"] = not problems
    return checks


def first_speech_excerpt(raw_text: str, n_turns: int = 3, max_chars: int = 700) -> list[str]:
    """First non-chair speaker turns after the opening marker, for eyeballing."""
    paras = raw_text.split("\n")
    start = next((i for i, p in enumerate(paras) if re.search(r"Açılma\s*Saati", p)), 0)
    out = []
    for i in range(start, len(paras)):
        p = paras[i]
        if (SPEAKER_LINE_RE.match(p) and not p.startswith(("BAŞKAN", "KÂTİP", "KATİP"))
                and not re.match(r"^[IVXLC]+\s*\.", p) and len(p) > 150):
            turn = [p]
            for q in paras[i + 1:i + 6]:
                if SPEAKER_LINE_RE.match(q):
                    break
                turn.append(q)
            out.append(" ".join(turn)[:max_chars])
            if len(out) == n_turns:
                break
    return out


def verify_samples(http: PoliteSession, cfg: dict, raw_dir: Path) -> int:
    """Download and parse one Term 21 (2000) and one Term 28 (2024/25) sitting; report quality.
    Nothing is written to the ingestion shards."""
    base = cfg["scrape"]["base_url"]
    out_dir = raw_dir / "sample_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for term, yys, years in SAMPLE_TARGETS:
        listed: list[Sitting] = []
        for yy in yys:
            url = f"{base}/Tutanaklar/DoneminTutanakMetinleri?Donem={term}&YasamaYili={yy}"
            try:
                listed += parse_index(http.get(url).text, term, yy, base)
            except Exception as exc:  # noqa: BLE001
                log.error("Index %s failed: %s", url, exc)
        s = rec = None
        tried = []
        for cand in candidate_sittings(listed, years)[:5]:
            try:
                r = fetch_sitting(http, cand, cfg, html_dir=None)
            except Exception as exc:  # noqa: BLE001
                log.warning("Term %d sitting %d (%s) failed: %s", term, cand.session_no, cand.session_date, exc)
                tried.append(f"{cand.session_date}: {exc!r}")
                continue
            if quality_checks(r["raw_text"])["n_speaker_turns"] < 10:
                log.info("Term %d sitting %d (%s) is too short to be a useful sample (%d chars); trying another",
                         term, cand.session_no, cand.session_date, r["n_chars"])
                tried.append(f"{cand.session_date}: short sitting ({r['n_chars']} chars)")
                continue
            s, rec = cand, r
            break
        if s is None:
            log.error("Term %d: no usable sitting found in %s", term, sorted(years))
            report.append({"term_no": term, "ok": False, "problems": ["no usable sitting found"] + tried})
            continue
        log.info("Term %d sample: sitting %d of legislative year %d (%s, %s)",
                 term, s.session_no, s.legislative_year, s.session_date, s.status)
        checks = quality_checks(rec["raw_text"])
        stem = f"term{term:02d}_{s.session_date}_sitting{s.session_no:03d}"
        (out_dir / f"{stem}.txt").write_text(rec["raw_text"], encoding="utf-8")
        excerpt = first_speech_excerpt(rec["raw_text"])
        report.append({"term_no": term, "legislative_year": s.legislative_year, "session_no": s.session_no,
                       "session_date": s.session_date, "status": s.status, "html_url": rec["html_url"],
                       "encoding": rec["encoding"], **checks, "speech_excerpt": excerpt,
                       "text_file": str(out_dir / f"{stem}.txt")})

    (out_dir / "sample_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    for r in report:
        verdict = "PASS" if r.get("ok") else "FAIL"
        print(f"[{verdict}] Term {r['term_no']}  {r.get('session_date', '?')}  sitting {r.get('session_no', '?')}  "
              f"({r.get('status', '')}, encoding {r.get('encoding', '?')})")
        if "n_chars" in r:
            print(f"   {r['n_chars']:,} chars | {r['n_paragraphs']:,} paragraphs | "
                  f"{r['n_speaker_turns']} speaker turns ({r['n_chair_turns']} chair) | "
                  f"{r['n_sessions_opened']} session(s) opened | {r['n_stage_directions']} stage directions")
            print(f"   replacement chars {r['replacement_chars']} | mojibake {r['mojibake_hits']} | "
                  f"soft hyphens {r['soft_hyphens_left']} | tags {r['html_tags_left']} | "
                  f"entities {r['entities_left']} | Turkish-letter ratio {r['turkish_char_ratio']}")
        for p in r.get("problems", []):
            print(f"   ! {p}")
        for i, ex in enumerate(r.get("speech_excerpt", []), 1):
            print(f"   excerpt {i}: {ex[:300]}{'…' if len(ex) > 300 else ''}")
        print()
    print(f"Full texts and sample_report.json in {out_dir}")
    print("=" * 78)
    return 0 if report and all(r.get("ok") for r in report) else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--terms", type=int, nargs="*", help="override scrape.terms")
    ap.add_argument("--limit", type=int, default=None, help="max sittings to download (testing)")
    ap.add_argument("--contact", default=None, help="contact e-mail added to the User-Agent")
    ap.add_argument("--dry-run", action="store_true", help="list sittings, download nothing")
    ap.add_argument("--to-parquet", action="store_true", help="consolidate shards into Parquet")
    ap.add_argument("--verify-samples", action="store_true",
                    help="download and check one Term 21 (2000) and one Term 28 (2024/25) sitting, then exit")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "00_scrape", args.verbose)
    raw_dir = path_of(cfg, "raw_dir")
    if args.verify_samples:
        return verify_samples(PoliteSession(cfg, args.contact), cfg, raw_dir)
    html_dir = path_of(cfg, "raw_html_dir") if cfg["scrape"].get("keep_raw_html", True) else None
    y0, y1 = cfg["period"]["start_year"], cfg["period"]["end_year"]
    terms = args.terms or cfg["scrape"]["terms"]

    http = PoliteSession(cfg, args.contact)
    sittings = discover(http, cfg, terms)
    sittings = dedupe_by_status(sittings, cfg["scrape"].get("status_preference", []))
    sittings = [s for s in sittings if y0 <= int(s.session_date[:4]) <= y1]
    log.info("%d sittings within %d-%d", len(sittings), y0, y1)

    done = load_done_keys(raw_dir)
    todo = [s for s in sittings if s.key not in done]
    # Sittings that failed in earlier runs go last: many are permanently broken pages.
    failed_before = set()
    if (raw_dir / "failed.jsonl").exists():
        for line in (raw_dir / "failed.jsonl").open(encoding="utf-8"):
            try:
                d = json.loads(line)
                failed_before.add((d["term_no"], d["legislative_year"], d["session_no"]))
            except (json.JSONDecodeError, KeyError):
                continue
    todo.sort(key=lambda s: s.key in failed_before)  # stable: keeps chronological order otherwise
    if failed_before & {s.key for s in todo}:
        log.info("%d previously failed sittings will be retried at the end", len(failed_before & {s.key for s in todo}))
    log.info("%d already downloaded, %d to fetch", len(sittings) - len(todo), len(todo))
    if args.limit is not None:
        todo = todo[: args.limit]

    outcome = {s.key: "done" for s in sittings if s.key in done}
    if args.dry_run:
        write_manifest(raw_dir, sittings, outcome)
        log.info("Dry run: manifest written, nothing downloaded")
        return 0

    n_ok = n_fail = 0
    try:
        for i, s in enumerate(todo, 1):
            try:
                rec = fetch_sitting(http, s, cfg, html_dir)
                append_record(raw_dir, rec)
                outcome[s.key] = "done"
                n_ok += 1
                log.info("[%d/%d] term %d yy %d sitting %d (%s): %d chars",
                         i, len(todo), s.term_no, s.legislative_year, s.session_no,
                         s.session_date, rec["n_chars"])
            except Exception as exc:  # noqa: BLE001 - record and continue
                n_fail += 1
                outcome[s.key] = f"failed: {type(exc).__name__}"
                log.error("Sitting %s failed: %s", s.key, exc)
                with (raw_dir / "failed.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({**asdict(s), "error": repr(exc)}, ensure_ascii=False) + "\n")
    except KeyboardInterrupt:
        log.warning("Interrupted; progress so far is saved and will be resumed next run")
    finally:
        write_manifest(raw_dir, sittings, outcome)
        log.info("Finished: %d downloaded, %d failed", n_ok, n_fail)
        if FAILED_INDEXES:
            log.error("Discovery incomplete: %d index pages failed (%s). Re-run to pick up their sittings.",
                      len(FAILED_INDEXES), "; ".join(FAILED_INDEXES))

    if args.to_parquet:
        log.info("Wrote %s", to_parquet(raw_dir))
    return 0 if n_fail == 0 and not FAILED_INDEXES else 2


if __name__ == "__main__":
    sys.exit(main())
