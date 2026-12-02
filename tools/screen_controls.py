#!/usr/bin/env python3
"""Screen candidate control lemmas for neutrality in the TBMM corpus.

A control lemma should be an everyday noun whose meaning is not expected to change and that is not
used mainly in political metaphors, idioms or procedural formulas. For every candidate this script
reports, on the cleaned MP turns of data/interim/turns.parquet:

  n_kept              occurrences after the proper-noun / template rules of 01 (EntityMatcher)
  band                frequency band, mirroring set A: >40k | 10-40k | 3-10k | 1-3k | <1k
  cv                  year-to-year coefficient of variation of the per-million frequency, 2000-2025
  cap_share           capitalised mid-sentence share (name-likeness)
  left_top3/right_top3 share of occurrences whose nearest content word on that side is one of the
                      3 most frequent ones (5-letter stems): catches 'bütçe kalemi', 'göz ardı'
  trigram_top10       share covered by the 10 most frequent (previous word, next word) contexts
  top_form_share      share of the most frequent inflected form ('ayakta', 'akşamlar')
  procedural_share    share in time / greeting / voting formulas
  ab_cooc_ratio       sentences with a set-A/B word, relative to the corpus rate (information only)

Matching is rule-based (lsc_common.generate_forms), without the Zemberek check of 01, so
homographs inflate counts and CV; the KWIC sample shows them.

Outputs in results/controls/: control_screening.csv and control_kwic.html (local review file).
"""
from __future__ import annotations

import argparse
import heapq
import html
import importlib
import json
import math
import re
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lsc_common import (EntityMatcher, extraction_lemmas, generate_forms, iter_words,  # noqa: E402
                        load_config, match_key, normalize_tr, path_of, setup_logging, split_sentences)

_mining = importlib.import_module("06_text_mining")
coll_key, load_turns, chunks_by_sitting, bounded_map, mining_units = (
    _mining.coll_key, _mining.load_turns, _mining.chunks_by_sitting, _mining.bounded_map, _mining.mining_units)

# The controls used before screening, then new everyday nouns (objects, household, nature, food,
# animals, clothing, body). Words already in set A or set B are dropped automatically.
CANDIDATES = """
göz saat ayak kapı kitap akşam kalem kağıt araba duvar renk pencere kahve
masa sandalye bardak tabak kaşık çatal bıçak fincan tencere tepsi sepet kutu çanta şemsiye anahtar
kilit düğme ayna lamba halı yastık battaniye perde havlu sabun mum cam merdiven oda mutfak banyo
balkon bahçe çatı bina sokak
çiçek kedi köpek kuş balık arı inek tavuk
elma portakal üzüm ekmek peynir yumurta süt çay şeker
gömlek ceket ayakkabı şapka elbise palto çorap
deniz göl nehir dağ kum bulut yağmur rüzgâr orman
resim şarkı türkü mektup zarf fotoğraf film oyun top bisiklet otobüs tren gemi
kulak burun diş saç omuz kalp
""".split()

PROCEDURAL_RE = re.compile(
    r"\bsaat \d|\b\d{1,2}[.:]\d\d\b|diliyorum|selamlıyorum|saygılarımı sunuyorum|saygıyla selamlarım"
    r"|\boy\w* reng|oylarınıza|kabul edenler|kabul etmeyenler|ara veriyorum|birleşimi kapatıyorum")

_W: dict = {}


def _init_worker(cfg: dict, gazetteer: dict, index: dict, ab_forms: set) -> None:
    _W.update(index=index, ab_forms=ab_forms, own={lem: generate_forms(lem) for lem in set(index.values())},
              matcher=EntityMatcher(cfg, gazetteer, set(index)))


def _neighbour(keys: list, i: int, step: int, own: set) -> str | None:
    j = i + step
    for _ in range(3):
        if j < 0 or j >= len(keys):
            return None
        if keys[j] not in own:
            ck = coll_key(keys[j])
            if ck is not None:
                return ck
        j += step
    return None


def process_chunk(rows: list[dict]) -> dict:
    index, ab_forms, own = _W["index"], _W["ab_forms"], _W["own"]
    r_ = defaultdict(Counter)   # name -> Counter
    kwic: dict = defaultdict(list)
    seen, sitting = Counter(), None
    for r in rows:
        if r["sitting_id"] != sitting:
            sitting, seen = r["sitting_id"], Counter()
        year = int(r["year"])
        for sp in split_sentences(r["text"] or ""):
            key = re.sub(r"\W+", " ", normalize_tr(sp.text)).strip()
            seen[key] += 1
            if seen[key] > 1 and len(key) > 30:
                continue
            words = list(iter_words(sp.text))
            keys = [match_key(w.text) for w in words]
            r_["tokens"][year] += len(words)
            r_["corpus"]["sentences"] += 1
            ab_here = {k for k in keys if k in ab_forms}
            r_["corpus"]["ab_sentences"] += bool(ab_here)
            hits = [(i, index[k]) for i, k in enumerate(keys) if k in index]
            if not hits:
                continue
            se = _W["matcher"].analyse(sp.text)
            procedural = bool(PROCEDURAL_RE.search(normalize_tr(sp.text)))
            for i, lem in hits:
                w = words[i]
                _, action = _W["matcher"].lookup(se, sp.text, w.start, w.end, lem)
                if action == "exclude":
                    r_["excluded"][lem] += 1
                    continue
                r_["count"][(lem, year)] += 1
                r_["n"][lem] += 1
                r_["cap"][lem] += i > 0 and w.text[:1].isupper()
                r_["proc"][lem] += procedural
                r_["ab"][lem] += bool(ab_here - own[lem])
                r_["form"][(lem, keys[i])] += 1
                lt, rt = _neighbour(keys, i, -1, own[lem]), _neighbour(keys, i, 1, own[lem])
                if lt:
                    r_["left"][(lem, lt)] += 1
                if rt:
                    r_["right"][(lem, rt)] += 1
                r_["tri"][(lem, keys[i - 1] if i > 0 else "<s>", keys[i + 1] if i + 1 < len(keys) else "</s>")] += 1
                # deterministic random sample: the 30 sentences with the smallest CRC per lemma
                a0 = max(0, w.start - 250)
                item = (-zlib.crc32(sp.text.encode()), year, sp.text[a0:a0 + 500], w.start - a0, w.end - a0)
                if len(kwic[lem]) < 30:
                    heapq.heappush(kwic[lem], item)
                elif item > kwic[lem][0]:
                    heapq.heapreplace(kwic[lem], item)
    return {"counters": r_, "kwic": kwic}


def top_share(counter: Counter, lem: str, n_top: int, total: int) -> tuple[float, list]:
    vals = sorted(((v, k) for k, v in counter.items() if k[0] == lem), reverse=True)[:n_top]
    return (sum(v for v, _ in vals) / total if total else float("nan")), vals


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="only the first N sittings (test)")
    ap.add_argument("--candidates", nargs="*", default=None, help="screen these lemmas instead of CANDIDATES")
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. _round2)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "screen_controls", args.verbose)
    import pandas as pd

    # Candidate form index; forms shared with another candidate or with a set-A/B word are dropped.
    candidates = args.candidates or CANDIDATES
    b_units, _ = mining_units(cfg)
    old_controls = {normalize_tr(c) for c in cfg.get("controls", [])}
    ab_lemmas = (set(extraction_lemmas(cfg)) - old_controls) | {w for w in b_units if " " not in w}
    ab_forms = set().union(*(generate_forms(w) for w in ab_lemmas))
    cands = [c for c in dict.fromkeys(normalize_tr(c) for c in candidates) if c not in ab_lemmas]
    dropped = [c for c in candidates if normalize_tr(c) in ab_lemmas]
    if dropped:
        log.info("Dropped (already in set A/B): %s", ", ".join(dropped))
    owner = defaultdict(set)
    for c in cands:
        for f in generate_forms(c):
            owner[f].add(c)
    index = {f: next(iter(o)) for f, o in owner.items() if len(o) == 1 and f not in ab_forms}
    log.info("%d candidates, %d forms (%d ambiguous forms dropped)", len(cands), len(index),
             sum(1 for f, o in owner.items() if len(o) > 1 or f in ab_forms))

    gz_path = path_of(cfg, "interim_dir") / "name_gazetteer.json"
    gazetteer = json.loads(gz_path.read_text(encoding="utf-8")) if gz_path.exists() else {}
    df = load_turns(cfg, args.limit)
    log.info("%d turns in %d sittings", len(df), df.sitting_id.nunique())
    total = defaultdict(Counter)
    kwic: dict = defaultdict(list)
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(cfg, gazetteer, index, ab_forms)) as ex:
        for done, res in enumerate(bounded_map(ex, process_chunk, chunks_by_sitting(df, 200), 2 * args.workers), 1):
            for name, c in res["counters"].items():
                total[name].update(c)
            for lem, items in res["kwic"].items():
                for it in items:
                    if len(kwic[lem]) < 30:
                        heapq.heappush(kwic[lem], it)
                    elif it > kwic[lem][0]:
                        heapq.heapreplace(kwic[lem], it)
            if done % 20 == 0:
                log.info("%d chunks done", done)
    del df

    tok = total["tokens"]
    years = [y for y in sorted(tok) if y <= 2025]
    ab_rate = total["corpus"]["ab_sentences"] / max(1, total["corpus"]["sentences"])
    rows = []
    for lem in cands:
        n = total["n"][lem]
        if n == 0:
            rows.append({"lemma": lem, "n_kept": 0})
            continue
        pm = [total["count"][(lem, y)] / tok[y] * 1e6 for y in years]
        mean = sum(pm) / len(pm)
        cv = math.sqrt(sum((x - mean) ** 2 for x in pm) / (len(pm) - 1)) / mean if mean and len(pm) > 1 else float("nan")
        lt, lv = top_share(total["left"], lem, 3, n)
        rt, rv = top_share(total["right"], lem, 3, n)
        tri, triv = top_share(total["tri"], lem, 10, n)
        tf, tfv = top_share(total["form"], lem, 1, n)
        band = ">40k" if n > 40000 else "10-40k" if n > 10000 else "3-10k" if n > 3000 else "1-3k" if n >= 1000 else "<1k"
        rows.append({
            "lemma": lem, "old_control": lem in old_controls,
            "n_kept": n, "n_excluded": total["excluded"][lem], "band": band, "cv": round(cv, 3),
            "years_lt50": sum(1 for y in years if total["count"][(lem, y)] < 50),
            "cap_share": round(total["cap"][lem] / n, 3),
            "left_top3": round(lt, 3), "left_top": " ".join(f"{k[1]}({v})" for v, k in lv),
            "right_top3": round(rt, 3), "right_top": " ".join(f"{k[1]}({v})" for v, k in rv),
            "trigram_top10": round(tri, 3),
            "top_trigrams": " | ".join(f"{k[1]} _ {k[2]} ({v})" for v, k in triv[:5]),
            "top_form": tfv[0][1][1] if tfv else "", "top_form_share": round(tf, 3),
            "procedural_share": round(total["proc"][lem] / n, 3),
            "ab_cooc_ratio": round(total["ab"][lem] / n / ab_rate, 2) if ab_rate else None,
        })
    out = pd.DataFrame(rows)
    th = cfg.get("control_screening", {}) or {}
    lim = {"cv": th.get("max_cv", 0.33), "cap_share": th.get("max_cap_share", 0.10),
           "formulaic": th.get("max_neighbour_top3", 0.15), "procedural_share": th.get("max_procedural", 0.05),
           "n_kept": th.get("min_count", 1000)}
    out["formulaic"] = out[["left_top3", "right_top3"]].max(axis=1)
    out["pass_freq"] = out.n_kept >= lim["n_kept"]
    out["pass_cv"] = out.cv <= lim["cv"]
    out["pass_name"] = out.cap_share <= lim["cap_share"]
    out["pass_formulaic"] = out.formulaic <= lim["formulaic"]
    out["pass_procedural"] = out.procedural_share <= lim["procedural_share"]
    flags = ["pass_freq", "pass_cv", "pass_name", "pass_formulaic", "pass_procedural"]
    out["pass_all"] = out[flags].all(axis=1)
    out = out.sort_values(["pass_all", "n_kept"], ascending=[False, False])
    res_dir = path_of(cfg, "results_dir") / "controls"
    res_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(res_dir / f"control_screening{args.tag}.csv", index=False)
    write_html(out, kwic, lim, res_dir / f"control_kwic{args.tag}.html")
    log.info("Thresholds: %s", lim)
    log.info("Passing all criteria (%d): %s", int(out.pass_all.sum()), ", ".join(out[out.pass_all].lemma))
    cols = ["lemma", "old_control", "n_kept", "band", "cv", "cap_share", "formulaic", "trigram_top10",
            "procedural_share", "ab_cooc_ratio", "pass_all"]
    log.info("\n%s", out[cols].to_string(index=False))
    log.info("Wrote %s and control_kwic%s.html", res_dir / f"control_screening{args.tag}.csv", args.tag)
    return 0


def write_html(out, kwic: dict, lim: dict, path: Path) -> None:
    def mark(text: str, a: int, b: int) -> str:
        return html.escape(text[:a]) + "<mark>" + html.escape(text[a:b]) + "</mark>" + html.escape(text[b:])

    parts = ["<!doctype html><meta charset='utf-8'><title>Control screening</title>",
             "<style>body{font:14px system-ui;margin:16px;max-width:1100px}table{border-collapse:collapse}"
             "td,th{border:1px solid #ccc;padding:3px 6px}.f{background:#fdd}.p{background:#dfd}"
             "mark{background:#ff9}details{margin:8px 0}li{margin:2px 0}</style>",
             "<h1>Control candidates: TBMM 2000–2026</h1>",
             f"<p>Thresholds: {html.escape(json.dumps(lim, ensure_ascii=False))}. Red = fails. "
             "Each candidate lists 30 random sentences (deterministic sample).</p><table><tr>"
             "<th>lemma</th><th>old</th><th>n</th><th>band</th><th>CV</th><th>caps</th><th>formulaic</th>"
             "<th>procedural</th><th>A/B co-occ.</th><th>left / right neighbours</th></tr>"]
    for r in out.itertuples():
        if not r.n_kept:
            continue
        c = lambda ok: "p" if ok else "f"  # noqa: E731
        parts.append(f"<tr><td><a href='#{html.escape(r.lemma)}'>{html.escape(r.lemma)}</a></td>"
                     f"<td>{'✓' if r.old_control else ''}</td><td class={c(r.pass_freq)}>{r.n_kept}</td>"
                     f"<td>{r.band}</td><td class={c(r.pass_cv)}>{r.cv}</td><td class={c(r.pass_name)}>{r.cap_share}</td>"
                     f"<td class={c(r.pass_formulaic)}>{r.formulaic}</td><td class={c(r.pass_procedural)}>{r.procedural_share}</td>"
                     f"<td>{r.ab_cooc_ratio}</td><td>{html.escape(r.left_top)} / {html.escape(r.right_top)}</td></tr>")
    parts.append("</table>")
    for r in out.itertuples():
        if not r.n_kept:
            continue
        items = sorted(kwic.get(r.lemma, []), key=lambda t: t[1])
        parts.append(f"<details id='{html.escape(r.lemma)}'><summary><b>{html.escape(r.lemma)}</b> "
                     f"({r.n_kept}; top contexts: {html.escape(r.top_trigrams)})</summary><ol>")
        parts += [f"<li>{y}: {mark(s, a, b)}</li>" for _, y, s, a, b in items]
        parts.append("</ol></details>")
    path.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
