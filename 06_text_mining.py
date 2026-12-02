#!/usr/bin/env python3
"""06 - Text mining for word set B (and frequencies of set A): counts, trends, collocations, relations.

Set B (config.mining.families) is not analysed for meaning change. This stage measures, for every
year 2000-2026, how often each family and member occurs, which words it travels with, and how
strongly it is associated with the other families and with the set-A lemmas.

Input:  interim_dir/turns.parquet (cleaned MP turns written by 01)
Rules shared with 01 (lsc_common):
  * honorific formulas are reduced ("aziz milletimiz" -> "milletimiz"), not dropped
  * occurrences inside proper nouns or procedural templates are dropped (EntityMatcher)
  * sentences repeated within a sitting (more than 30 characters) are counted once
  * set B multi-word expressions are matched longest first (PhraseMatcher), so a token is never
    counted for both 'enerji' and 'yenilenebilir enerji'

Outputs (results_dir/mining/)
-----------------------------
mining_counts.parquet / .csv   year x set x family x member x role x party: count, per million
                               speech tokens, turns mentioning it, share of turns; member '*' is
                               the family total; role/party 'all' rows are the marginals
mining_trends.csv              per family and member (role=all, party=all): Mann-Kendall tau and p,
                               Theil-Sen slope (per million tokens per year), Benjamini-Hochberg q,
                               years outside the 95% band of a quadratic trend (peaks / troughs);
                               also computed without config.mining.partial_years
mining_collocations.csv        per node (set-B family or set-A family) and period (legislative term
                               or 'all'): collocates within +-window tokens of the same sentence,
                               Log Ratio and log-likelihood G2 with Sidak-corrected significance
                               (Mueller & Mell 2022). Collocates are grouped by their first five
                               letters (fixed-prefix stemming for Turkish, Can et al. 2008); the most
                               frequent full form is shown.
mining_relations.csv           sentence-level co-occurrence of units (set-A lemmas, set-B families)
                               per period and pooled: counts, PMI and NPMI (A x B, B x B, A x A)
mining_qa.json                 exclusions by reason and unit, examples
mining_report.md               summary

Usage
-----
  python 06_text_mining.py                 # all turns, CPUs - 1 workers (max 12)
  python 06_text_mining.py --limit 200     # first 200 sittings (test)
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lsc_common import (
    TR_STOPWORDS, EntityMatcher, HonorificReducer, PhraseMatcher, atomic_write_parquet, generate_forms,
    iter_words, load_config, match_key, normalize_tr, path_of, setup_logging, split_sentences, timed,
)

log = logging.getLogger("tbmm_lsc")

STEM_LEN = 5          # fixed-prefix stemming of collocates
_ALPHA_RE = re.compile(r"^[^\W\d_]+$")
_W: dict = {}         # worker state


# ==========================================================================================
# Units
# ==========================================================================================


def mining_units(cfg: dict) -> tuple[dict, dict]:
    """(set-B units, set-A units) as {surface spec: (family, member)} for PhraseMatcher."""
    b_units = {}
    for fam, spec in (cfg.get("mining") or {}).get("families", {}).items():
        for w in list(spec.get("lemmas", []) or []) + list(spec.get("phrases", []) or []):
            b_units[normalize_tr(w)] = (fam, normalize_tr(w))
    a_units = {lem: (fam, lem) for lem, fam in cfg["targets"].items()}
    return b_units, a_units


def node_forms(units: dict) -> dict[str, set]:
    """Per family: every word form belonging to the family itself (excluded as its own collocate)."""
    out: dict[str, set] = defaultdict(set)
    for spec, (fam, _) in units.items():
        words = spec.split()
        out[fam] |= generate_forms(words[-1])
        out[fam] |= set(words[:-1])
    return out


def canon_party(p) -> str:
    if not p:
        return "unknown"
    p = str(p).upper().replace("PARTI", "PARTİ").replace("İ̇", "İ")
    return re.sub(r"\s+", " ", p).strip()


def coll_key(key: str) -> str | None:
    """Collocate key: alphabetic, longer than 2 letters, not a stopword; first STEM_LEN letters."""
    if len(key) <= 2 or key in TR_STOPWORDS or not _ALPHA_RE.match(key):
        return None
    return key[:STEM_LEN]


# ==========================================================================================
# Pass 1: counts, collocation windows, relations (workers)
# ==========================================================================================


def _init_worker(cfg: dict, gazetteer: dict) -> None:
    b_units, a_units = mining_units(cfg)
    pm_b, pm_a = PhraseMatcher(b_units), PhraseMatcher(a_units)
    forms = set(pm_b.single) | set(pm_a.single)
    for _, heads, _ in pm_b.phrases:
        forms |= heads
    _W.update(cfg=cfg, pm_b=pm_b, pm_a=pm_a, matcher=EntityMatcher(cfg, gazetteer, forms),
              reducer=HonorificReducer(cfg), window=int(cfg["mining"].get("window", 5)),
              nforms={"B": node_forms(b_units), "A": node_forms(a_units)})


def _hit_excluded(se, sentence: str, words: list, hit: tuple) -> str | None:
    """Entity/template reason if any word of the hit lies inside an excluded span."""
    i0, i1, _, member = hit
    lemma = member.split()[-1]
    for w in words[i0:i1]:
        name, action = _W["matcher"].lookup(se, sentence, w.start, w.end, lemma)
        if action == "exclude":
            return name
    return None


def process_chunk(rows: list[dict]) -> dict:
    """rows: turns of whole sittings, ordered by sitting and turn."""
    win = _W["window"]
    counts, turns_mention, tokens, turns_n = Counter(), Counter(), Counter(), Counter()
    excluded, examples = Counter(), []
    coll: dict = defaultdict(Counter)          # (set, family, term) -> Counter(stem)
    coll_n: Counter = Counter()                # (set, family, term) -> window tokens
    forms_seen: dict = defaultdict(Counter)    # stem -> Counter(full form) (sampled)
    rel_unit: Counter = Counter()              # (term, unit)
    rel_pair: Counter = Counter()              # (term, unit_a, unit_b)
    rel_n: Counter = Counter()                 # term -> sentences
    stats = Counter()
    seen: Counter = Counter()
    sitting = None
    for r in rows:
        if r["sitting_id"] != sitting:
            sitting, seen = r["sitting_id"], Counter()
            stats["sittings"] += 1
        year, term = int(r["year"]), int(r["term_no"])
        role, party = r["role"] or "unknown", canon_party(r["party_guess"])
        text, removals = _W["reducer"](r["text"] or "")
        stats["honorifics_reduced"] += len(removals)
        turns_n[(year, role, party)] += 1
        mentioned = set()
        for sp in split_sentences(text):
            key = re.sub(r"\W+", " ", normalize_tr(sp.text)).strip()
            seen[key] += 1
            if seen[key] > 1 and len(key) > 30:
                stats["duplicate_sentences_skipped"] += 1
                continue
            words = list(iter_words(sp.text))
            keys = [match_key(w.text) for w in words]
            tokens[(year, role, party)] += len(words)
            rel_n[term] += 1
            hits = [("B", h) for h in _W["pm_b"].match(keys)] + [("A", h) for h in _W["pm_a"].match(keys)]
            if not hits:
                continue
            se = _W["matcher"].analyse(sp.text)
            units = set()
            for st, h in hits:
                fam, member = h[2], h[3]
                reason = _hit_excluded(se, sp.text, words, h)
                if reason:
                    excluded[(st, fam, member, reason)] += 1
                    if len(examples) < 400 and excluded[(st, fam, member, reason)] <= 2:
                        examples.append((st, fam, member, reason, sp.text[:300]))
                    continue
                counts[(year, st, fam, member, role, party)] += 1
                mentioned.add((st, fam, member))
                units.add(f"{st}:{member if st == 'A' else fam}")
                # collocation window around the hit (A nodes = A families)
                lo, hi = max(0, h[0] - win), min(len(keys), h[1] + win)
                own = _W["nforms"][st][fam]
                ctr = coll[(st, fam, term)]
                n_w = 0
                for j in itertools.chain(range(lo, h[0]), range(h[1], hi)):
                    k = keys[j]
                    if k in own:
                        continue
                    ck = coll_key(k)
                    if ck is None:
                        continue
                    ctr[ck] += 1
                    n_w += 1
                    fs = forms_seen[ck]
                    if len(fs) < 30 or k in fs:
                        fs[k] += 1
                coll_n[(st, fam, term)] += n_w
            for u in units:
                rel_unit[(term, u)] += 1
            for a, b in itertools.combinations(sorted(units), 2):
                rel_pair[(term, a, b)] += 1
        for st, fam, member in mentioned:
            turns_mention[(year, st, fam, member, role, party)] += 1
    return {"counts": counts, "turns_mention": turns_mention, "tokens": tokens, "turns_n": turns_n,
            "excluded": excluded, "examples": examples, "coll": dict(coll), "coll_n": coll_n,
            "forms": dict(forms_seen), "rel_unit": rel_unit, "rel_pair": rel_pair, "rel_n": rel_n,
            "stats": stats}


# ==========================================================================================
# Pass 2: corpus frequency of collocate stems per term
# ==========================================================================================


def count_stems(rows: list[dict]) -> tuple[Counter, Counter]:
    """(freq[(term, stem)] for stems in vocab, filtered token totals per term). Same duplicate
    filter and filtering as pass 1."""
    freq, total = Counter(), Counter()
    vocab = _W["vocab"]
    seen, sitting = Counter(), None
    for r in rows:
        if r["sitting_id"] != sitting:
            sitting, seen = r["sitting_id"], Counter()
        term = int(r["term_no"])
        text, _ = _W["reducer"](r["text"] or "")
        for sp in split_sentences(text):
            key = re.sub(r"\W+", " ", normalize_tr(sp.text)).strip()
            seen[key] += 1
            if seen[key] > 1 and len(key) > 30:
                continue
            for w in iter_words(sp.text):
                ck = coll_key(match_key(w.text))
                if ck is None:
                    continue
                total[term] += 1
                if ck in vocab:
                    freq[(term, ck)] += 1
    return freq, total


def _init_pass2_full(cfg: dict, vocab: set) -> None:
    _W["reducer"] = HonorificReducer(cfg)
    _W["vocab"] = vocab


# ==========================================================================================
# Statistics
# ==========================================================================================


def mann_kendall(x: np.ndarray) -> tuple[float, float]:
    """Mann-Kendall trend test with tie correction: (tau, two-sided p)."""
    from scipy.stats import norm
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    s = 0.0
    for i in range(n - 1):
        s += np.sign(x[i + 1:] - x[i]).sum()
    _, t = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - (t * (t - 1) * (2 * t + 5)).sum()) / 18.0
    if var <= 0:
        return 0.0, 1.0
    z = (s - 1) / math.sqrt(var) if s > 0 else ((s + 1) / math.sqrt(var) if s < 0 else 0.0)
    return float(s / (n * (n - 1) / 2)), float(2 * (1 - norm.cdf(abs(z))))


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def poisson_ci(k: np.ndarray, alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Exact (Garwood) confidence interval for a Poisson count."""
    from scipy.stats import chi2
    k = np.asarray(k, float)
    lo = np.where(k > 0, chi2.ppf(alpha / 2, 2 * k) / 2, 0.0)
    hi = chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2
    return lo, hi


def peaks_troughs(years: np.ndarray, y: np.ndarray) -> tuple[list, list]:
    """Years outside the 95% band (1.96 residual sd) of a quadratic trend."""
    if len(y) < 6 or np.allclose(y, y[0]):
        return [], []
    coef = np.polyfit(years - years.mean(), y, 2)
    fit = np.polyval(coef, years - years.mean())
    res = y - fit
    sd = res.std(ddof=3)
    if sd <= 0:
        return [], []
    return ([int(a) for a, r in zip(years, res) if r > 1.96 * sd],
            [int(a) for a, r in zip(years, res) if r < -1.96 * sd])


def g2(o: float, nw: float, f: float, n: float) -> float:
    """Log-likelihood G2 for the 2x2 table: collocate in window vs rest of the corpus."""
    a, b, c, d = o, nw - o, f - o, n - nw - f + o
    tot = a + b + c + d
    cells = [(a, (a + b) * (a + c) / tot), (b, (a + b) * (b + d) / tot),
             (c, (c + d) * (a + c) / tot), (d, (c + d) * (b + d) / tot)]
    return 2.0 * sum(obs * math.log(obs / exp) for obs, exp in cells if obs > 0 and exp > 0)


# ==========================================================================================
# Driver
# ==========================================================================================


def load_turns(cfg: dict, limit: int | None):
    import pandas as pd
    path = path_of(cfg, "interim_dir") / "turns.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run 01_preprocess_parliament.py first")
    cols = ["sitting_id", "year", "term_no", "turn_idx", "role", "party_guess", "text"]
    df = pd.read_parquet(path, columns=cols)
    y0, y1 = cfg["period"]["start_year"], cfg["period"]["end_year"]
    df = df[(df.year >= y0) & (df.year <= y1)].sort_values(["sitting_id", "turn_idx"], kind="stable")
    if limit:
        keep = df.sitting_id.drop_duplicates().iloc[:limit]
        df = df[df.sitting_id.isin(set(keep))]
    return df


def chunks_by_sitting(df, n_chunks: int):
    """Lists of row dicts, each holding whole sittings."""
    sittings = df.sitting_id.drop_duplicates().tolist()
    size = max(1, math.ceil(len(sittings) / n_chunks))
    for i in range(0, len(sittings), size):
        part = set(sittings[i:i + size])
        yield df[df.sitting_id.isin(part)].to_dict("records")


def bounded_map(ex, fn, items, max_inflight: int):
    """Executor.map with a bounded number of pending chunks (the turns do not fit in memory twice)."""
    from collections import deque
    queue = deque()
    for item in items:
        queue.append(ex.submit(fn, item))
        if len(queue) >= max_inflight:
            yield queue.popleft().result()
    while queue:
        yield queue.popleft().result()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N sittings (test)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "06_mining", args.verbose)
    import pandas as pd
    mc = cfg.get("mining") or {}
    if not mc.get("families"):
        log.error("config.mining.families is empty")
        return 1
    out_dir = path_of(cfg, "results_dir") / "mining"
    out_dir.mkdir(parents=True, exist_ok=True)
    gz_path = path_of(cfg, "interim_dir") / "name_gazetteer.json"
    gazetteer = json.loads(gz_path.read_text(encoding="utf-8")) if gz_path.exists() else {}
    if not gazetteer:
        log.warning("%s not found: person rule without MP names (run 01 first)", gz_path)
    workers = args.workers or max(1, min(12, (os.cpu_count() or 2) - 1))
    partial = set(int(y) for y in mc.get("partial_years", []) or [])
    alpha = float(mc.get("alpha", 0.05))

    with timed(log, "Loading turns"):
        df = load_turns(cfg, args.limit)
    log.info("%d turns in %d sittings, %d-%d | workers: %d", len(df), df.sitting_id.nunique(),
             df.year.min(), df.year.max(), workers)
    n_chunks = max(workers * 6, 1)

    # ---- pass 1 -----------------------------------------------------------------------------
    agg = {k: Counter() for k in ("counts", "turns_mention", "tokens", "turns_n", "excluded",
                                  "coll_n", "rel_unit", "rel_pair", "rel_n", "stats")}
    coll: dict = defaultdict(Counter)
    forms: dict = defaultdict(Counter)
    examples: list = []
    with timed(log, "Pass 1 (counts, windows, relations)"):
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(cfg, gazetteer)) as ex:
            for i, res in enumerate(bounded_map(ex, process_chunk, chunks_by_sitting(df, n_chunks), workers + 2), 1):
                for k in agg:
                    agg[k].update(res[k])
                for key, ctr in res["coll"].items():
                    coll[key].update(ctr)
                for stem, ctr in res["forms"].items():
                    forms[stem].update(ctr)
                examples.extend(res["examples"][:50])
                if i % max(1, n_chunks // 10) == 0:
                    log.info("  pass 1: %d/%d chunks", i, n_chunks)

    # ---- counts table -------------------------------------------------------------------------
    rows = [{"year": y, "set": st, "family": fam, "member": mem, "role": role, "party": party,
             "count": c, "turns_mentioning": agg["turns_mention"][(y, st, fam, mem, role, party)]}
            for (y, st, fam, mem, role, party), c in agg["counts"].items()]
    cnt = pd.DataFrame(rows)
    if cnt.empty:
        log.error("No occurrences found")
        return 1
    fam_tot = cnt.groupby(["year", "set", "family", "role", "party"], as_index=False)[["count"]].sum()
    # turns mentioning the family: a turn can mention several members, so the family figure is
    # recomputed as the maximum over members (a lower bound) rather than the sum.
    fam_turns = cnt.groupby(["year", "set", "family", "role", "party"], as_index=False)["turns_mentioning"].max()
    fam_tot = fam_tot.merge(fam_turns, on=["year", "set", "family", "role", "party"]).assign(member="*")
    cnt = pd.concat([cnt, fam_tot], ignore_index=True)
    tok = pd.DataFrame([{"year": y, "role": r, "party": p, "speech_tokens": v, "turns": agg["turns_n"][(y, r, p)]}
                        for (y, r, p), v in agg["tokens"].items()])

    def marginal(frame, by, val_cols):
        return frame.groupby(by, as_index=False)[val_cols].sum()

    keys = ["year", "set", "family", "member"]
    parts = [cnt,
             marginal(cnt, keys + ["role"], ["count", "turns_mentioning"]).assign(party="all"),
             marginal(cnt, keys + ["party"], ["count", "turns_mentioning"]).assign(role="all"),
             marginal(cnt, keys, ["count", "turns_mentioning"]).assign(role="all", party="all")]
    cnt = pd.concat(parts, ignore_index=True)
    tok_all = pd.concat([tok,
                         marginal(tok, ["year", "role"], ["speech_tokens", "turns"]).assign(party="all"),
                         marginal(tok, ["year", "party"], ["speech_tokens", "turns"]).assign(role="all"),
                         marginal(tok, ["year"], ["speech_tokens", "turns"]).assign(role="all", party="all")],
                        ignore_index=True)
    cnt = cnt.merge(tok_all, on=["year", "role", "party"], how="left")
    cnt["per_million"] = cnt["count"] / cnt.speech_tokens.clip(lower=1) * 1e6
    lo, hi = poisson_ci(cnt["count"].to_numpy())
    cnt["per_million_ci_low"] = lo / cnt.speech_tokens.clip(lower=1) * 1e6
    cnt["per_million_ci_high"] = hi / cnt.speech_tokens.clip(lower=1) * 1e6
    cnt["share_of_turns"] = cnt.turns_mentioning / cnt.turns.clip(lower=1)
    cnt["partial_year"] = cnt.year.isin(partial)
    cnt = cnt.sort_values(["set", "family", "member", "role", "party", "year"]).reset_index(drop=True)
    atomic_write_parquet(cnt, out_dir / "mining_counts.parquet")
    cnt[(cnt.role == "all") & (cnt.party == "all")].to_csv(out_dir / "mining_counts.csv", index=False)
    log.info("mining_counts: %d rows (CSV holds the role=all, party=all marginals)", len(cnt))

    # ---- trends ---------------------------------------------------------------------------------
    base = cnt[(cnt.role == "all") & (cnt.party == "all")]
    years_all = np.array(sorted(tok_all[(tok_all.role == "all") & (tok_all.party == "all")].year.unique()))
    tok_year = tok_all[(tok_all.role == "all") & (tok_all.party == "all")].set_index("year").speech_tokens
    from scipy.stats import theilslopes
    trend_rows = []
    for (st, fam, mem), g in base.groupby(["set", "family", "member"]):
        s = g.set_index("year")["count"].reindex(years_all, fill_value=0)
        pm = (s / tok_year.reindex(years_all).clip(lower=1) * 1e6).to_numpy()
        row = {"set": st, "family": fam, "member": mem, "total_count": int(s.sum()),
               "years_with_zero": int((s == 0).sum()), "years_below_50": int((s < 50).sum())}
        for tag, mask in (("", np.ones(len(years_all), bool)), ("_excl_partial", ~np.isin(years_all, list(partial)))):
            yy, vv = years_all[mask], pm[mask]
            tau, p = mann_kendall(vv)
            sl = theilslopes(vv, yy) if len(vv) >= 3 else (np.nan, np.nan, np.nan, np.nan)
            row.update({f"mk_tau{tag}": tau, f"mk_p{tag}": p, f"theil_sen_slope{tag}": float(sl[0]),
                        f"slope_ci_low{tag}": float(sl[2]), f"slope_ci_high{tag}": float(sl[3])})
        pk, tr = peaks_troughs(years_all[~np.isin(years_all, list(partial))], pm[~np.isin(years_all, list(partial))])
        row.update({"peak_years": ",".join(map(str, pk)), "trough_years": ",".join(map(str, tr)),
                    "max_year": int(years_all[int(np.argmax(pm))]), "min_year": int(years_all[int(np.argmin(pm))]),
                    "per_million_first": float(pm[0]), "per_million_last_full": float(pm[~np.isin(years_all, list(partial))][-1])})
        trend_rows.append(row)
    tr = pd.DataFrame(trend_rows)
    for tag in ("", "_excl_partial"):
        tr[f"mk_q{tag}"] = bh(tr[f"mk_p{tag}"].to_numpy())
        tr[f"trend{tag}"] = np.where(tr[f"mk_q{tag}"] < alpha, np.where(tr[f"mk_tau{tag}"] > 0, "increasing", "decreasing"),
                                     "no monotonic trend")
    tr.to_csv(out_dir / "mining_trends.csv", index=False)
    log.info("mining_trends: %d series; %d with a significant monotonic trend (q < %.2f, full years)",
             len(tr), int((tr.mk_q_excl_partial < alpha).sum()), alpha)

    # ---- collocations: pass 2 for corpus frequencies -------------------------------------------
    min_f = int(mc.get("min_collocate_freq", 5))
    pooled_coll: dict = defaultdict(Counter)
    pooled_n: Counter = Counter()
    for (st, fam, term), ctr in coll.items():
        pooled_coll[(st, fam)].update(ctr)
        pooled_n[(st, fam)] += agg["coll_n"][(st, fam, term)]
    vocab = {s for ctr in pooled_coll.values() for s, v in ctr.items() if v >= min_f}
    log.info("Collocation candidates: %d stems (>= %d in some node window)", len(vocab), min_f)
    freq, total = Counter(), Counter()
    with timed(log, "Pass 2 (corpus frequency of candidate collocates)"):
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_pass2_full,
                                 initargs=(cfg, vocab)) as ex:
            for f, t in bounded_map(ex, count_stems, chunks_by_sitting(df, n_chunks), workers + 2):
                freq.update(f)
                total.update(t)
    freq_all = Counter()
    for (term, stem), v in freq.items():
        freq_all[stem] += v
    n_all = sum(total.values())
    top_n = int(mc.get("top_collocates", 50))
    coll_rows = []
    jobs = [((st, fam, str(term)), ctr, agg["coll_n"][(st, fam, term)], lambda s, t=term: freq[(t, s)], total[term])
            for (st, fam, term), ctr in coll.items()]
    jobs += [((st, fam, "all"), ctr, pooled_n[(st, fam)], lambda s: freq_all[s], n_all)
             for (st, fam), ctr in pooled_coll.items()]
    for (st, fam, period), ctr, nw, fget, n in jobs:
        cand = [(s, o) for s, o in ctr.items() if o >= min_f]
        if not cand or nw <= 0 or n <= nw:
            continue
        m = len(cand)
        sidak = 1 - (1 - alpha) ** (1 / m)
        from scipy.stats import chi2
        recs = []
        for s, o in cand:
            f = max(fget(s), o)
            lr = math.log2(((o + 0.5) / nw) / ((f - o + 0.5) / (n - nw)))
            gg = g2(o, nw, f, n)
            p = float(chi2.sf(gg, 1))
            recs.append((s, o, f, lr, gg, p))
        recs = [r for r in recs if r[3] > 0 and r[5] < sidak]
        # Two rankings of the significant collocates: Log Ratio (effect size; favours rare,
        # exclusive words) and G2 (evidence; favours frequent ones). The top_n of each are kept.
        by_lr = {r[0]: i for i, r in enumerate(sorted(recs, key=lambda r: -r[3]), 1)}
        by_g2 = {r[0]: i for i, r in enumerate(sorted(recs, key=lambda r: -r[4]), 1)}
        for s, o, f, lr, gg, p in recs:
            if by_lr[s] > top_n and by_g2[s] > top_n:
                continue
            coll_rows.append({"set": st, "node": fam, "period": period, "rank_log_ratio": by_lr[s],
                              "rank_g2": by_g2[s], "collocate_stem": s,
                              "collocate_form": forms[s].most_common(1)[0][0] if forms.get(s) else s,
                              "observed": o, "corpus_freq": f, "window_tokens": nw, "corpus_tokens": n,
                              "log_ratio": lr, "g2": gg, "p": p, "sidak_alpha": sidak, "n_tested": m})
    coll_df = pd.DataFrame(coll_rows)
    coll_df.to_csv(out_dir / "mining_collocations.csv", index=False)
    log.info("mining_collocations: %d rows", len(coll_df))

    # ---- relations ------------------------------------------------------------------------------
    min_pair = int(mc.get("min_pair_sentences", 10))
    rel_rows = []
    periods = sorted(agg["rel_n"])
    unit_tot, pair_tot = Counter(), Counter()
    for (term, u), v in agg["rel_unit"].items():
        unit_tot[u] += v
    for (term, a, b), v in agg["rel_pair"].items():
        pair_tot[(a, b)] += v
    n_tot = sum(agg["rel_n"].values())

    def rel(period, a, b, nab, na, nb, n):
        pxy, px, py = nab / n, na / n, nb / n
        pmi = math.log(pxy / (px * py))
        return {"period": period, "unit_a": a, "unit_b": b,
                "pair_type": "x".join(sorted([a.split(":")[0], b.split(":")[0]])),
                "sentences_both": nab, "sentences_a": na, "sentences_b": nb, "sentences": n,
                "pmi": pmi, "npmi": pmi / -math.log(pxy) if pxy < 1 else 1.0}

    for (term, a, b), v in agg["rel_pair"].items():
        if v >= min_pair:
            rel_rows.append(rel(str(term), a, b, v, agg["rel_unit"][(term, a)], agg["rel_unit"][(term, b)],
                                agg["rel_n"][term]))
    for (a, b), v in pair_tot.items():
        if v >= min_pair:
            rel_rows.append(rel("all", a, b, v, unit_tot[a], unit_tot[b], n_tot))
    rel_df = pd.DataFrame(rel_rows).sort_values(["period", "npmi"], ascending=[True, False])
    rel_df.to_csv(out_dir / "mining_relations.csv", index=False)
    log.info("mining_relations: %d unit pairs x periods (>= %d sentences), periods %s", len(rel_df), min_pair, periods)

    # ---- QA and report --------------------------------------------------------------------------
    exc = defaultdict(dict)
    for (st, fam, mem, reason), v in agg["excluded"].most_common():
        exc[f"{st}:{fam}:{mem}"][reason] = int(v)
    qa = {"turns": int(len(df)), "sittings": int(df.sitting_id.nunique()), **{k: int(v) for k, v in agg["stats"].items()},
          "excluded_by_unit": exc,
          "examples": [{"set": a, "family": b, "member": c, "reason": d, "sentence": e} for a, b, c, d, e in examples[:300]]}
    (out_dir / "mining_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(out_dir, base, tr, coll_df, rel_df, partial, alpha)
    log.info("Wrote mining outputs to %s", out_dir)
    return 0


def write_report(out_dir: Path, base, tr, coll_df, rel_df, partial: set, alpha: float) -> None:
    md = ["# Set B text mining (06_text_mining.py)", "",
          f"Partial years (flagged, excluded from the trend tests marked 'full years'): {sorted(partial) or 'none'}.", ""]
    fam = tr[tr.member == "*"].sort_values(["set", "family"])
    md += ["## Families: frequency trends (per million speech tokens, full years)", "",
           "| set | family | total | first year | last full year | Theil-Sen slope /yr | MK tau | q | trend | peaks | troughs |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in fam.itertuples():
        md.append(f"| {r.set} | {r.family} | {r.total_count} | {r.per_million_first:.1f} | {r.per_million_last_full:.1f} | "
                  f"{r.theil_sen_slope_excl_partial:.2f} | {r.mk_tau_excl_partial:.2f} | {r.mk_q_excl_partial:.3g} | "
                  f"{r.trend_excl_partial} | {r.peak_years or '-'} | {r.trough_years or '-'} |")
    if not coll_df.empty:
        for st_name, st in (("set-B", "B"), ("set-A", "A")):
            md += ["", f"## Top collocates per {st_name} family (all years pooled, Sidak-significant)", "",
                   "G2 ranking (strongest evidence) | Log Ratio ranking (most exclusive):", ""]
            for node, g in coll_df[(coll_df.period == "all") & (coll_df.set == st)].groupby("node"):
                top_g2 = g.sort_values("rank_g2").collocate_form.head(12)
                top_lr = g.sort_values("rank_log_ratio").collocate_form.head(8)
                md.append(f"- **{node}**: {', '.join(top_g2)} | {', '.join(top_lr)}")
    if not rel_df.empty:
        md += ["", "## Strongest set-A x set-B relations (all years pooled, NPMI)", ""]
        ab = rel_df[(rel_df.period == "all") & (rel_df.pair_type == "AxB")].sort_values("npmi", ascending=False)
        top = ab.head(40)
        md += ["| unit A | unit B | sentences | NPMI |", "|---|---|---|---|"]
        for r in top.itertuples():
            md.append(f"| {r.unit_a} | {r.unit_b} | {r.sentences_both} | {r.npmi:.3f} |")
    (out_dir / "mining_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
