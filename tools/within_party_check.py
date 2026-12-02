#!/usr/bin/env python3
"""Within-party check: does a lemma's change over time hold inside parties, or does it come from
a change in which parties use the word (speaker composition)?

For each party (config party_lineages merged) and pair of periods, the noise-corrected APD
(04_quantify_shift.apd_corrected_test, permutation p) compares usages of the lemma in the two
periods. Three estimates for each period pair:
  pooled      all party-labelled usages (party mix differs between periods)
  matched     the same number of usages per party in both periods (parties present in both),
              so the party mix is identical; pooled minus matched = composition effect
  per party   each party alone (n >= --min-n in both periods)
The same is computed for --reference lemmas (controls) as a noise reference. Phrase shares
(--phrases, regex on the normalised context) are reported per party and period.
Only usages with a party label (from applause notes) are used.

Writes results/party/<lemma>_within_party.csv and <lemma>_phrases.csv.
"""
from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lsc_common import load_config, normalize_tr, path_of, setup_logging  # noqa: E402

m04 = importlib.import_module("04_quantify_shift")


def lineage_map(cfg: dict, sensitivity: bool) -> dict:
    lin = cfg.get("party_lineages_sensitivity" if sensitivity else "party_lineages") or {}
    return {p: name for name, members in lin.items() for p in members}


def load(cfg: dict, lemma: str, variant: str, periods: list, lmap: dict, usages: pd.DataFrame):
    edir = path_of(cfg, "embed_dir") / variant
    V = m04.unit(np.load(edir / f"{lemma}.npy").astype(np.float32))
    meta = pd.read_parquet(edir / f"{lemma}.parquet", columns=["row", "usage_id", "year", "speaker_name"])
    meta = meta.merge(usages, on="usage_id", how="left")      # canonical party labels from 01
    meta["party"] = meta.party_guess.map(lambda p: lmap.get(p, p) if isinstance(p, str) else None)
    meta["period"] = None
    for a, b in periods:
        meta.loc[meta.year.between(a, b), "period"] = f"{a}-{b}"
    return V, meta[meta.party.notna() & meta.period.notna()].reset_index(drop=True)


def test(V, ia, ib, rng, cap, n_perm, max_perm):
    if len(ia) > cap:
        ia = rng.choice(ia, cap, replace=False)
    if len(ib) > cap:
        ib = rng.choice(ib, cap, replace=False)
    val, p, n = m04.apd_corrected_test(V[ia], V[ib], rng, n_perm, max_perm)
    return dict(n_a=len(ia), n_b=len(ib), apd_corrected=round(val, 5), p=p, n_perm=n)


def analyse(cfg, lemma, variant, periods, lmap, usages, args, rng) -> list[dict]:
    V, m = load(cfg, lemma, variant, periods, lmap, usages)
    labels = [f"{a}-{b}" for a, b in periods]
    rows = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pa, pb = labels[i], labels[j]
            A, B = m[m.period == pa], m[m.period == pb]
            base = dict(lemma=lemma, period_a=pa, period_b=pb)
            rows.append({**base, "estimate": "pooled", "party": "all labelled",
                         **test(V, A.index.to_numpy(), B.index.to_numpy(), rng, args.cap, args.n_perm, args.max_perm)})
            ca, cb = A.party.value_counts(), B.party.value_counts()
            shared = [p for p in ca.index if p in cb.index and min(ca[p], cb[p]) >= args.min_n_matched]
            ia, ib = [], []
            for p in shared:
                k = min(ca[p], cb[p])
                ia += list(rng.choice(A.index[A.party == p], k, replace=False))
                ib += list(rng.choice(B.index[B.party == p], k, replace=False))
            if ia:
                rows.append({**base, "estimate": "matched", "party": "+".join(shared),
                             **test(V, np.array(ia), np.array(ib), rng, args.cap, args.n_perm, args.max_perm)})
            for p in sorted(set(ca.index) | set(cb.index)):
                na, nb = int(ca.get(p, 0)), int(cb.get(p, 0))
                r = {**base, "estimate": "per party", "party": p}
                if min(na, nb) >= args.min_n:
                    sa, sb = A[A.party == p], B[B.party == p]
                    r.update(test(V, sa.index.to_numpy(), sb.index.to_numpy(), rng, args.cap, args.n_perm, args.max_perm))
                    # concentration: share of the most frequent speaker in each period
                    r["top_speaker_share_a"] = round(sa.speaker_name.value_counts(normalize=True).iloc[0], 2)
                    r["top_speaker_share_b"] = round(sb.speaker_name.value_counts(normalize=True).iloc[0], 2)
                else:
                    r.update(n_a=na, n_b=nb)
                rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--lemma", default="ulus")
    ap.add_argument("--reference", nargs="*", default=None, help="default: config controls")
    ap.add_argument("--periods", nargs="+", default=["2000-2007", "2008-2015", "2016-2026"])
    ap.add_argument("--phrases", nargs="*", default=[r"ulus[\s-]*devlet", r"demokratik\s+ulus", r"türk\s+ulus"])
    ap.add_argument("--sensitivity", action="store_true", help="use party_lineages_sensitivity")
    ap.add_argument("--variant", default="toklem")
    ap.add_argument("--min-n", type=int, default=40)
    ap.add_argument("--min-n-matched", type=int, default=20)
    ap.add_argument("--cap", type=int, default=800)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--max-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "within_party_check")
    periods = [tuple(int(x) for x in p.split("-")) for p in args.periods]
    lmap = lineage_map(cfg, args.sensitivity)
    refs = args.reference if args.reference is not None else list(cfg.get("controls", []))
    lemmas = [args.lemma] + refs
    usages = pd.read_parquet(path_of(cfg, "interim_dir") / "usages.parquet",
                             columns=["usage_id", "lemma", "party_guess", "context", "tgt_start", "tgt_end"],
                             filters=[("lemma", "in", lemmas)])
    rng = np.random.default_rng(args.seed)
    rows = []
    for lem in lemmas:
        rows += analyse(cfg, lem, args.variant, periods, lmap, usages[["usage_id", "party_guess"]], args, rng)
        log.info("%s done", lem)
    res = pd.DataFrame(rows)
    out = path_of(cfg, "results_dir") / "party"
    out.mkdir(parents=True, exist_ok=True)
    tag = "_sensitivity" if args.sensitivity else ""
    res.to_csv(out / f"{args.lemma}_within_party{tag}.csv", index=False)

    # phrase shares per party and period (target lemma only, all embedded usages)
    _, m = load(cfg, args.lemma, args.variant, periods, lmap, usages[["usage_id", "party_guess"]])
    ctx = usages.set_index("usage_id")
    win = m.usage_id.map(lambda u: normalize_tr(ctx.at[u, "context"][max(0, ctx.at[u, "tgt_start"] - 40):ctx.at[u, "tgt_end"] + 40]))
    for ph in args.phrases:
        m[ph] = win.str.contains(re.compile(ph))
    ph = m.groupby(["party", "period"]).agg(n=("usage_id", "size"), **{p: (p, "mean") for p in args.phrases}).round(3)
    ph.to_csv(out / f"{args.lemma}_phrases{tag}.csv")
    pd.set_option("display.width", 220)
    log.info("\n%s", res[res.lemma == args.lemma].to_string(index=False))
    log.info("\n%s", ph[ph.n >= 20].to_string())
    log.info("Wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
