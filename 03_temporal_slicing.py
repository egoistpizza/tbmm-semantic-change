#!/usr/bin/env python3
"""03 - Temporal slicing with adaptive merging, and equal-size samples per slice.

Input
  results_dir/<variant>/gmm/clustered_senses.parquet   (02: one row per usage, with senses)
  embed_dir/<variant>/<lemma>.parquet                  (02: row index into the vector cache)

Per lemma, independently:
  1. Base grid: calendar years start_year..end_year (2000-2026), counting the lemma's usages.
  2. Adaptive merging (slicing.min_count, default 50 usages):
       * a year with fewer than min_count usages is merged backward into the preceding slice;
         merging continues backward until the slice holds at least min_count usages
         (in practice the preceding slice already qualifies, so one step suffices);
       * if there is no preceding slice (the first years with data), sparse years are merged
         forward until the minimum is reached;
       * leading and trailing years without any usage are dropped from slice labels.
     Each usage gets `temporal_slice`, e.g. "2005" or "2001-2003".
  3. Equal-size samples: the same number of usages is drawn from every slice of the lemma
     (n = min(slicing.slice_cap, smallest slice)). Sense distributions and divergences are
     biased by sample size (small samples look more "changed"), so 04 compares slices on
     these equal samples only.
  4. Baseline: slicing.baseline = 'first_slice' (default) uses the lemma's first slice as the
     reference for the cosine-to-baseline series in 04; 'years' uses slicing.baseline_years.

Outputs (slice_dir/<variant>/)
  sliced_senses.parquet  clustered_senses + temporal_slice, slice_id, in_sample, in_baseline
  slices.parquet         lemma, slice_id, temporal_slice, start_year, end_year, n_available, n_sample
  assignments.parquet    lemma, usage_id, row, year, slice_id, in_sample, in_baseline  (for 04)
  slicing_report.csv     overview per lemma (slices and their sizes)

Usage
  python 03_temporal_slicing.py
  python 03_temporal_slicing.py --min-count 50 --slice-cap 300
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import sys

import numpy as np

from lsc_common import analysis_lemmas, atomic_write_parquet, load_config, path_of, setup_logging

log = logging.getLogger("tbmm_lsc")


def merge_years(counts: dict[int, int], years: list[int], min_count: int) -> list[list[int]]:
    """Adaptive merging on the calendar-year grid. Returns a list of slices (lists of years).

    Walk forward through the years. A year with >= min_count usages starts a new slice; a
    sparse year is merged backward into the preceding slice. Until the first slice exists,
    sparse years accumulate (forward merging) until together they reach min_count.
    Because every slice except a still-accumulating leading one already holds >= min_count
    usages, one backward step always restores the minimum.
    """
    slices: list[list[int]] = []
    lead: list[int] = []
    for y in years:
        c = counts.get(y, 0)
        if not slices:                     # no preceding slice yet: merge forward
            lead.append(y)
            if sum(counts.get(x, 0) for x in lead) >= min_count:
                slices.append(lead)
                lead = []
        elif c >= min_count:               # enough usages: the year stands alone
            slices.append([y])
        else:                              # sparse year: merge backward
            slices[-1].append(y)
    if lead:                               # trailing years that never reached the minimum
        if slices:
            slices[-1].extend(lead)
        elif sum(counts.get(x, 0) for x in lead) > 0:
            slices.append(lead)            # the whole series is below the minimum (flagged)
    for s in slices:                       # labels cover only years with data
        while len(s) > 1 and counts.get(s[-1], 0) == 0:
            s.pop()
        while len(s) > 1 and counts.get(s[0], 0) == 0:
            s.pop(0)
    return slices


def slice_label(years: list[int]) -> str:
    return str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"


def seeded_choice(idx: np.ndarray, n: int, key: str) -> np.ndarray:
    """Deterministic sample of n indices (same result on every run)."""
    if len(idx) <= n:
        return idx
    rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:12], 16))
    return np.sort(rng.choice(idx, size=n, replace=False))


def slice_lemma(df, lemma: str, cfg: dict, min_count: int, cap: int, equalize: bool, seed: int):
    """df: this lemma's usages (usage_id, row, year). Returns (slices_df, df_with_slices, status)."""
    import pandas as pd
    y0, y1 = cfg["period"]["start_year"], cfg["period"]["end_year"]
    counts = df.year.value_counts().to_dict()
    slices = merge_years(counts, list(range(y0, y1 + 1)), min_count)
    if not slices:
        return None, None, "no usages"
    sizes = [sum(counts.get(y, 0) for y in s) for s in slices]
    if len(slices) == 1 and sizes[0] < min_count:
        status = f"insufficient ({sizes[0]} < {min_count} usages in total)"
    elif len(slices) < 4:
        status = f"only {len(slices)} slices: too few for change-point detection"
    else:
        status = "ok"
    n_sample = min(cap, min(sizes)) if equalize else cap

    year_to_slice = {y: i for i, s in enumerate(slices) for y in s}
    df = df.copy()
    df["slice_id"] = df.year.map(year_to_slice)
    df = df[df.slice_id.notna()].copy()            # years outside the period
    df["slice_id"] = df.slice_id.astype(int)
    labels = [slice_label(s) for s in slices]
    df["temporal_slice"] = df.slice_id.map(dict(enumerate(labels)))

    df["in_sample"] = False
    for i in range(len(slices)):
        idx = df.index[df.slice_id == i].to_numpy()
        df.loc[seeded_choice(idx, n_sample, f"{lemma}|{i}|{seed}"), "in_sample"] = True

    df["in_baseline"] = False
    mode = cfg["slicing"].get("baseline", "first_slice")
    if mode == "years":
        b0, b1 = cfg["slicing"].get("baseline_years", [y0, y0 + 2])
        base_idx = df.index[(df.year >= b0) & (df.year <= b1)].to_numpy()
        if len(base_idx) < min_count:
            log.warning("%s: only %d usages in baseline years %d-%d; using the first slice instead",
                        lemma, len(base_idx), b0, b1)
            base_idx = np.array([], dtype=int)
    else:
        base_idx = np.array([], dtype=int)
    if len(base_idx) == 0:  # first slice (its equal-size sample)
        base_idx = df.index[(df.slice_id == 0) & df.in_sample].to_numpy()
    df.loc[seeded_choice(base_idx, n_sample, f"{lemma}|baseline|{seed}"), "in_baseline"] = True

    slices_df = pd.DataFrame([{
        "lemma": lemma, "slice_id": i, "temporal_slice": labels[i], "label": labels[i],
        "start_year": s[0], "end_year": s[-1], "years": ",".join(map(str, s)), "n_years": len(s),
        "n_available": sizes[i], "n_sample": int(min(n_sample, sizes[i])), "status": status,
    } for i, s in enumerate(slices)])
    return slices_df, df, status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default=None, help="embedding variant (default: first in embed.target_handling)")
    ap.add_argument("--min-count", type=int, default=None)
    ap.add_argument("--slice-cap", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "03_slicing", args.verbose)
    import pandas as pd
    sc = cfg["slicing"]
    min_count = args.min_count or int(sc["min_count"])
    cap = args.slice_cap or int(sc["slice_cap"])
    equalize = bool(sc.get("equalize", True))
    seed = int(cfg["embed"].get("seed", 13))
    variant = args.variant or cfg["embed"]["target_handling"][0]
    embed_dir = path_of(cfg, "embed_dir") / variant
    senses_path = path_of(cfg, "results_dir") / variant / "gmm" / "clustered_senses.parquet"
    out_dir = path_of(cfg, "slice_dir") / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    senses = pd.read_parquet(senses_path) if senses_path.exists() else None
    if senses is None:
        log.warning("%s not found: slicing embeddings only (run 02 --stage cluster for sense labels)", senses_path)

    all_slices, all_rows, report = [], [], []
    for lemma, axis in analysis_lemmas(cfg).items():
        meta_path = embed_dir / f"{lemma}.parquet"
        if not meta_path.exists():
            report.append({"lemma": lemma, "axis": axis, "status": "no embeddings"})
            continue
        df = pd.read_parquet(meta_path, columns=["usage_id", "row", "year"])
        slices, df, status = slice_lemma(df, lemma, cfg, min_count, cap, equalize, seed)
        if slices is None:
            report.append({"lemma": lemma, "axis": axis, "status": status})
            continue
        slices.insert(1, "axis", axis)
        df.insert(0, "lemma", lemma)
        all_slices.append(slices)
        all_rows.append(df)
        merged = slices[slices.n_years > 1]
        report.append({"lemma": lemma, "axis": axis, "status": status, "n_slices": len(slices),
                       "n_per_slice": int(slices.n_sample.min()), "total_usages": int(slices.n_available.sum()),
                       "merged_slices": ", ".join(merged.temporal_slice),
                       "slices": " | ".join(f"{r.temporal_slice} ({r.n_available})" for r in slices.itertuples())})
        log.info("%-11s %2d slices (%d merged), n=%d per slice  [%s]", lemma, len(slices), len(merged),
                 int(slices.n_sample.min()), status)
        if status != "ok":
            log.warning("%s: %s", lemma, status)

    if not all_slices:
        log.error("No lemma could be sliced; run 02 first")
        return 1
    slices_all = pd.concat(all_slices, ignore_index=True)
    rows_all = pd.concat(all_rows, ignore_index=True)
    atomic_write_parquet(slices_all, out_dir / "slices.parquet")
    atomic_write_parquet(rows_all[["lemma", "usage_id", "row", "year", "slice_id", "in_sample", "in_baseline"]],
                         out_dir / "assignments.parquet")
    if senses is not None:
        sliced = senses.merge(rows_all[["lemma", "usage_id", "slice_id", "temporal_slice", "in_sample", "in_baseline"]],
                              on=["lemma", "usage_id"], how="inner")
        atomic_write_parquet(sliced, out_dir / "sliced_senses.parquet")
        log.info("sliced_senses.parquet: %d usages with temporal_slice", len(sliced))
    pd.DataFrame(report).to_csv(out_dir / "slicing_report.csv", index=False)
    log.info("Wrote slices for %d lemmas to %s", len(all_slices), out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
