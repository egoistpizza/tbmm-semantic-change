#!/usr/bin/env python3
"""05 - Data-driven change-point detection on the semantic-shift series.

No political events are encoded anywhere in this script. Break years come from the data.

All results are exploratory: no event list was fixed in advance,
so break years are descriptive findings, not tests of hypotheses about events.

Series analysed per lemma (changepoint.series); the sense-free series are the default:
  cos_baseline   cosine distance of each slice's prototype to the baseline slice.
                 A mean shift here is a structural break in the word's position relative to
                 its starting meaning (the Kulkarni et al. 2015 set-up).
  apd_corrected  noise-corrected APD between adjacent slices (from 04). A mean shift here is a
                 change in the *rate* at which the usage contexts change, not a single jump.
  jsd_corrected  noise-corrected JSD between adjacent sense distributions (interpretation only:
                 the sense numbers of 02 did not pass the pseudo-word validation).
  jsd            raw adjacent JSD (optional).

Normalisation (--normalize, default changepoint.normalize):
  controls       subtract, per year, the mean of the control lemmas (target drift minus normal
                 drift); concepts and other targets do not enter the reference.
  across_lemmas  Kulkarni's per-year standardisation over all non-concept units.
  none           raw series.

Method (Kulkarni et al. 2015, with a max-statistic permutation test):
  * standardise the series (per lemma; optionally across lemmas per year, see --normalize)
  * mean-shift statistic at every split j: K_j = mean(z[j:]) - mean(z[:j]),
    with at least `min_segment` points on each side
  * p_maxstat: share of B permutations of z whose max_j |K_j| is >= the observed maximum.
    This controls for testing every possible split. Kulkarni's point-wise p-value at the
    chosen split is also reported.
  * binary segmentation: if a break is significant, both segments are searched again
    (up to `max_breaks` breaks per series)
  * Benjamini-Hochberg FDR across all tests of all lemmas.

Separately, "abrupt shifts" are adjacent slice pairs whose noise-corrected APD exceeds its
permutation null (apd_p from 04; changepoint.abrupt_metric), FDR-corrected across all pairs and
lemmas. With ~300 usages per slice this test also detects ordinary topic changes (the control
kitap differs between 2005 and 2006), so abrupt shifts of a target are reported together with the
number of controls that shift at the same boundary.

Outputs (results_dir/<variant>/<method>/changepoints/)
  changepoints.csv           every tested break, with p-values, q-values, effect sizes
  significant_breaks.csv     the final summary table for sociological interpretation
  structural_breaks.csv      all significant breaks, one table, ordered by year, with break_type:
                               level_shift  - mean shift in distance from the baseline (Kulkarni)
                               rate_shift   - mean shift in the adjacent-slice APD (or JSD) series
                               abrupt_shift - one adjacent slice pair whose APD beats its permutation null
                             and p_value (raw) and q_value (Benjamini-Hochberg across all tests)
  abrupt_shifts.csv          significant adjacent-slice APD changes, with the number of controls
                             that change at the same boundary
  break_years.csv            number of significant breaks per year and axis
  summary.md                 readable overview
  plots/<lemma>.png          series with detected breaks (if changepoint.make_plots)

Usage:
  python 05_changepoint_detection.py
  python 05_changepoint_detection.py --method ap --series cos_baseline --normalize none
"""
from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from lsc_common import concept_units, load_config, path_of, setup_logging

log = logging.getLogger("tbmm_lsc")


def mean_shift_stats(z: np.ndarray, min_seg: int) -> np.ndarray:
    """K_j for j = min_seg .. n-min_seg (split before index j). NaN elsewhere."""
    n = len(z)
    K = np.full(n, np.nan)
    c = np.concatenate([[0.0], np.cumsum(z)])
    for j in range(min_seg, n - min_seg + 1):
        K[j] = (c[n] - c[j]) / (n - j) - c[j] / j
    return K


def permutation_test(z: np.ndarray, min_seg: int, B: int, rng) -> tuple[int, float, float, float]:
    """Returns (split index j, K_j, p_maxstat, p_pointwise)."""
    K = mean_shift_stats(z, min_seg)
    j = int(np.nanargmax(np.abs(K)))
    obs, obs_abs = K[j], abs(K[j])
    ge_max = ge_point = 0
    for _ in range(B):
        Kp = mean_shift_stats(rng.permutation(z), min_seg)
        ge_max += np.nanmax(np.abs(Kp)) >= obs_abs - 1e-12
        ge_point += (Kp[j] >= obs - 1e-12) if obs >= 0 else (Kp[j] <= obs + 1e-12)
    return j, float(obs), (1 + ge_max) / (1 + B), (1 + ge_point) / (1 + B)


def _bic(rss: float, n: int, n_params: int) -> float:
    return n * np.log(max(rss, 1e-12) / n) + n_params * np.log(n)


def step_or_trend(seg: np.ndarray, j: int) -> tuple[str, float, float]:
    """Compare a single mean shift at j with a straight-line trend (both 2 mean parameters + variance).
    A significant mean-shift test on a steadily drifting series is not evidence of a rupture."""
    n = len(seg)
    t = np.arange(n, dtype=float)
    rss_step = float(((seg[:j] - seg[:j].mean()) ** 2).sum() + ((seg[j:] - seg[j:].mean()) ** 2).sum())
    coef = np.polyfit(t, seg, 1)
    rss_trend = float(((seg - np.polyval(coef, t)) ** 2).sum())
    b_step = _bic(rss_step, n, 3)   # two means + break location
    b_trend = _bic(rss_trend, n, 2)  # intercept + slope
    if b_step + 2 < b_trend:
        return "step", b_step, b_trend
    if b_trend + 2 < b_step:
        return "gradual", b_step, b_trend
    return "ambiguous", b_step, b_trend


def binary_segmentation(x: np.ndarray, min_seg: int, B: int, alpha: float, max_breaks: int, rng):
    """Recursive mean-shift search. Each test is on the standardised segment."""
    results = []

    def search(lo: int, hi: int, depth: int) -> None:
        seg = x[lo:hi]
        if len(seg) < 2 * min_seg or depth >= max_breaks or np.nanstd(seg) == 0:
            return
        z = (seg - seg.mean()) / seg.std()
        j, k, p_max, p_pt = permutation_test(z, min_seg, B, rng)
        split = lo + j
        shape, bic_step, bic_trend = step_or_trend(seg, j)
        results.append({"split": split, "K": k, "p_maxstat": p_max, "p_pointwise": p_pt,
                        "shape": shape, "bic_step": bic_step, "bic_trend": bic_trend,
                        "segment_start": lo, "segment_end": hi, "depth": depth,
                        "mean_before": float(x[lo:split].mean()), "mean_after": float(x[split:hi].mean())})
        if p_max < alpha:
            search(lo, split, depth + 1)
            search(split, hi, depth + 1)

    search(0, len(x), 0)
    return results


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def build_series(adj, base, series: str):
    """Return {lemma: (years, labels, values)} for one series name."""
    out = {}
    if series in ("jsd", "jsd_corrected", "apd_corrected"):
        for lemma, g in adj.groupby("lemma"):
            g = g.sort_values("slice_a")
            out[lemma] = (g.boundary_year.to_numpy(), (g.label_a + "→" + g.label_b).to_numpy(), g[series].to_numpy(float))
    elif series == "cos_baseline":
        for lemma, g in base.groupby("lemma"):
            g = g.sort_values("slice_id")
            out[lemma] = (g.start_year.to_numpy(), g.label.to_numpy(), g["cos_baseline"].to_numpy(float))
    else:
        raise ValueError(f"Unknown series {series}")
    return out


def subtract_controls(series: dict, controls: set, min_controls: int = 3) -> dict:
    """Target value minus the mean of the control lemmas at the same year (where >= min_controls
    controls have a point); other points are left unchanged."""
    from collections import defaultdict
    ref = defaultdict(list)
    for l, (ys, _, vs) in series.items():
        if l in controls:
            for y, v in zip(ys, vs):
                ref[int(y)].append(v)
    out = {}
    for l, (ys, labs, vs) in series.items():
        z = vs.copy()
        for i, y in enumerate(ys):
            if len(ref.get(int(y), [])) >= min_controls:
                z[i] = vs[i] - float(np.mean(ref[int(y)]))
        out[l] = (ys, labs, z)
    return out


def normalise_across_lemmas(series: dict, min_lemmas: int = 5, exclude: set | None = None) -> dict:
    """Kulkarni-style standardisation: subtract the cross-lemma mean per year, divide by the sd.
    Only possible where lemmas share time points; other points are left unchanged. Units in
    `exclude` (pooled concepts, whose usages duplicate their members') are standardised but do
    not enter the reference mean and sd."""
    import pandas as pd
    exclude = exclude or set()
    long = pd.DataFrame([(l, y, v) for l, (ys, _, vs) in series.items() if l not in exclude
                         for y, v in zip(ys, vs)], columns=["lemma", "year", "v"])
    stats = long.groupby("year")["v"].agg(["mean", "std", "count"])
    out = {}
    for l, (ys, labs, vs) in series.items():
        z = vs.copy()
        for i, y in enumerate(ys):
            st = stats.loc[y]
            if st["count"] >= min_lemmas and st["std"] > 0:
                z[i] = (vs[i] - st["mean"]) / st["std"]
        out[l] = (ys, labs, z)
    return out


BREAK_TYPES = {
    "cos_baseline": ("level_shift",
                     "Lasting change in distance from the baseline meaning (Kulkarni et al. 2015)"),
    "apd_corrected": ("rate_shift", "Lasting change in how much the usage contexts change between adjacent slices"),
    "jsd_corrected": ("rate_shift", "Lasting change in how fast the sense mixture changes between slices"),
    "jsd": ("rate_shift", "Lasting change in how fast the sense mixture changes between slices"),
}


def structural_breaks(sig, abrupt, p_col: str):
    """One table of significant breaks of all types, ordered by year."""
    import pandas as pd
    rows = []
    for r in sig.itertuples():
        btype, desc = BREAK_TYPES.get(r.series, (r.series, ""))
        rows.append({"lemma": r.lemma, "axis": r.axis, "break_year": int(r.break_year), "break_type": btype,
                     "series": r.series, "slice_before": r.last_point_before, "slice_after": r.first_point_after,
                     "shape": r.shape, "direction": r.direction, "value_before": r.mean_before,
                     "value_after": r.mean_after, "effect": r.shift, "p_value": r.p_maxstat, "q_value": r.q_bh,
                     "description": desc})
    for r in abrupt.itertuples():
        rows.append({"lemma": r.lemma, "axis": r.axis, "break_year": int(r.boundary_year), "break_type": "abrupt_shift",
                     "series": f"{p_col.split('_')[0]} (adjacent slices)", "slice_before": r.label_a,
                     "slice_after": r.label_b, "shape": "step", "direction": "change", "value_before": None,
                     "value_after": None, "effect": r.effect, "p_value": getattr(r, p_col), "q_value": r.q_bh,
                     "controls_shifting": r.controls_shifting,
                     "description": "Usage contexts differ between two adjacent slices beyond sampling noise"})
    cols = ["lemma", "axis", "break_year", "break_type", "series", "slice_before", "slice_after", "shape",
            "direction", "value_before", "value_after", "effect", "p_value", "q_value", "controls_shifting",
            "description"]
    return pd.DataFrame(rows, columns=cols).sort_values(["break_year", "lemma", "break_type"])


def log_breaks(breaks, correction: str, alpha: float) -> None:
    crit = "q (Benjamini-Hochberg)" if correction == "fdr_bh" else "p (uncorrected)"
    log.info("=" * 92)
    log.info("Structural breaks: %d significant (%s < %.2f)", len(breaks), crit, alpha)
    if len(breaks):
        log.info("%-11s %-6s %-13s %-9s %-26s %9s %9s", "lemma", "year", "type", "shape", "slices", "effect", "q")
        for r in breaks.itertuples():
            log.info("%-11s %-6d %-13s %-9s %-26s %9.4f %9.2g", r.lemma, r.break_year, r.break_type, r.shape,
                     f"{r.slice_before} -> {r.slice_after}", r.effect, r.q_value)
        per_year = breaks.groupby("break_year").lemma.nunique().sort_values(ascending=False)
        log.info("Years with breaks in the most lemmas: %s",
                 ", ".join(f"{y} ({n})" for y, n in per_year.head(6).items()))
    log.info("Exploratory: no events were pre-registered, so break years are descriptive. Timing alone "
             "does not establish causation.")
    log.info("=" * 92)


def plot_lemma(path, lemma, panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 2.8 * len(panels)), squeeze=False)
    for ax, (name, years, values, breaks) in zip(axes[:, 0], panels):
        ax.plot(years, values, marker="o", lw=1.5, color="#2f4a86")
        for y, sig in breaks:
            ax.axvline(y - 0.5, color="#b86a00" if sig else "#9aa5a0", ls="-" if sig else ":", lw=1.5)
        ax.set_title(f"{lemma}: {name}", fontsize=10, loc="left")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("year (break lines are drawn before the first year of the new regime)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--method", default=None, help="clustering method whose results are analysed")
    ap.add_argument("--series", nargs="*", default=None)
    ap.add_argument("--normalize", choices=["none", "across_lemmas", "controls"], default=None,
                    help="controls = minus the per-year control mean (default: changepoint.normalize); "
                         "across_lemmas = Kulkarni's per-year standardisation")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "05_changepoint", args.verbose)
    import pandas as pd
    cc = cfg["changepoint"]
    variant = args.variant or cfg["embed"]["target_handling"][0]
    method = args.method or cc.get("method", "kmeans")
    series_names = args.series or cc["series"]
    normalize = args.normalize or cc.get("normalize", "none")
    log.info("Series: %s | normalisation: %s", ", ".join(series_names), normalize)
    res_dir = path_of(cfg, "results_dir") / variant / method
    try:
        adj = pd.read_parquet(res_dir / "adjacent_metrics.parquet")
        base = pd.read_parquet(res_dir / "baseline_cosine.parquet")
    except FileNotFoundError:
        log.error("Results of 04 not found in %s", res_dir)
        return 1
    out_dir = res_dir / "changepoints"
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    axis_of = dict(zip(adj.lemma, adj.axis))
    rng = np.random.default_rng(int(cfg["quantify"].get("seed", 13)))
    B, alpha = int(cc["n_permutations"]), float(cc["alpha"])
    min_seg, max_breaks = int(cc["min_segment"]), int(cc["max_breaks"])

    rows, plot_data = [], {}
    for sname in series_names:
        series = build_series(adj, base, sname)
        if normalize == "across_lemmas":
            series = normalise_across_lemmas(series, exclude=set(concept_units(cfg)))
        elif normalize == "controls":
            series = subtract_controls(series, set(cfg.get("controls", [])))
        for lemma, (years, labels, values) in series.items():
            if len(values) < 2 * min_seg:
                log.warning("%s/%s: %d points, need >= %d; skipped", lemma, sname, len(values), 2 * min_seg)
                continue
            if np.isnan(values).any():
                log.warning("%s/%s: NaN values, skipped", lemma, sname)
                continue
            for r in binary_segmentation(values, min_seg, B, alpha, max_breaks, rng):
                s = r["split"]
                rows.append({"lemma": lemma, "axis": axis_of.get(lemma), "series": sname, "n_points": len(values),
                             "break_year": int(years[s]), "last_point_before": str(labels[s - 1]),
                             "first_point_after": str(labels[s]), "mean_before": r["mean_before"],
                             "mean_after": r["mean_after"], "shift": r["mean_after"] - r["mean_before"],
                             "K_standardised": r["K"], "p_maxstat": r["p_maxstat"],
                             "p_pointwise": r["p_pointwise"], "depth": r["depth"], "shape": r["shape"],
                             "bic_step": r["bic_step"], "bic_trend": r["bic_trend"]})
            plot_data.setdefault(lemma, []).append((sname, years, values))

    if not rows:
        log.error("No series long enough for change-point detection")
        return 1
    cp = pd.DataFrame(rows)
    correction = cc.get("correction", "fdr_bh")
    cp["q_bh"] = bh(cp.p_maxstat.to_numpy())
    cp["significant"] = (cp.q_bh if correction == "fdr_bh" else cp.p_maxstat) < alpha
    cp["direction"] = np.where(cp["shift"] > 0, "increase", "decrease")
    cp = cp.sort_values(["significant", "q_bh"], ascending=[False, True])
    cp.to_csv(out_dir / "changepoints.csv", index=False)
    sig = cp[cp.significant].sort_values(["break_year", "axis", "lemma"])
    cols = ["lemma", "axis", "series", "break_year", "shape", "last_point_before", "first_point_after",
            "direction", "mean_before", "mean_after", "shift", "p_maxstat", "q_bh", "n_points"]
    sig[cols].to_csv(out_dir / "significant_breaks.csv", index=False)

    ab = adj.copy()
    metric = cc.get("abrupt_metric", "apd")
    p_col = f"{metric}_p" if f"{metric}_p" in ab else ("jsd_p" if "jsd_p" in ab else "jsd_p_gtest")
    ab["effect"] = ab[f"{p_col.split('_')[0]}_corrected"]
    ab["q_bh"] = bh(ab[p_col].to_numpy())
    ab = ab[(ab.q_bh if correction == "fdr_bh" else ab[p_col]) < alpha].sort_values(["boundary_year", "lemma"])
    ctrl = set(cfg.get("controls", []))
    n_ctrl = ab[ab.lemma.isin(ctrl)].groupby("boundary_year").lemma.nunique()
    ab["controls_shifting"] = ab.boundary_year.map(n_ctrl).fillna(0).astype(int)
    ab[["lemma", "axis", "label_a", "label_b", "boundary_year", "effect", p_col, "q_bh", "controls_shifting",
        "jsd_corrected", "k"]].to_csv(out_dir / "abrupt_shifts.csv", index=False)

    breaks = structural_breaks(sig, ab, p_col)
    breaks.to_csv(out_dir / "structural_breaks.csv", index=False)
    log_breaks(breaks, correction, alpha)

    by_year = (breaks.groupby(["break_year", "axis"]).size().unstack(fill_value=0)
               if len(breaks) else pd.DataFrame())
    by_year.to_csv(out_dir / "break_years.csv")

    if cc.get("make_plots", True):
        for lemma, panels in plot_data.items():
            sub = cp[cp.lemma == lemma]
            plot_lemma(out_dir / "plots" / f"{lemma}.png", lemma,
                       [(n, y, v, [(int(r.break_year), bool(r.significant))
                                   for r in sub[sub.series == n].itertuples()]) for n, y, v in panels])

    md = [f"# Change points ({variant}, {method}; series {', '.join(series_names)}; normalisation {normalize})", "",
          "Exploratory: no events were pre-registered; break years are descriptive.", "",
          f"Tests: {len(cp)} | significant at FDR {alpha}: {int(cp.significant.sum())} | "
          f"abrupt adjacent shifts: {len(ab)}", "",
          "Break year = first year of the new regime. Years come from the data only.", ""]
    if len(sig):
        md += ["Shape: 'step' = a discrete rupture fits better than a linear trend (BIC); "
               "'gradual' = steady drift, the break year is only where the drift crosses the mean.", "",
               "| lemma | axis | series | break year | shape | direction | before → after | q |",
               "|---|---|---|---|---|---|---|---|"]
        for r in sig.itertuples():
            md.append(f"| {r.lemma} | {r.axis} | {r.series} | {r.break_year} | {r.shape} | {r.direction} | "
                      f"{r.mean_before:.3f} → {r.mean_after:.3f} | {r.q_bh:.3g} |")
    else:
        md.append("No break survived the FDR correction.")
    md += ["", "Caveats: series have few points (one per slice), so power is limited; merged slices "
           "blur break dates; break years must be read against the slicing report (03)."]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log.info("%d tests, %d significant breaks, %d abrupt shifts -> %s", len(cp), int(cp.significant.sum()), len(ab), out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
