#!/usr/bin/env python3
"""04 - Sense clustering and semantic-shift quantification.

Per lemma, on the equal-size slice samples from 03:
  * Clustering of all sampled usages jointly (a shared sense inventory across slices):
      kmeans  K chosen by bootstrap stability (mean adjusted Rand index between resampled
              fits). Silhouette is reported but not used: it fails to separate good from bad
              clusterings of BERT usages (Martinc et al. 2020).
      ap      Affinity Propagation on cosine similarity, followed by the filter/merge step of
              Montariol et al. (2021): clusters < ap_min_cluster_size are merged into the
              nearest legitimate cluster or dropped; legitimate clusters closer than
              mean - 2*sd of their pairwise centroid distances are merged.
  * Between adjacent slices:
      JSD     Jensen-Shannon divergence (log base 2, in [0, 1]) between sense distributions,
              with a permutation null (slice labels shuffled between the two slices), the
              noise-corrected value (JSD - null mean), a p-value and a bootstrap 95% CI.
      WD      Wasserstein distance (optimal transport, POT) between the two sense
              distributions, cost = 1 - cosine between slice-specific cluster centroids.
      PRT     cosine distance between the slices' average usage vectors.
      APD     average pairwise cosine distance (computed exactly via mean unit vectors).
      APD_corrected  PRIMARY between-slice measure (sense-free): APD between
              the slices minus the mean within-slice APD (self-pairs excluded). This equals half
              the unbiased squared MMD with a cosine kernel: 0 in expectation when both slices
              come from the same usage distribution. Permutation p-value (slice labels shuffled).
  * Cosine distance of every slice's prototype to the baseline prototype (slicing.baseline), with a
    bootstrap CI and a split-half noise floor of the baseline itself (PRIMARY, sense-free).
  * Control reference: per year, every unit's cos_baseline_corrected and apd_prev_corrected are
    compared with the control lemmas covering that year (z-score and "above every control").
  * The sense-based JSD / WD are kept as interpretation aids: the sense numbers of 02 did not
    pass the pseudo-word validation, so they are not used as evidence of change.
  * Interpretation aids: tf-idf keywords and the most central example sentences per cluster.

Sense distributions: for 'gmm' (senses from 02), P_t is the mean GMM posterior vector of the
slice's usages (quantify.distribution: soft); 'hard' uses cluster counts instead.

Outputs (results_dir/<variant>/<method>/)
  shift_metrics.{csv,parquet}     one row per lemma and slice: JSD / Wasserstein / cosine vs the
                                  previous slice (with permutation null, p, CI) and cosine distance
                                  to the baseline slice (with CI and noise floor)
  adjacent_metrics.{parquet,csv}  baseline_cosine.{parquet,csv}  sense_distributions.parquet
  usage_labels.parquet  clusters.json

Usage:
  python 04_quantify_shift.py
  python 04_quantify_shift.py --methods kmeans --lemmas devlet millet --device cuda
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter

import numpy as np
from scipy.stats import chi2

from lsc_common import (
    analysis_lemmas, atomic_write_parquet, cluster_keywords, load_config, path_of, set_seed,
    setup_logging, timed, unit_members,
)

log = logging.getLogger("tbmm_lsc")

# ------------------------------------------------------------------------------------------
# Numerics
# ------------------------------------------------------------------------------------------


class Backend:
    """Cosine similarity matrices on GPU when available (falls back to NumPy)."""

    def __init__(self, device_pref: str):
        self.torch = None
        self.device = None
        try:
            import torch
            if device_pref != "cpu" and torch.cuda.is_available():
                self.torch, self.device = torch, torch.device("cuda")
            elif device_pref == "cuda":
                raise RuntimeError("CUDA requested but not available")
        except ImportError:
            if device_pref == "cuda":
                raise

    def cos_sim(self, A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
        if self.torch is not None:
            t = self.torch
            a = t.from_numpy(np.ascontiguousarray(A, dtype=np.float32)).to(self.device)
            b = a if B is None else t.from_numpy(np.ascontiguousarray(B, dtype=np.float32)).to(self.device)
            out = (a @ b.T).clamp_(-1, 1).double().cpu().numpy()
            return out
        B = A if B is None else B
        return np.clip(A.astype(np.float64) @ B.astype(np.float64).T, -1, 1)


def unit(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.clip(n, 1e-12, None)


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence, log base 2 (0 <= JSD <= 1)."""
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))


def onehot(labels: np.ndarray, k: int) -> np.ndarray:
    W = np.zeros((len(labels), k))
    ok = labels >= 0
    W[np.where(ok)[0], labels[ok]] = 1.0
    return W


def dist_w(W: np.ndarray) -> np.ndarray:
    """Sense distribution of a slice: mean of per-usage sense weights (one-hot or posteriors)."""
    tot = W.sum(0)
    return tot / tot.sum() if tot.sum() > 0 else tot


def distribution(labels: np.ndarray, k: int) -> np.ndarray:
    lab = labels[labels >= 0]
    counts = np.bincount(lab, minlength=k).astype(float)
    return counts / counts.sum() if counts.sum() else counts


def wasserstein(p: np.ndarray, q: np.ndarray, cost: np.ndarray) -> float:
    try:
        import ot
        return float(ot.emd2(p, q, cost))
    except ImportError:
        from scipy.optimize import linprog
        k1, k2 = cost.shape
        A_eq = np.zeros((k1 + k2, k1 * k2))
        for i in range(k1):
            A_eq[i, i * k2:(i + 1) * k2] = 1
        for j in range(k2):
            A_eq[k1 + j, j::k2] = 1
        res = linprog(cost.ravel(), A_eq=A_eq, b_eq=np.concatenate([p, q]), bounds=(0, None), method="highs")
        if not res.success:
            raise RuntimeError(f"Optimal transport failed: {res.message}")
        return float(res.fun)


def centroids(X: np.ndarray, labels: np.ndarray, k: int, fallback: np.ndarray | None = None) -> np.ndarray:
    C = np.zeros((k, X.shape[1]))
    for c in range(k):
        m = labels == c
        if m.any():
            C[c] = X[m].mean(0)
        elif fallback is not None:
            C[c] = fallback[c]
    return unit(C)


# ------------------------------------------------------------------------------------------
# Clustering
# ------------------------------------------------------------------------------------------


def kmeans_stability(X: np.ndarray, k_range: tuple[int, int], n_resamples: int, frac: float, seed: int):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    rng = np.random.default_rng(seed)
    n = len(X)
    scores = {}
    k_max = min(k_range[1], max(2, n // 10))
    for k in range(k_range[0], k_max + 1):
        labelings = []
        for r in range(n_resamples):
            idx = rng.choice(n, size=max(k + 1, int(frac * n)), replace=False)
            km = KMeans(n_clusters=k, n_init=3, random_state=int(rng.integers(1 << 31))).fit(X[idx])
            labelings.append(km.predict(X))
        aris = [adjusted_rand_score(labelings[i], labelings[j])
                for i in range(len(labelings)) for j in range(i + 1, len(labelings))]
        scores[k] = float(np.mean(aris)) if aris else 0.0
    best_score = max(scores.values())
    best_k = min(k for k, s in scores.items() if s >= best_score - 0.02)  # prefer parsimony
    final = KMeans(n_clusters=best_k, n_init=20, random_state=seed).fit(X)
    sil = float(silhouette_score(X, final.labels_, metric="cosine")) if best_k > 1 and n > best_k else float("nan")
    return final.labels_.astype(int), best_k, {"stability_ari": scores, "silhouette": sil}


def ap_cluster(X: np.ndarray, backend: Backend, max_fit_n: int, min_size: int, seed: int):
    from sklearn.cluster import AffinityPropagation
    rng = np.random.default_rng(seed)
    n = len(X)
    fit_idx = np.arange(n) if n <= max_fit_n else np.sort(rng.choice(n, max_fit_n, replace=False))
    S = backend.cos_sim(X[fit_idx])
    ap = AffinityPropagation(affinity="precomputed", damping=0.9, max_iter=1000, convergence_iter=50,
                             random_state=seed).fit(S)
    if ap.cluster_centers_indices_ is None or len(ap.cluster_centers_indices_) == 0:
        raise RuntimeError("Affinity Propagation did not converge")
    exemplars = X[fit_idx[ap.cluster_centers_indices_]]
    labels = backend.cos_sim(X, exemplars).argmax(1)
    labels, info = filter_merge(X, labels, backend, min_size)
    info["n_raw_clusters"] = int(len(exemplars))
    return labels, int(labels.max() + 1) if (labels >= 0).any() else 0, info


def gmm_labels(cfg, variant: str, lemma: str, usage_ids):
    """Sense labels and full posterior vectors induced by 02 (PCA + GMM/BIC) for the sampled usages."""
    import pandas as pd
    path = path_of(cfg, "results_dir") / variant / "gmm" / "clustered_senses.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run 02_embed_and_cluster.py (cluster stage) first")
    cols = ["usage_id", "cluster_id", "cluster_probability"]
    import pyarrow.parquet as papq
    if "cluster_posteriors" in papq.read_schema(path).names:
        cols.append("cluster_posteriors")
    cs = pd.read_parquet(path, columns=cols, filters=[("lemma", "==", lemma)])
    m = pd.DataFrame({"usage_id": usage_ids}).merge(cs, on="usage_id", how="left")
    if m.cluster_id.isna().any():
        raise ValueError(f"{int(m.cluster_id.isna().sum())} sampled usages of {lemma} have no GMM label; "
                         "re-run 02 after 01")
    labels = m.cluster_id.to_numpy(int)
    k = int(labels.max()) + 1
    W = None
    if "cluster_posteriors" in m:
        W = np.vstack(m.cluster_posteriors.map(lambda v: np.asarray(v, dtype=float)).to_numpy())
        k = W.shape[1]
    return labels, k, {"source": "02 gmm", "mean_probability": float(m.cluster_probability.mean())}, W


def filter_merge(X: np.ndarray, labels: np.ndarray, backend: Backend, min_size: int):
    """Montariol et al. (2021) filtering and merging of clusters."""
    labels = labels.copy()
    sizes = Counter(labels.tolist())
    legit = [c for c, s in sizes.items() if s >= min_size]
    if not legit:
        legit = [max(sizes, key=sizes.get)]
    while len(legit) > 1:
        C = unit(np.stack([X[labels == c].mean(0) for c in legit]))
        D = 1 - backend.cos_sim(C)
        iu = np.triu_indices(len(legit), 1)
        d = D[iu]
        thr = d.mean() - 2 * d.std()
        i = int(np.argmin(d))
        if d[i] >= thr:
            break
        a, b = legit[iu[0][i]], legit[iu[1][i]]
        labels[labels == b] = a
        legit.remove(b)
    C = unit(np.stack([X[labels == c].mean(0) for c in legit]))
    if len(legit) > 1:
        D = 1 - backend.cos_sim(C)
        d = D[np.triu_indices(len(legit), 1)]
        thr = d.mean() - 2 * d.std()
    else:
        thr = np.inf
    n_dropped = 0
    for c in [c for c in set(labels.tolist()) if c not in legit and c >= 0]:
        m = labels == c
        cen = unit(X[m].mean(0, keepdims=True))
        dist = 1 - backend.cos_sim(cen, C)[0]
        j = int(np.argmin(dist))
        if dist[j] < thr or len(legit) == 1:
            labels[m] = legit[j]
        else:
            labels[m] = -1
            n_dropped += int(m.sum())
    remap = {c: i for i, c in enumerate(sorted(legit))}
    labels = np.array([remap.get(c, -1) for c in labels])
    return labels, {"n_dropped_usages": n_dropped, "merge_threshold": float(thr) if np.isfinite(thr) else None}


# ------------------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------------------


def permutation_null(pooled_w: np.ndarray, na: int, obs: float, rng, n_perm: int, max_perm: int):
    """Permutation null of JSD between the first `na` usages and the rest (rows of a weight matrix).
    Adaptive: keeps sampling (in blocks) while fewer than 10 null values reach the observed
    JSD, up to `max_perm`, so that very small p-values are resolved well enough for FDR."""
    nulls = []
    n = len(pooled_w)
    exceed, done, block = 0, 0, n_perm
    while True:
        idx = np.argsort(rng.random((block, n)), axis=1)
        ca = pooled_w[idx[:, :na]].sum(1)
        cb = pooled_w[idx[:, na:]].sum(1)
        pa = ca / np.clip(ca.sum(1, keepdims=True), 1, None)
        pb = cb / np.clip(cb.sum(1, keepdims=True), 1, None)
        m = 0.5 * (pa + pb)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl_a = np.where(pa > 0, pa * np.log2(pa / m), 0).sum(1)
            kl_b = np.where(pb > 0, pb * np.log2(pb / m), 0).sum(1)
        vals = np.maximum(0, 0.5 * kl_a + 0.5 * kl_b)
        nulls.append(vals)
        exceed += int((vals >= obs - 1e-12).sum())
        done += block
        if exceed >= 10 or done >= max_perm:
            break
        block = min(max_perm - done, max(block, 1000))
    null = np.concatenate(nulls)
    return null, float((1 + exceed) / (1 + done))


def apd_corrected_test(Xa: np.ndarray, Xb: np.ndarray, rng, n_perm: int, max_perm: int) -> tuple[float, float, int]:
    """Noise-corrected APD between two samples of unit vectors and its permutation p-value.

    value = mean between-sample cosine similarity subtracted from the mean within-sample
    similarity (i != j), i.e. APD_between - (APD_within_a + APD_within_b) / 2 = MMD_u^2 / 2 for
    the cosine kernel. Permutations are extended adaptively (up to max_perm) when p is small."""
    X = np.vstack([Xa, Xb]).astype(np.float64)
    G = X @ X.T
    na, nb, n = len(Xa), len(Xb), len(Xa) + len(Xb)
    tot = G.sum()
    trace = float(np.trace(G))

    def stat(I: np.ndarray) -> np.ndarray:  # I: (P, n) indicators of sample a
        ga = I @ G                       # (P, n)
        s_aa = (ga * I).sum(1)
        s_ab = (ga * (1 - I)).sum(1)
        s_bb = tot - s_aa - 2 * s_ab
        t_a = I @ np.diag(G)
        t_b = trace - t_a
        w_a = (s_aa - t_a) / (na * (na - 1))
        w_b = (s_bb - t_b) / (nb * (nb - 1))
        return (w_a + w_b) / 2 - s_ab / (na * nb)

    I0 = np.zeros((1, n))
    I0[0, :na] = 1
    obs = float(stat(I0)[0])
    ge, done = 0, 0
    target = n_perm
    while done < target:
        P = min(500, target - done)
        I = np.zeros((P, n))
        for i in range(P):
            I[i, rng.permutation(n)[:na]] = 1
        ge += int((stat(I) >= obs - 1e-12).sum())
        done += P
        if done == target and ge <= 5 and target < max_perm:
            target = min(max_perm, target * 10)
    return obs, (1 + ge) / (1 + done), done


def adjacent_metrics(X, labels, slice_ids, k, rng, n_perm: int, n_boot: int, max_perm: int = 20000, W=None):
    """Metrics between adjacent slices. W: per-usage sense weights (posteriors); one-hot if None."""
    W = onehot(labels, k) if W is None else W
    rows = []
    S = sorted(set(slice_ids.tolist()))
    global_C = centroids(X, labels, k)
    for a, b in zip(S[:-1], S[1:]):
        ma, mb = slice_ids == a, slice_ids == b
        la, lb = labels[ma], labels[mb]
        Wa, Wb = W[ma], W[mb]
        p, q = dist_w(Wa), dist_w(Wb)
        obs = jsd(p, q)
        null, p_perm = permutation_null(np.vstack([Wa, Wb]), len(Wa), obs, rng, n_perm, max_perm)
        # Asymptotic G-test p-value (equal-weight JSD relates to G when n_a == n_b).
        dof = max(1, int(((p > 0) | (q > 0)).sum()) - 1)
        g = 2 * np.log(2) * (len(la) + len(lb)) * obs
        p_g = float(chi2.sf(g, dof))
        boots = np.empty(n_boot)
        for i in range(n_boot):
            boots[i] = jsd(dist_w(Wa[rng.integers(0, len(Wa), len(Wa))]), dist_w(Wb[rng.integers(0, len(Wb), len(Wb))]))
        Ca = centroids(X[ma], la, k, fallback=global_C)
        Cb = centroids(X[mb], lb, k, fallback=global_C)
        cost = np.clip(1 - Ca @ Cb.T, 0, 2)
        wd = wasserstein(p, q, cost) if p.sum() and q.sum() else float("nan")
        mu_a, mu_b = X[ma].mean(0), X[mb].mean(0)
        prt = 1 - float(mu_a @ mu_b / (np.linalg.norm(mu_a) * np.linalg.norm(mu_b)))
        apd = 1 - float(mu_a @ mu_b)  # exact mean pairwise cosine distance for unit vectors
        apd_c, apd_p, apd_nperm = apd_corrected_test(X[ma], X[mb], rng, n_perm, max_perm)
        rows.append({"slice_a": a, "slice_b": b, "n_a": int(ma.sum()), "n_b": int(mb.sum()),
                     "jsd": obs, "js_distance": float(np.sqrt(obs)),
                     "jsd_null_mean": float(null.mean()), "jsd_corrected": obs - float(null.mean()),
                     "jsd_p": p_perm, "jsd_p_gtest": p_g, "n_permutations": int(len(null)),
                     "jsd_ci_low": float(np.percentile(boots, 2.5)), "jsd_ci_high": float(np.percentile(boots, 97.5)),
                     "wd": wd, "prt": prt, "apd": apd, "apd_corrected": apd_c, "apd_p": apd_p,
                     "apd_n_permutations": apd_nperm})
    return rows


def baseline_cosine(X, slice_ids, base_mask, rng, n_boot: int):
    if base_mask.sum() < 4:
        return [], None
    B = X[base_mask]
    mu_b = B.mean(0)
    # Noise floor: distance between two random halves of the baseline sample.
    floor = []
    for _ in range(100):
        idx = rng.permutation(len(B))
        h1, h2 = B[idx[: len(B) // 2]].mean(0), B[idx[len(B) // 2:]].mean(0)
        floor.append(1 - float(h1 @ h2 / (np.linalg.norm(h1) * np.linalg.norm(h2))))
    noise = float(np.mean(floor))
    rows = []
    for s in sorted(set(slice_ids.tolist())):
        Y = X[slice_ids == s]
        mu = Y.mean(0)
        cos = 1 - float(mu @ mu_b / (np.linalg.norm(mu) * np.linalg.norm(mu_b)))
        boots = []
        for _ in range(n_boot):
            yb = Y[rng.integers(0, len(Y), len(Y))].mean(0)
            bb = B[rng.integers(0, len(B), len(B))].mean(0)
            boots.append(1 - float(yb @ bb / (np.linalg.norm(yb) * np.linalg.norm(bb))))
        rows.append({"slice_id": s, "cos_baseline": cos, "cos_ci_low": float(np.percentile(boots, 2.5)),
                     "cos_ci_high": float(np.percentile(boots, 97.5)), "baseline_noise_floor": noise,
                     "cos_baseline_corrected": cos - noise})
    return rows, noise


# ------------------------------------------------------------------------------------------
# Interpretation
# ------------------------------------------------------------------------------------------


def prototypes(X, labels, sentences, k, n):
    C = centroids(X, labels, k)
    out = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if not len(idx):
            continue
        sims = X[idx] @ C[c]
        out[c] = [sentences[i] for i in idx[np.argsort(-sims)[:n]]]
    return out


# ------------------------------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------------------------------


def process_lemma(lemma, axis, cfg, variant, methods, backend, slices_df, assign_df):
    import pandas as pd
    qc = cfg["quantify"]
    seed = int(qc.get("seed", 13))
    embed_dir = path_of(cfg, "embed_dir") / variant
    V = np.load(embed_dir / f"{lemma}.npy").astype(np.float32)
    meta = pd.read_parquet(embed_dir / f"{lemma}.parquet", columns=["row", "usage_id", "year", "sentence", "party_guess"])
    a = assign_df[assign_df.lemma == lemma].merge(meta, on=["row", "usage_id", "year"], how="left")
    samp = a[a.in_sample].sort_values(["slice_id", "row"]).reset_index(drop=True)
    X = unit(V[samp.row.to_numpy()])
    slice_ids = samp.slice_id.to_numpy()
    sl = slices_df[slices_df.lemma == lemma].set_index("slice_id")
    base = a[a.in_baseline]
    Xb = unit(V[base.row.to_numpy()]) if len(base) else None
    out = {}
    for method in methods:
        rng = np.random.default_rng(seed)
        W = None
        if method == "kmeans":
            labels, k, info = kmeans_stability(X, tuple(qc["kmeans_k_range"]), int(qc["kmeans_stability_resamples"]),
                                               float(qc["kmeans_stability_frac"]), seed)
        elif method == "ap":
            labels, k, info = ap_cluster(X, backend, int(qc["ap_max_fit_n"]), int(qc["ap_min_cluster_size"]), seed)
        elif method == "gmm":
            labels, k, info, W = gmm_labels(cfg, variant, lemma, samp.usage_id)
            if qc.get("distribution", "soft") == "hard":
                W = None
        else:
            raise ValueError(f"Unknown clustering method {method}")
        adj = adjacent_metrics(X, labels, slice_ids, k, rng, int(qc["n_permutations"]), int(qc["n_bootstrap"]),
                               int(qc.get("max_permutations", 20000)), W=W)
        info["distribution"] = "soft (mean GMM posterior)" if W is not None else "hard (cluster counts)"
        for r in adj:
            r.update({"lemma": lemma, "axis": axis, "method": method, "k": k,
                      "label_a": sl.loc[r["slice_a"], "label"], "label_b": sl.loc[r["slice_b"], "label"],
                      "boundary_year": int(sl.loc[r["slice_b"], "start_year"])})
        # Cosine to baseline (method independent, but stored per method for convenience).
        if Xb is not None and len(Xb) >= 4:
            Xall = np.vstack([X, Xb])
            sid = np.concatenate([slice_ids, np.full(len(Xb), -1)])
            bmask = np.concatenate([np.zeros(len(X), bool), np.ones(len(Xb), bool)])
            bc_rows, _ = baseline_cosine(Xall, sid, bmask, rng, int(qc["n_bootstrap"]))
            bc_rows = [r for r in bc_rows if r["slice_id"] >= 0]
            years_b = sorted(set(base.year))
            baseline_label = f"{years_b[0]}" if len(years_b) == 1 else f"{years_b[0]}-{years_b[-1]}"
        else:
            first = slice_ids == min(slice_ids)
            bc_rows, _ = baseline_cosine(X, slice_ids, first, rng, int(qc["n_bootstrap"]))
            baseline_label = f"first slice ({sl.iloc[0]['label']})"
        for r in bc_rows:
            r.update({"lemma": lemma, "axis": axis, "method": method, "baseline": baseline_label,
                      "label": sl.loc[r["slice_id"], "label"], "start_year": int(sl.loc[r["slice_id"], "start_year"]),
                      "end_year": int(sl.loc[r["slice_id"], "end_year"])})
        dist_rows = []
        for s in sorted(set(slice_ids.tolist())):
            p = dist_w((onehot(labels, k) if W is None else W)[slice_ids == s])
            for c in range(k):
                dist_rows.append({"lemma": lemma, "method": method, "slice_id": s, "label": sl.loc[s, "label"],
                                  "cluster": c, "share": float(p[c])})
        sentences = samp.sentence.fillna("").tolist()
        kws = cluster_keywords(sentences, labels, k, unit_members(cfg, lemma), int(qc["n_keywords"]))
        protos = prototypes(X, labels, sentences, k, int(qc["n_prototypes"]))
        sizes = Counter(labels.tolist())
        info_out = {"k": k, "sizes": {int(c): int(n) for c, n in sizes.items()}, **info,
                    "clusters": {int(c): {"keywords": kws.get(c, []), "prototypes": protos.get(c, [])} for c in range(k)}}
        labels_df = pd.DataFrame({"lemma": lemma, "method": method, "usage_id": samp.usage_id, "year": samp.year,
                                  "slice_id": slice_ids, "cluster": labels, "party_guess": samp.party_guess})
        out[method] = (adj, bc_rows, dist_rows, info_out, labels_df)
    return out


def build_shift_metrics(adj, bc, slices_df):
    """One row per lemma and temporal slice: change vs the previous slice and vs the baseline."""
    base = slices_df[["lemma", "slice_id", "temporal_slice", "start_year", "end_year", "n_sample"]] \
        if "temporal_slice" in slices_df else slices_df.assign(temporal_slice=slices_df.label)[
            ["lemma", "slice_id", "temporal_slice", "start_year", "end_year", "n_sample"]]
    a = adj.rename(columns={"slice_b": "slice_id", "label_a": "previous_slice", "jsd": "jsd_prev",
                            "js_distance": "js_distance_prev", "jsd_corrected": "jsd_prev_corrected",
                            "jsd_null_mean": "jsd_prev_null_mean", "jsd_p": "jsd_prev_p",
                            "jsd_ci_low": "jsd_prev_ci_low", "jsd_ci_high": "jsd_prev_ci_high",
                            "wd": "wasserstein_prev", "prt": "cosine_prev", "apd": "apd_prev",
                            "apd_corrected": "apd_prev_corrected", "apd_p": "apd_prev_p"})
    a = a[["lemma", "axis", "method", "k", "slice_id", "previous_slice", "jsd_prev", "jsd_prev_corrected",
           "jsd_prev_null_mean", "jsd_prev_p", "jsd_prev_ci_low", "jsd_prev_ci_high", "js_distance_prev",
           "wasserstein_prev", "cosine_prev", "apd_prev", "apd_prev_corrected", "apd_prev_p"]]
    b = bc[["lemma", "slice_id", "baseline", "cos_baseline", "cos_ci_low", "cos_ci_high",
            "baseline_noise_floor", "cos_baseline_corrected"]]
    out = base[base.lemma.isin(b.lemma)].merge(b, on=["lemma", "slice_id"], how="left") \
        .merge(a, on=["lemma", "slice_id"], how="left")
    out["axis"] = out.groupby("lemma")["axis"].transform(lambda x: x.ffill().bfill())
    out["method"] = out.groupby("lemma")["method"].transform(lambda x: x.ffill().bfill())
    first = ["lemma", "axis", "method", "slice_id", "temporal_slice", "start_year", "end_year", "n_sample",
             "previous_slice", "cos_baseline", "cos_baseline_corrected", "apd_prev_corrected", "apd_prev_p",
             "jsd_prev", "jsd_prev_corrected", "jsd_prev_p", "wasserstein_prev"]
    return out[first + [c for c in out.columns if c not in first]].sort_values(["lemma", "slice_id"])


def add_control_reference(shift, controls: list[str]):
    """Per year, compare each unit with the control lemmas whose slice covers that year:
    <metric>_vs_controls_z = (value - mean of controls) / sd of controls (>= 3 controls), and
    <metric>_above_controls = value larger than every control."""
    import pandas as pd
    ctrl = shift[shift.lemma.isin(controls)]
    out = shift.copy()
    for m, short in (("cos_baseline_corrected", "cos"), ("apd_prev_corrected", "apd")):
        ref = {}
        for r in ctrl.dropna(subset=[m]).itertuples():
            for y in range(int(r.start_year), int(r.end_year) + 1):
                ref.setdefault(y, []).append(getattr(r, m))
        z, above, n_ref = [], [], []
        for r in out.itertuples():
            vals = ref.get(int(r.start_year), [])
            v = getattr(r, m)
            n_ref.append(len(vals))
            if len(vals) >= 3 and pd.notna(v):
                sd = float(np.std(vals, ddof=1))
                z.append((v - float(np.mean(vals))) / sd if sd > 0 else np.nan)
                above.append(bool(v > max(vals)))
            else:
                z.append(np.nan)
                above.append(None)
        out[f"{short}_vs_controls_z"] = z
        out[f"{short}_above_controls"] = above
        out[f"{short}_n_controls"] = n_ref
    return out


def log_ranking(shift, method: str, top: int = 10) -> None:
    """Terminal summary, sense-free metrics first: distance from the baseline and adjacent-slice APD."""
    s = shift.dropna(subset=["cos_baseline_corrected"])
    if s.empty:
        return
    log.info("=" * 100)
    log.info("Furthest from baseline (cosine distance of slice prototype to the baseline, minus noise floor):")
    log.info("%-4s %-12s %-12s %-14s %9s %9s %7s", "rank", "lemma", "axis", "slice", "cos_corr", "z_ctrl", "above")
    far = s.loc[s.groupby("lemma").cos_baseline_corrected.idxmax()].sort_values("cos_baseline_corrected", ascending=False)
    for i, r in enumerate(far.head(top).itertuples(), 1):
        log.info("%-4d %-12s %-12s %-14s %9.4f %9.2f %7s", i, r.lemma, r.axis, r.temporal_slice,
                 r.cos_baseline_corrected, r.cos_vs_controls_z, r.cos_above_controls)
    a = shift.dropna(subset=["apd_prev_corrected"])
    if len(a):
        peak = a.loc[a.groupby("lemma").apd_prev_corrected.idxmax()].sort_values("apd_prev_corrected", ascending=False)
        log.info("Largest adjacent-slice change (noise-corrected APD, permutation p):")
        log.info("%-4s %-12s %-12s %-26s %9s %9s %9s %7s", "rank", "lemma", "axis", "slices", "APD_corr", "p",
                 "z_ctrl", "above")
        for i, r in enumerate(peak.head(top).itertuples(), 1):
            log.info("%-4d %-12s %-12s %-26s %9.4f %9.2g %9.2f %7s", i, r.lemma, r.axis,
                     f"{r.previous_slice} -> {r.temporal_slice}", r.apd_prev_corrected, r.apd_prev_p,
                     r.apd_vs_controls_z, r.apd_above_controls)
    log.info("Sense-based JSD/WD (%s) are in shift_metrics.csv as interpretation aids only.", method)
    log.info("=" * 100)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--lemmas", nargs="*", default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "04_quantify", args.verbose)
    import pandas as pd
    set_seed(int(cfg["quantify"].get("seed", 13)))
    variant = args.variant or cfg["embed"]["target_handling"][0]
    methods = args.methods or cfg["quantify"]["methods"]
    slice_dir = path_of(cfg, "slice_dir") / variant
    try:
        slices_df = pd.read_parquet(slice_dir / "slices.parquet")
        assign_df = pd.read_parquet(slice_dir / "assignments.parquet")
    except FileNotFoundError:
        log.error("Slices for variant '%s' not found in %s; run 03 first", variant, slice_dir)
        return 1
    backend = Backend(args.device)
    log.info("Similarity backend: %s", "CUDA" if backend.torch is not None else "NumPy (CPU)")

    lemmas = analysis_lemmas(cfg)
    todo = [l for l in (args.lemmas or lemmas) if l in set(slices_df.lemma)]
    collected = {m: ([], [], [], {}, []) for m in methods}
    failures = 0
    for lemma in todo:
        n_slices = int((slices_df.lemma == lemma).sum())
        if n_slices < 2:
            log.warning("%s: fewer than 2 slices, skipped", lemma)
            continue
        try:
            with timed(log, f"{lemma} ({n_slices} slices)"):
                res = process_lemma(lemma, lemmas[lemma], cfg, variant, methods, backend, slices_df, assign_df)
        except Exception as exc:  # noqa: BLE001 - keep going with other lemmas
            failures += 1
            log.exception("%s failed: %s", lemma, exc)
            continue
        for m, (adj, bc, dist, info, labels_df) in res.items():
            c = collected[m]
            c[0].extend(adj); c[1].extend(bc); c[2].extend(dist); c[3][lemma] = info; c[4].append(labels_df)
            log.info("  %-6s k=%d  max JSD %.3f  max corrected %.3f", m, info["k"],
                     max((r["jsd"] for r in adj), default=float("nan")),
                     max((r["jsd_corrected"] for r in adj), default=float("nan")))

    for m, (adj, bc, dist, info, labels) in collected.items():
        out = path_of(cfg, "results_dir") / variant / m
        out.mkdir(parents=True, exist_ok=True)
        if not adj:
            log.warning("No results for method %s", m)
            continue
        for name, rows in (("adjacent_metrics", adj), ("baseline_cosine", bc)):
            df = pd.DataFrame(rows)
            atomic_write_parquet(df, out / f"{name}.parquet")
            df.to_csv(out / f"{name}.csv", index=False)
        shift = add_control_reference(build_shift_metrics(pd.DataFrame(adj), pd.DataFrame(bc), slices_df),
                                      [c for c in cfg.get("controls", [])])
        shift.to_csv(out / "shift_metrics.csv", index=False)
        atomic_write_parquet(shift, out / "shift_metrics.parquet")
        log_ranking(shift, m)
        atomic_write_parquet(pd.DataFrame(dist), out / "sense_distributions.parquet")
        atomic_write_parquet(pd.concat(labels, ignore_index=True), out / "usage_labels.parquet")
        (out / "clusters.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        log.info("Wrote %s results to %s", m, out)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
