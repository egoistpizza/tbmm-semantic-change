#!/usr/bin/env python3
"""Validate the sense-number rule of 02 on cached embeddings (no GPU needed).

1. Pseudo-words: usages of two or three unrelated lemmas are merged into one artificial word.
   The rule should find as many senses as lemmas and recover them (ARI against the true lemma).
   Caveat: with toklem each usage carries its own lemma token, so lemma identity is easier to
   separate than real senses; this test mainly checks the selection rule (sizes, skew, k).
2. Single lemmas: controls and targets are clustered as in 02. Stable everyday words should get
   few (<= 3), reproducible senses; a lemma that over-splits points to a problem in the rule.
   kuşak is a real two-sense check (generation vs fault-line / belt).

Writes results/controls/clustering_validation.csv.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lsc_common import load_config, path_of, setup_logging  # noqa: E402

m02 = importlib.import_module("02_embed_and_cluster")

PSEUDO = {  # name: [(lemma, n usages)]
    "kitap+araba": [("kitap", 3000), ("araba", 3000)],
    "kitap+araba+kahve": [("kitap", 1300), ("araba", 1300), ("kahve", 1300)],
    "kitap90+araba10": [("kitap", 4500), ("araba", 500)],
}
SINGLE = ["kitap", "araba", "kahve", "göz", "saat", "kapı", "akşam", "kalem",
          "millet", "halk", "aile", "insan", "birlik", "kuşak", "göç", "küresel"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default="toklem")
    ap.add_argument("--single", nargs="*", default=SINGLE)
    args = ap.parse_args()
    cfg = load_config(args.config)
    log = setup_logging(cfg, "validate_clustering")
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score

    src = path_of(cfg, "embed_dir") / args.variant
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="pseudo_"))
    try:
        pcfg = copy.deepcopy(cfg)
        pcfg["_paths"]["embed_dir"] = tmp
        (tmp / args.variant).mkdir(parents=True)
        rng = np.random.default_rng(13)
        for name, parts in PSEUDO.items():
            vecs, metas = [], []
            for lem, n in parts:
                V = np.load(src / f"{lem}.npy")
                meta = pd.read_parquet(src / f"{lem}.parquet")
                idx = np.sort(rng.choice(len(meta), size=min(n, len(meta)), replace=False))
                vecs.append(V[idx])
                mm = meta.iloc[idx].copy()
                mm["true_lemma"] = lem
                mm["usage_id"] = lem + ":" + mm.usage_id.astype(str)
                metas.append(mm)
            meta = pd.concat(metas, ignore_index=True)
            meta["row"] = np.arange(len(meta))
            np.save(tmp / args.variant / f"{name}.npy", np.concatenate(vecs))
            meta.to_parquet(tmp / args.variant / f"{name}.parquet")
            out, info = m02.cluster_lemma(name, "pseudo", pcfg, args.variant)
            ari = adjusted_rand_score(meta.true_lemma, out.cluster_id)
            ok = info["k"] == len(parts) and ari >= 0.8
            rows.append({"unit": name, "kind": "pseudo", "true_k": len(parts), "k": info["k"],
                         "k_bic": info["stability"]["k_bic"], "mean_ari_resamples": info["stability"]["mean_ari"],
                         "ari_vs_truth": round(ari, 3), "pass": ok,
                         "selection": "; ".join(f"k={s['k']}: {s['decision']}" for s in info["selection"])})
            log.info("%-18s true k=%d -> k=%d (BIC %d), ARI vs truth %.3f %s", name, len(parts), info["k"],
                     info["stability"]["k_bic"], ari, "PASS" if ok else "FAIL")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for lem in args.single:
        if not (src / f"{lem}.npy").exists():
            log.warning("%s: no cached embeddings", lem)
            continue
        out, info = m02.cluster_lemma(lem, "single", cfg, args.variant)
        st = info["stability"]
        ok = info["k"] <= 3 and st["stable"]
        kws = {c: v["keywords"][:6] for c, v in info["clusters"].items()}
        rows.append({"unit": lem, "kind": "single", "true_k": None, "k": info["k"], "k_bic": st["k_bic"],
                     "mean_ari_resamples": st["mean_ari"], "ari_vs_truth": None, "pass": ok,
                     "selection": "; ".join(f"k={s['k']}: {s['decision']}" for s in info["selection"]),
                     "sizes": [v["size"] for v in info["clusters"].values()], "keywords": kws})
        log.info("%-18s k=%d (BIC %d), mean ARI %s, sizes %s %s | %s", lem, info["k"], st["k_bic"], st["mean_ari"],
                 [v["size"] for v in info["clusters"].values()], "ok" if ok else "CHECK", kws)
    res = pd.DataFrame(rows)
    out_dir = path_of(cfg, "results_dir") / "controls"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "clustering_validation.csv", index=False)
    log.info("Wrote %s", out_dir / "clustering_validation.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
