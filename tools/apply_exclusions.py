#!/usr/bin/env python3
"""Apply preprocess.exclude_sittings, the 'is_birligi' / 'gumruk_birligi' entity patterns and
canonical party labels (lsc_common.canonical_party) to existing 01 outputs.

Use it to update existing outputs without a full 01 rerun (about 3 h). A fresh 01 run applies
the same rules itself and should give the same usages.
The pattern is matched on normalize_tr(context) (same length as the text), and a usage is dropped
when its target span lies inside a match, as in EntityMatcher. counts.parquet: n_kept / n_total
are reduced; speech_tokens and per_million_tokens are not recomputed for the dropped sittings.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lsc_common import canonical_party, load_config, normalize_tr, path_of  # noqa: E402


def main() -> int:
    cfg = load_config(None)
    d = path_of(cfg, "interim_dir")
    bad = set(cfg["preprocess"].get("exclude_sittings") or [])
    pats = [re.compile(e["pattern"]) for e in cfg["entity_patterns"] if e["name"] in ("is_birligi", "gumruk_birligi")]

    u = pd.read_parquet(d / "usages.parquet")
    in_bad = u.sitting_id.isin(bad)

    def inside(r) -> bool:
        return any(m.start() <= r.tgt_start and r.tgt_end <= m.end() for p in pats for m in p.finditer(normalize_tr(r.context)))

    cand = u.index[(u.lemma == "birlik") & ~in_bad]
    is_b = pd.Series(False, index=u.index)
    is_b.loc[cand] = [inside(r) for r in u.loc[cand].itertuples()]
    drop = in_bad | is_b
    print(f"usages: {len(u)} -> {len(u) - drop.sum()} | sittings {in_bad.sum()} | iş/gümrük birliği {is_b.sum()}")
    u["party_guess"] = u.party_guess.map(canonical_party)
    print(u[in_bad].lemma.value_counts().head(10).to_string())

    c = pd.read_parquet(d / "counts.parquet")
    lost = u[drop].groupby(["year", "lemma"]).size()
    lost_ent = u[is_b].groupby(["year", "lemma"]).size()
    key = pd.MultiIndex.from_frame(c[["year", "lemma"]])
    c["n_kept"] -= lost.reindex(key, fill_value=0).to_numpy()
    c["n_total"] -= u[in_bad].groupby(["year", "lemma"]).size().reindex(key, fill_value=0).to_numpy()
    c["n_excluded_entity"] += lost_ent.reindex(key, fill_value=0).to_numpy()

    u[~drop].to_parquet(d / "usages.parquet", index=False)
    c.to_parquet(d / "counts.parquet", index=False)
    for name in ("processed_sentences", "turns"):
        t = pd.read_parquet(d / f"{name}.parquet")
        t["party_guess"] = t.party_guess.map(canonical_party)
        t[~t.sitting_id.isin(bad)].to_parquet(d / f"{name}.parquet", index=False)
        print(f"{name}: {len(t)} -> {(~t.sitting_id.isin(bad)).sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
