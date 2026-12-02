#!/usr/bin/env python3
"""02 - BERTurk contextual embeddings and per-lemma word sense induction (PCA + GMM/BIC).

Stage 1: embed (GPU)
--------------------
Input: interim_dir/usages.parquet from 01: one row per target occurrence, with the sentence,
its context (neighbouring sentences of the same speech) and character offsets of the target.
For every usage (capped at embed.max_per_year per lemma and year):
  * build the model input according to embed.target_handling (default 'toklem': the inflected
    target is replaced by its lemma, so 'milletimizin' and 'millete' do not cluster by form;
    Laicher et al. 2021);
  * tokenise with offsets, find the WordPieces covering the target, crop a window of at most
    embed.max_length pieces centred on it;
  * average hidden states of layers 8, 9, 10 (embed.layers) and mean-pool over the target's
    pieces -> one L2-normalised 768-d vector per usage.
Vectors are cached per lemma (float16 .npy + metadata .parquet) and reused on later runs.

Stage 2: cluster (CPU), independently for each lemma
---------------------------------------------------
The senses are interpretation material (what kinds of usage a word has and how
their shares move), not the primary measure of change: the rule below did not pass a pseudo-word
test (tools/validate_clustering.py: two merged lemmas gave k = 3; a 90/10 mixture gave k = 1).
Change is measured with the sense-free metrics of 04 (cosine to baseline, noise-corrected APD).
  1. Fit sample: a fixed number of usages per lemma (cluster.fit_total, default 1500), spread
     as evenly over the years as the data allow (thin years give all they have), so heavily
     debated years do not define the senses on their own. A fixed size matters: with BIC, the
     preferred k grows with n, and on fit sets of about 8,000 vectors BIC chose k = 10-12
     for almost every lemma, the stable control words included.
  2. Dimensionality reduction to cluster.pca_components (default 20) dimensions with PCA,
     fitted on the fit sample and applied to all usages. UMAP is available
     (cluster.reduction: umap) but is not the default: on synthetic data with 3 known senses,
     UMAP-20 found 4 senses (ARI 0.77) and UMAP-5 split a stable word into 9, while PCA found
     exactly 3 for all three test words (ARI 1.0).
  3. Number of senses. Gaussian Mixture Models for k = 1 .. cluster.k_max (default 8) on the
     fit sample; k_bic is the smallest k whose BIC is within cluster.bic_tolerance of the
     minimum. Then, from k_bic downwards, the first k is kept that satisfies both
       (a) every sense holds >= cluster.min_cluster_share (default 5%) of all usages, and
       (b) refits with the same k on cluster.stability_runs (default 5) independently drawn fit
           80% subsamples agree with the main labelling: mean adjusted Rand index >=
           stability_min_ari (default 0.8).
     If no k > 1 passes, k = 1 (one sense). Every rejected k and its reason is stored in the
     JSON ('selection').
  4. Every usage gets a cluster_id and its GMM posterior (cluster_probability). With UMAP
     the clusters look more separated than they are, so these posteriors are close to 1 almost
     everywhere and are not calibrated. centroid_margin (cosine to the own sense centroid minus cosine to the
     nearest other centroid, in the original 768-d space) is the better measure of how clearly a
     usage belongs to its sense; values near 0 mark ambiguous or bridging usages.
  5. For interpretation: the 10 usages closest to each sense centroid (distinct sentences), distinctive
     keywords (tf-idf), and the cluster's share per year. An empty 'label' field is left for
     manual labelling.

Outputs
-------
embed_dir/<variant>/<lemma>.{npy,parquet,json}   cached vectors + metadata (also used by 03/04)
embed_dir/fragmentation.csv                      how BERTurk splits each lemma's frequent forms
results_dir/<variant>/gmm/clustered_senses.parquet
    year, term_no, session_date, speaker_name, lemma, original_sentence, cluster_id,
    cluster_probability (+ cluster_posteriors [full GMM posterior vector], centroid_margin,
    centroid_similarity, usage_id, axis, party_guess, role, surface)
results_dir/<variant>/gmm/sense_interpretations.json
    per lemma: k, BIC curve, and per cluster: size, keywords, 10 central sentences,
    share by year, empty 'label' / 'notes' fields
results_dir/<variant>/gmm/sense_labels_template.csv   one row per lemma x cluster to fill in

Usage
-----
  python 02_embed_and_cluster.py                           # embed (CUDA if available) + cluster
  python 02_embed_and_cluster.py --stage cluster           # re-cluster cached vectors only
  python 02_embed_and_cluster.py --lemmas millet ulus --batch-size 32
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np

from lsc_common import (
    analysis_lemmas, atomic_write_parquet, cluster_keywords, concept_units, get_device, load_config,
    path_of, set_seed, setup_logging, timed, unit_members,
)

log = logging.getLogger("tbmm_lsc")

USAGE_COLUMNS = ["usage_id", "lemma", "axis", "surface", "year", "term_no", "session_date",
                 "speaker_name", "role", "party_guess", "entity", "excluded", "sentence", "context",
                 "tgt_start", "tgt_end", "root_end"]


# ==========================================================================================
# Stage 1: embedding
# ==========================================================================================


def sample_per_year(df, cap: int, seed: int, key: str):
    """Deterministic random sample of at most `cap` rows per year (stable across runs)."""
    import pandas as pd
    parts = []
    for year, g in df.groupby("year", sort=True):
        if len(g) > cap:
            h = int(hashlib.md5(f"{key}|{year}|{seed}".encode()).hexdigest()[:8], 16)
            g = g.sort_values("usage_id").sample(n=cap, random_state=h)
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]


def build_input(row, variant: str) -> tuple[str, int, int]:
    """(text, target_start, target_end) for one usage under a target-handling variant.
      raw      original context, pool over the whole inflected surface form
      toklem   surface form replaced by the lemma (capitalised like the original)
      rootspan original context, pool only over pieces overlapping the stem"""
    ctx, s, e = row.context, int(row.tgt_start), int(row.tgt_end)
    if variant == "raw":
        return ctx, s, e
    if variant == "rootspan":
        return ctx, s, max(s + 1, min(int(row.root_end), e))
    if variant == "toklem":
        lemma = row.lemma
        if ctx[s:e][:1].isupper():
            lemma = ("İ" + lemma[1:]) if lemma[0] == "i" else lemma[0].upper() + lemma[1:]
        return ctx[:s] + lemma + ctx[e:], s, s + len(lemma)
    raise ValueError(f"Unknown target handling variant: {variant}")


class Encoder:
    """BERTurk wrapper: offset-aware tokenisation, windowing, layer averaging, subword pooling."""

    def __init__(self, model_name: str, layers: list[int], max_length: int, device, fp16: bool):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if not self.tok.is_fast:
            raise RuntimeError("A fast tokenizer is required (character offsets)")
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        n_layers = self.model.config.num_hidden_layers
        bad = [l for l in layers if not 0 <= l <= n_layers]
        if bad:
            raise ValueError(f"Layers {bad} outside 0..{n_layers} (0 = embedding layer)")
        self.layers, self.max_length, self.device = layers, max_length, device
        self.autocast = fp16 and device.type == "cuda"
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def prepare(self, text: str, span: tuple[int, int]):
        """Tokenise; locate the WordPieces covering `span`; crop a window centred on them.
        Returns (input_ids, target_positions, truncated) or None if the target cannot be found."""
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs, ids = enc["offset_mapping"], enc["input_ids"]
        tgt = [i for i, (a, b) in enumerate(offs) if b > span[0] and a < span[1] and b > a]
        if not tgt:
            return None
        budget, truncated = self.max_length - 2, False
        if len(ids) > budget:
            truncated = True
            centre = (tgt[0] + tgt[-1]) // 2
            start = max(0, min(centre - budget // 2, len(ids) - budget))
            ids = ids[start:start + budget]
            tgt = [i - start for i in tgt if start <= i < start + budget]
            if not tgt:
                return None
        return [self.tok.cls_token_id] + ids + [self.tok.sep_token_id], [i + 1 for i in tgt], truncated

    def _encode_batch(self, batch):
        torch = self.torch
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), max_len), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(batch), max_len), dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.float32)
        for i, (ids, tgt) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            attn[i, :len(ids)] = 1
            mask[i, tgt] = 1.0
        input_ids, attn, mask = input_ids.to(self.device), attn.to(self.device), mask.to(self.device)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.autocast):
            out = self.model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
            # Average of the selected layers (hidden_states[0] is the embedding layer).
            hs = torch.stack([out.hidden_states[l] for l in self.layers], 0).float().mean(0)
            # Mean over the target's WordPieces only.
            vec = (hs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            vec = torch.nn.functional.normalize(vec, dim=-1)
        return vec.cpu().numpy().astype(np.float32)

    def encode_all(self, items, batch_size: int, desc: str) -> np.ndarray:
        """Length-sorted batches (less padding); halves the batch size on CUDA out-of-memory."""
        from tqdm import tqdm
        torch = self.torch
        order = np.argsort([len(ids) for ids, _ in items])
        out = np.zeros((len(items), self.model.config.hidden_size), dtype=np.float32)
        i, bs = 0, batch_size
        with tqdm(total=len(items), desc=desc, unit="usage", leave=False, dynamic_ncols=True) as bar:
            while i < len(order):
                idx = order[i:i + bs]
                try:
                    out[idx] = self._encode_batch([items[j] for j in idx])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    log.warning("CUDA out of memory; batch size reduced to %d", bs)
                    continue
                i += len(idx)
                bar.update(len(idx))
        return out


def fragmentation_report(encoder: Encoder, usages, lemmas: list[str], out: Path) -> None:
    """How BERTurk splits each lemma and its most frequent surface forms."""
    import pandas as pd
    rows = []
    for lem in lemmas:
        pcs = encoder.tok.tokenize(lem)
        rows.append({"lemma": lem, "form": lem, "pieces": " ".join(pcs), "n_pieces": len(pcs), "count": None})
        for form, cnt in usages[usages.lemma == lem]["surface"].value_counts().head(5).items():
            pcs = encoder.tok.tokenize(form)
            rows.append({"lemma": lem, "form": form, "pieces": " ".join(pcs), "n_pieces": len(pcs), "count": int(cnt)})
    pd.DataFrame(rows).to_csv(out, index=False)


def embed_stage(cfg: dict, lemmas: list[str], variant: str, device_pref: str, batch_size: int | None,
                overwrite: bool) -> int:
    import pandas as pd
    import torch
    ec = cfg["embed"]
    seed = int(ec.get("seed", 13))
    usages_path = path_of(cfg, "interim_dir") / "usages.parquet"
    if not usages_path.exists():
        log.error("%s not found; run 01_preprocess_parliament.py first", usages_path)
        return 1
    usages = pd.read_parquet(usages_path, columns=USAGE_COLUMNS, filters=[("lemma", "in", lemmas)])
    usages = usages[~usages["excluded"]]
    log.info("%d usages available for %d lemmas", len(usages), len(lemmas))

    device = get_device(device_pref)
    if device.type == "cuda":
        log.info("Device: CUDA (%s, %.1f GB)", torch.cuda.get_device_name(0),
                 torch.cuda.get_device_properties(0).total_memory / 2**30)
    else:
        log.warning("Device: CPU - embedding will be slow; use a CUDA build of torch for GPU support")
    with timed(log, f"Loading {ec['model_name']}"):
        encoder = Encoder(ec["model_name"], list(ec["layers"]), int(ec["max_length"]), device,
                          bool(ec.get("fp16", True)))
    embed_root = path_of(cfg, "embed_dir")
    fragmentation_report(encoder, usages, lemmas, embed_root / "fragmentation.csv")
    out_dir = embed_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    bs = batch_size or int(ec.get("batch_size", 64))
    prov_base = {"model": ec["model_name"], "layers": list(ec["layers"]), "max_length": ec["max_length"],
                 "max_per_year": ec["max_per_year"], "seed": seed, "variant": variant}

    failures = 0
    for li, lem in enumerate(lemmas, 1):
        npy, meta_path, prov_path = out_dir / f"{lem}.npy", out_dir / f"{lem}.parquet", out_dir / f"{lem}.json"
        prov = {**prov_base, "lemma": lem}
        if npy.exists() and prov_path.exists() and not overwrite:
            old = json.loads(prov_path.read_text(encoding="utf-8"))
            if all(old.get(k) == v for k, v in prov.items()):
                # Usages dropped in 01 since caching (excluded sittings or phrases) are removed from
                # the cache; nothing is re-embedded.
                meta = pd.read_parquet(meta_path)
                valid = meta.usage_id.isin(set(usages.loc[usages.lemma == lem, "usage_id"]))
                if not valid.all():
                    vecs = np.load(npy)[valid.to_numpy()]
                    meta = meta[valid].reset_index(drop=True)
                    meta["row"] = np.arange(len(meta))
                    tmp = npy.with_suffix(".tmp.npy")
                    np.save(tmp, vecs)
                    tmp.replace(npy)
                    atomic_write_parquet(meta, meta_path)
                    old.update(n_usages=int(len(meta)),
                               n_by_year={int(k): int(v) for k, v in meta.year.value_counts().sort_index().items()})
                    prov_path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
                    log.info("[%d/%d] %s: removed %d cached usages no longer in usages.parquet",
                             li, len(lemmas), lem, int((~valid).sum()))
                else:
                    log.info("[%d/%d] %s: cached embeddings up to date", li, len(lemmas), lem)
                continue
        df = sample_per_year(usages[usages.lemma == lem], int(ec["max_per_year"]), seed, lem)
        if df.empty:
            log.warning("[%d/%d] %s: no usages, skipped", li, len(lemmas), lem)
            continue
        items, keep, truncated = [], [], []
        for i, row in enumerate(df.itertuples(index=False)):
            prep = encoder.prepare(*_split3(build_input(row, variant)))
            if prep is None:
                continue
            items.append(prep[:2])
            keep.append(i)
            truncated.append(prep[2])
        if len(keep) < len(df):
            log.warning("%s: %d usages could not be aligned to WordPieces and were skipped",
                        lem, len(df) - len(keep))
        t0 = time.time()
        try:
            vecs = encoder.encode_all(items, bs, desc=f"[{li}/{len(lemmas)}] {lem}")
        except Exception as exc:  # noqa: BLE001 - continue with the other lemmas
            failures += 1
            log.exception("%s: embedding failed: %s", lem, exc)
            continue
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
        meta = df.iloc[keep].drop(columns=["context"]).reset_index(drop=True)
        meta["row"] = np.arange(len(meta))
        meta["truncated"] = truncated
        meta["variant"] = variant
        tmp = npy.with_suffix(".tmp.npy")
        np.save(tmp, vecs.astype(np.float16))
        tmp.replace(npy)
        atomic_write_parquet(meta, meta_path)
        prov.update(n_usages=int(len(meta)), n_by_year={int(k): int(v) for k, v in meta.year.value_counts().sort_index().items()})
        prov_path.write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8")
        dt = time.time() - t0
        log.info("[%d/%d] %s: %d usages embedded in %.0fs (%.0f usages/s)", li, len(lemmas), lem,
                 len(meta), dt, len(meta) / max(dt, 1e-9))
    return failures


def build_concept_caches(cfg: dict, units: list[str], variant: str) -> int:
    """A pooled concept's cache is the concatenation of its members' cached vectors and metadata
    (column 'member_lemma' keeps the member). Rebuilt when a member cache is newer."""
    import pandas as pd
    edir = path_of(cfg, "embed_dir") / variant
    failures = 0
    for unit in units:
        spec = concept_units(cfg).get(unit)
        if not spec:
            continue
        members = [m for m in spec["members"] if (edir / f"{m}.npy").exists()]
        missing = sorted(set(spec["members"]) - set(members))
        if missing:
            log.warning("%s: members without embeddings: %s", unit, missing)
        if not members:
            failures += 1
            continue
        npy, meta_path, prov_path = edir / f"{unit}.npy", edir / f"{unit}.parquet", edir / f"{unit}.json"
        newest = max((edir / f"{m}.npy").stat().st_mtime for m in members)
        if npy.exists() and meta_path.exists() and npy.stat().st_mtime >= newest and prov_path.exists() \
                and json.loads(prov_path.read_text(encoding="utf-8")).get("members") == members:
            log.info("%s: concept cache up to date (%s)", unit, ", ".join(members))
            continue
        vecs = [np.load(edir / f"{m}.npy") for m in members]
        metas = []
        for m in members:
            mm = pd.read_parquet(edir / f"{m}.parquet")
            mm["member_lemma"] = m
            metas.append(mm)
        meta = pd.concat(metas, ignore_index=True)
        meta["lemma"] = unit
        meta["row"] = np.arange(len(meta))
        tmp = npy.with_suffix(".tmp.npy")
        np.save(tmp, np.vstack(vecs).astype(np.float16))
        tmp.replace(npy)
        atomic_write_parquet(meta, meta_path)
        prov_path.write_text(json.dumps({"concept": unit, "members": members, "variant": variant,
                                         "n_usages": int(len(meta)),
                                         "n_by_member": meta.member_lemma.value_counts().to_dict()},
                                        ensure_ascii=False, indent=1), encoding="utf-8")
        log.info("%s: concept cache built from %s (%d usages)", unit, ", ".join(members), len(meta))
    return failures


def _split3(t):
    text, a, b = t
    return text, (a, b)


# ==========================================================================================
# Stage 2: per-lemma sense clustering
# ==========================================================================================


def reduce_dims(X_fit: np.ndarray, X_all: np.ndarray, cc: dict, seed: int):
    """PCA (default) or UMAP (cosine), fitted on the fit sample and applied to all vectors."""
    method = cc.get("reduction", "pca")
    n_comp = int(cc.get("umap_components", 5) if method == "umap" else cc.get("pca_components", 20))
    n_comp = min(n_comp, X_fit.shape[0] - 2, X_fit.shape[1])
    if method == "umap":
        try:
            import warnings
            warnings.filterwarnings("ignore", message=".*n_jobs value.*", category=UserWarning)
            import umap
            reducer = umap.UMAP(n_components=n_comp, n_neighbors=min(int(cc.get("umap_neighbors", 30)), len(X_fit) - 1),
                                min_dist=float(cc.get("umap_min_dist", 0.0)), metric="cosine", random_state=seed)
            Z_fit = reducer.fit_transform(X_fit)
            return Z_fit, reducer.transform(X_all), f"umap-{n_comp}"
        except ImportError:
            log.warning("umap-learn not installed; falling back to PCA (pip install umap-learn)")
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_comp, random_state=seed).fit(X_fit)
    return pca.transform(X_fit), pca.transform(X_all), f"pca-{n_comp}"


def fit_sample(meta, cc: dict, seed: int, key: str):
    """Year-balanced fit sample of fixed size cluster.fit_total (water-filling over the years:
    the per-year cap is raised until the total is reached, so thin years contribute everything)."""
    total = cc.get("fit_total")
    if not total:
        return sample_per_year(meta, int(cc.get("fit_per_year", 300)), seed, key)
    total = int(total)
    sizes = meta.groupby("year").size()
    if sizes.sum() <= total:
        return meta.copy()
    cap = max(1, math.ceil(total / len(sizes)))
    while sizes.clip(upper=cap).sum() < total:
        cap += 1
    fit = sample_per_year(meta, cap, seed, key)
    if len(fit) > total:
        h = int(hashlib.md5(f"{key}|trim|{seed}".encode()).hexdigest()[:8], 16)
        fit = fit.sort_values("usage_id").sample(n=total, random_state=h)
    return fit


def fit_gmm(Z: np.ndarray, k: int, cc: dict, seed: int):
    from sklearn.mixture import GaussianMixture
    return GaussianMixture(n_components=k, covariance_type=cc.get("covariance_type", "full"),
                           n_init=int(cc.get("n_init", 3)), reg_covar=float(cc.get("reg_covar", 1e-4)),
                           max_iter=500, random_state=seed).fit(Z)


def select_gmm(Z: np.ndarray, cc: dict, seed: int):
    """Fit GMMs for k = 1..k_max; k_bic = the smallest k with BIC within `bic_tolerance` of the best."""
    k_max = min(int(cc.get("k_max", 8)), max(1, len(Z) // int(cc.get("min_cluster_size", 20))))
    bics, models = {}, {}
    for k in range(1, k_max + 1):
        try:
            g = fit_gmm(Z, k, cc, seed)
        except ValueError as exc:  # ill-conditioned covariance for large k
            log.debug("GMM k=%d failed: %s", k, exc)
            break
        bics[k], models[k] = float(g.bic(Z)), g
    best = min(bics.values())
    k = min(k for k, b in bics.items() if b <= best + float(cc.get("bic_tolerance", 10.0)))
    return models, k, bics


def choose_k(models: dict, k_bic: int, Z_all: np.ndarray, resamples: list, cc: dict, seed: int):
    """From k_bic downwards, the first k whose senses are all large enough and reproduce on
    resampled fits. `resamples` holds (Z_fit, Z_all) pairs from independent fit samples."""
    from sklearn.metrics import adjusted_rand_score
    min_share = float(cc.get("min_cluster_share", 0.05))
    min_ari = float(cc.get("stability_min_ari", 0.8))
    selection = []
    for k in range(k_bic, 1, -1):
        labels = models[k].predict(Z_all)
        share = float(np.bincount(labels, minlength=k).min() / len(labels))
        rec = {"k": k, "min_share": round(share, 4)}
        if share < min_share:
            selection.append({**rec, "decision": f"rejected: a sense holds < {min_share:.0%} of usages"})
            continue
        aris = [float(adjusted_rand_score(labels, fit_gmm(Zr_fit, k, cc, seed + r).predict(Zr_all)))
                for r, (Zr_fit, Zr_all) in enumerate(resamples, 1)]
        rec.update(ari=[round(a, 3) for a in aris], mean_ari=round(float(np.mean(aris)), 3) if aris else None)
        if aris and np.mean(aris) < min_ari:
            selection.append({**rec, "decision": f"rejected: mean ARI < {min_ari}"})
            continue
        selection.append({**rec, "decision": "kept"})
        return k, selection
    selection.append({"k": 1, "decision": "kept" if k_bic == 1 else "kept (no larger k passed)"})
    return 1, selection


def cluster_lemma(lem: str, axis: str, cfg: dict, variant: str):
    import pandas as pd
    cc, seed = cfg["cluster"], int(cfg["cluster"].get("seed", 13))
    edir = path_of(cfg, "embed_dir") / variant
    V = np.load(edir / f"{lem}.npy").astype(np.float32)
    meta = pd.read_parquet(edir / f"{lem}.parquet")
    if len(meta) < int(cc.get("min_usages", 100)):
        log.warning("%s: only %d usages; too few for sense induction, skipped", lem, len(meta))
        return None
    fit = fit_sample(meta, cc, seed, f"fit|{lem}")
    fit_rows = fit.row.to_numpy()
    with timed(log, f"{lem}: reduction on {len(fit_rows)} fit vectors, {len(V)} total"):
        Z_fit, Z_all, red = reduce_dims(V[fit_rows], V, cc, seed)
    with timed(log, f"{lem}: GMM model selection"):
        models, k_bic, bics = select_gmm(Z_fit, cc, seed)
        # Independent fit samples (own PCA each) for the stability criterion.
        n_runs = int(cc.get("stability_runs", 5))
        resamples = []
        for r in range(1, n_runs + 1):
            # an 80% subsample, so the resamples differ even when the lemma has <= fit_total usages
            fit_r = fit_sample(meta, cc, seed + r, f"fit|{lem}").sample(
                frac=float(cc.get("stability_frac", 0.8)), random_state=seed + r).row.to_numpy()
            Zr_fit, Zr_all, _ = reduce_dims(V[fit_r], V, cc, seed + r)
            resamples.append((Zr_fit, Zr_all))
        k, selection = choose_k(models, k_bic, Z_all, resamples, cc, seed) if k_bic > 1 else (1, [{"k": 1, "decision": "kept"}])
    gmm = models[k]
    kept = next(s_ for s_ in selection if s_["k"] == k)
    stability = {"runs": n_runs, "k_bic": int(k_bic), "ari_with_main": kept.get("ari", []),
                 "mean_ari": kept.get("mean_ari", 1.0 if k == 1 else None),
                 "stable": k == 1 or (kept.get("mean_ari") or 0) >= float(cc.get("stability_min_ari", 0.8))}
    proba = gmm.predict_proba(Z_all)
    labels = proba.argmax(1)
    # Order clusters by size (cluster 0 = most frequent sense) for readable output.
    order = np.argsort(-np.bincount(labels, minlength=k))
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    labels = remap[labels]
    proba = proba[:, order]
    conf = proba.max(1)
    # UMAP exaggerates the separation between clusters, so GMM posteriors computed in UMAP space
    # are close to 1 for almost every usage. A calibrated alternative in the original 768-d space:
    # cosine similarity to the usage's own sense centroid minus that to the nearest other centroid.
    Vn = V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)
    C = np.stack([Vn[labels == c].mean(0) for c in range(k)])
    C /= np.clip(np.linalg.norm(C, axis=1, keepdims=True), 1e-12, None)
    sims = Vn @ C.T
    own = sims[np.arange(len(labels)), labels]
    other = np.where(np.arange(k)[None, :] == labels[:, None], -np.inf, sims).max(1) if k > 1 else np.full(len(labels), np.nan)
    margin = own - other

    out = pd.DataFrame({
        "year": meta.year.astype(int), "term_no": meta.term_no.astype(int), "session_date": meta.session_date,
        "speaker_name": meta.speaker_name, "lemma": lem, "original_sentence": meta.sentence,
        "cluster_id": labels.astype(int), "cluster_probability": conf.astype(float),
        "centroid_margin": margin.astype(float), "centroid_similarity": own.astype(float),
        "cluster_posteriors": [row.astype(float).round(5).tolist() for row in proba],
        "usage_id": meta.usage_id, "axis": axis, "surface": meta.surface,
        "party_guess": meta.party_guess, "role": meta.role})

    # Interpretation material for manual sense labelling.
    n_proto = int(cc.get("n_prototypes", 10))
    kws = cluster_keywords(meta.sentence.fillna("").tolist(), labels, k, unit_members(cfg, lem),
                           int(cc.get("n_keywords", 15)))
    share = pd.crosstab(out.year, out.cluster_id, normalize="index")
    clusters = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        # Most typical usages: highest similarity to the sense centroid in the original space,
        # one per distinct sentence (a sentence can contain the lemma twice).
        top, seen = [], set()
        for i in idx[np.argsort(-own[idx])]:
            if meta.sentence.iloc[i] in seen:
                continue
            seen.add(meta.sentence.iloc[i])
            top.append(i)
            if len(top) == n_proto:
                break
        clusters[str(c)] = {
            "label": "", "notes": "",
            "size": int(len(idx)), "share_of_usages": round(len(idx) / len(labels), 4),
            "mean_probability": round(float(conf[idx].mean()), 3) if len(idx) else None,
            "keywords": kws.get(c, []),
            "mean_centroid_margin": round(float(np.nanmean(margin[idx])), 4) if len(idx) else None,
            "central_sentences": [{"year": int(meta.year.iloc[i]), "speaker": meta.speaker_name.iloc[i],
                                   "role": meta.role.iloc[i], "centroid_similarity": round(float(own[i]), 3),
                                   "sentence": meta.sentence.iloc[i]} for i in top],
            "share_by_year": {int(y): round(float(v), 3) for y, v in share[c].items()} if c in share else {},
        }
    info = {"lemma": lem, "axis": axis, "k": int(k), "reduction": red, "n_usages": int(len(meta)),
            "n_fit": int(len(fit_rows)), "bic": {int(kk): round(v, 1) for kk, v in bics.items()},
            "low_confidence_share": round(float((conf < 0.6).mean()), 4),
            "ambiguous_share": round(float(np.nanmean(margin < 0.02)), 4) if k > 1 else None,
            "stability": stability, "selection": selection,
            "clusters": clusters}
    return out, info


def cluster_stage(cfg: dict, lemmas: dict, variant: str) -> int:
    import pandas as pd
    out_dir = path_of(cfg, "results_dir") / variant / "gmm"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, interp, label_rows, failures = [], {}, [], 0
    edir = path_of(cfg, "embed_dir") / variant
    for lem, axis in lemmas.items():
        if not (edir / f"{lem}.npy").exists():
            log.warning("%s: no cached embeddings (run the embed stage first)", lem)
            continue
        try:
            res = cluster_lemma(lem, axis, cfg, variant)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            log.exception("%s: clustering failed: %s", lem, exc)
            continue
        if res is None:
            continue
        df, info = res
        frames.append(df)
        interp[lem] = info
        st = info.get("stability") or {}
        log.info("%-11s k=%d senses (BIC: %s) | sizes %s | %s | ambiguous (centroid margin < 0.02): %s | mean ARI=%s",
                 lem, info["k"], st.get("k_bic", "-"), [c["size"] for c in info["clusters"].values()], info["reduction"],
                 "n/a" if info["ambiguous_share"] is None else f"{100 * info['ambiguous_share']:.0f}%",
                 st.get("mean_ari", "-"))
        if st and not st["stable"]:
            log.warning("%s: senses are not stable across resampled fits (k=%d, ARI %s)",
                        lem, info["k"], st["ari_with_main"])
        for c, cinfo in info["clusters"].items():
            label_rows.append({"lemma": lem, "axis": axis, "cluster_id": int(c), "size": cinfo["size"],
                               "keywords": ", ".join(cinfo["keywords"][:8]), "label": "", "notes": ""})
    if not frames:
        log.error("No lemma could be clustered")
        return failures + 1
    atomic_write_parquet(pd.concat(frames, ignore_index=True), out_dir / "clustered_senses.parquet")
    (out_dir / "sense_interpretations.json").write_text(json.dumps(interp, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(label_rows).to_csv(out_dir / "sense_labels_template.csv", index=False)
    log.info("Wrote clustered_senses.parquet, sense_interpretations.json and sense_labels_template.csv to %s", out_dir)
    return failures


# ==========================================================================================
# Driver
# ==========================================================================================


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", choices=["all", "embed", "cluster"], default="all")
    ap.add_argument("--lemmas", nargs="*", help="subset of lemmas (default: all targets + controls)")
    ap.add_argument("--variant", default=None, help="target handling: toklem | raw | rootspan")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true", help="re-embed even if cached vectors exist")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "02_embed_cluster", args.verbose)
    set_seed(int(cfg["embed"].get("seed", 13)))
    all_lemmas = analysis_lemmas(cfg)
    unknown = set(args.lemmas or []) - set(all_lemmas)
    if unknown:
        log.warning("Ignoring lemmas not in config: %s", sorted(unknown))
    lemmas = {l: a for l, a in all_lemmas.items() if not args.lemmas or l in args.lemmas}
    variant = args.variant or cfg["embed"]["target_handling"][0]
    # Units are lemmas or pooled concepts; embedding works on member lemmas (incl. pool-only ones).
    to_embed = list(dict.fromkeys(m for u in lemmas for m in unit_members(cfg, u)))
    log.info("Stage: %s | variant: %s | units: %d (%d concepts) | lemmas to embed: %d", args.stage, variant,
             len(lemmas), sum(u in concept_units(cfg) for u in lemmas), len(to_embed))

    failures = 0
    if args.stage in ("all", "embed"):
        with timed(log, "Embedding"):
            failures += embed_stage(cfg, to_embed, variant, args.device, args.batch_size, args.overwrite)
    if args.stage in ("all", "embed", "cluster"):
        failures += build_concept_caches(cfg, list(lemmas), variant)
    if args.stage in ("all", "cluster"):
        with timed(log, "Sense clustering"):
            failures += cluster_stage(cfg, lemmas, variant)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
