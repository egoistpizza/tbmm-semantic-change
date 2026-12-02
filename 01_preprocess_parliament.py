#!/usr/bin/env python3
"""01 - Clean TBMM transcripts, segment MP speeches, lemmatize, keep target-term sentences.

Set A of the study (config.targets + pooled-concept members + controls) is extracted here for the
semantic-shift stages 02-05. Set B (config.mining) is mined by 06 from the cleaned turns.

Pipeline per sitting (runs in parallel worker processes)
------------------------------------------------------
1. Proceedings only: keep text from the first "Açılma Saati" to the last "Kapanma Saati".
   This drops the table of contents before the sitting and the annexes after it (written
   questions and answers, vote tables).
2. Speaker turns: every paragraph matching lsc_common.SPEAKER_LINE_RE opens a turn
   ("AD SOYAD (İl) – ...", "BAŞKAN – ...", "... BAKANI ... - ..."). Agenda headings
   ("IV.- ...", "A) ...", "1.- ...") close the current turn. Turns by the chair (BAŞKAN) and the
   clerks (KÂTİP ÜYE) are dropped; ministers and committee spokespeople are kept but labelled
   (config: preprocess.drop_government_turns / drop_committee_turns).
3. Procedural noise: stage directions in parentheses ("(AK PARTİ sıralarından alkışlar)",
   "(Gürültüler)", microphone cut-offs), opening greetings, voting rituals ("Maddeyi oylarınıza
   sunuyorum. Kabul edenler... Kabul etmeyenler... Kabul edilmiştir.") and chairing formulas
   are removed. Applauding benches are recorded first: they give a rough guess of the speaker's
   party. Oath turns and sentences repeated within one sitting are dropped (the MP oath would
   otherwise flood election years with identical 'devlet/vatan/millet' contexts).
   Honorific formulas are reduced, not dropped (config.honorific_reduction): "aziz milletimiz"
   becomes "milletimiz", so the target counts as an ordinary usage; the unreduced sentence is kept.
4. Sentences: rule-based Turkish sentence splitter (abbreviation and ordinal aware).
5. Target detection, two stages:
   a. Prefilter: a generated index of every inflected form of the extracted lemmas
      (lsc_common.generate_forms) flags candidate sentences in microseconds. Derived words
      ('milletvekili', 'Türkiye', 'Kürtçe', 'vatandaş', 'emekli', 'ulusal') are not flagged.
   b. Lemmatization of the candidate sentences only (Zemberek, in every worker; or Trankit on
      the GPU, in the main process). Each target token gets a status:
        confirmed  rule matcher and lemmatizer agree on the lemma
        rule_only  they disagree but the lemmatizer does not read it as a verb
                   (Zemberek mis-reads 'Kürdü' as kür+Adj, for instance)
        rejected   the lemmatizer reads it as a verb ('sınırlar' = 'limits')
      --no-prefilter lemmatizes every sentence instead (slow; use with --limit to measure how
      many targets the prefilter misses: reported as 'lemmatizer_only' in the QA report).
6. Targets inside proper nouns and procedural templates do not count as usages
   (lsc_common.EntityMatcher): config.entity_patterns and template_patterns, the generic
   capitalised-name rule (config.proper_noun_heads), all-caps labels, and person names
   (MP-name gazetteer in interim_dir/name_gazetteer.json, built from an earlier turns.parquet).

Outputs (interim_dir)
---------------------
processed_sentences.parquet  one row per MP sentence with >= 1 target lemma:
    year, term_no, session_date, speaker_name, target_lemma_found, original_sentence,
    lemmatized_sentence (+ sentence_id, sitting_id, constituency, role, party_guess,
    target_surfaces, match_status, ...)
usages.parquet               one row per target occurrence with character offsets and context
                             (input of 02_embed_and_cluster.py)
turns.parquet                every cleaned MP turn (for later static-embedding models)
counts.parquet               per year and lemma: occurrences kept / excluded by reason
qa_report.json               cleaning, coverage and lemmatizer-agreement statistics

Usage
-----
  python 01_preprocess_parliament.py                         # Zemberek, all CPU cores - 1
  python 01_preprocess_parliament.py --workers 8 --limit 20  # quick test on 20 sittings
  python 01_preprocess_parliament.py --lemmatizer trankit    # GPU lemmatizer, single process
  python 01_preprocess_parliament.py --no-prefilter --limit 30   # measure prefilter recall
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

from lsc_common import (
    SOFT_STEMS, SPEAKER_LINE_RE, canonical_party, SPELLING_VARIANTS, STEM_OVERRIDES, TR_UPPER, EntityMatcher,
    HonorificReducer, atomic_write_parquet, build_form_index, build_name_gazetteer, extraction_lemmas,
    generate_forms, iter_words, load_config, match_key, normalize_tr, path_of, setup_logging,
    split_sentences, timed, tr_lower,
)

log = logging.getLogger("tbmm_lsc")

# ==========================================================================================
# Regular expressions for transcript structure and procedural noise
# ==========================================================================================

# Soft hyphens (U+00AD) and zero-width marks appear inside words in Word exports ("BAŞ\xadKAN").
INVISIBLE_RE = re.compile("[­​‌‍⁠﻿]")

# Each oturum (session) of a sitting starts with "Açılma Saati: 14.00" and ends with
# "Kapanma Saati: 19.30". Everything outside the first opening and the last closing is
# table of contents or annexes.
OPEN_RE = re.compile(r"Açılma\s*Saati", re.I)
CLOSE_RE = re.compile(r"Kapanma\s*Saati", re.I)

UP = TR_UPPER + "ÂÎÛ"
ROMAN_LABEL_RE = re.compile(r"^[IVXLC]+\s*\.?\s*$")  # "IV." would otherwise look like a speaker
# Agenda headings: "IV.- GÜNDEM DIŞI KONUŞMALAR", "A) Kanun Teklifleri", "1.- Samsun ...", "(x)".
HEADING_RE = re.compile(r"^(?:[IVXLC]+\s*\.\s*[-–—]|[A-ZÇĞİÖŞÜ]\)\s|\d+\s*\.\s*[-–—]|\(\s*[x*]\s*\))")
SESSION_LINE_RE = re.compile(
    r"^(?:[A-ZÇĞİÖŞÜ ]+OTURUM|BAŞKAN\s*:|KÂTİP\s+ÜYE|KATİP\s+ÜYE|Açılma\s+Saati|Kapanma\s+Saati|"
    r"-{3,}\s*0\s*-{3,}|BİRLEŞİM\s+\d+)", re.I)

# Applause annotations name the applauding benches: "(CHP ve İYİ Parti sıralarından alkışlar)".
APPLAUSE_PAREN_RE = re.compile(r"\(([^()]*alkış[^()]*)\)", re.I)
APPLAUSE_GROUP_RE = re.compile(r"([^,;()]{2,80}?)\s+sıralarından", re.I)
GROUP_SPLIT_RE = re.compile(r"\s+ve\s+|\s+ile\s+|,", re.I)

# Constitutional oath (Anayasa m. 81), recited by every MP at the start of a term.
OATH_RE = re.compile(r"namusum\s+ve\s+şerefim\s+üzerine|and\s+içerim", re.I)

# A parenthesis is a stage direction if its (normalised) content matches one of these.
# Other parentheses (abbreviations, clarifications, quoted law numbers) are kept.
STAGE_RE = re.compile(
    r"(?:^|\s)(?:alkış\w*|gürültü\w*|sesler\w*|ses\s+\w+|mikrofon\w*|kapatıld\w*|saygı\s+duruş\w*|"
    r"kalkılarak|bulunuldu|vurma\w*|kahkaha\w*|laf\s+atma\w*|karşılıklı\s+laf\w*|gülüş\w*|güldü|"
    r"yuhala\w*|protesto\w*|slogan\w*|tezahürat\w*|bravo\w*|el\s+çırp\w*|ıslık\w*|devamla|"
    r"hatip\s+kürsü\w*|sıralarından|oturduğu\s+yerden|kürsüye\s+gel\w*)")
PAREN_RE = re.compile(r"\(([^()]{0,200})\)")

# Opening greeting of a speech: "Sayın Başkan, değerli milletvekilleri; ..."
GREETING_RE = re.compile(
    r"^\s*(?:Sayın\s+Başkan(?:ım)?\s*,?\s*)?(?:(?:sayın|değerli|kıymetli|muhterem|saygıdeğer|çok\s+değerli)\s+"
    r"(?:milletvekilleri(?:miz)?|milletvekili\s+arkadaşlarım|arkadaşlarım|bakanım|üyeler)\s*[;,.:]?\s*)+",
    re.I)

# Whole sentences that are procedure, not argument (voting rituals, chairing formulas, thanks).
PROCEDURAL_SENTENCE_RE = re.compile(
    r"(oylarınıza\s+sunuyorum|kabul\s+edenler|kabul\s+etmeyenler|kabul\s+edilmiştir|kabul\s+edilmemiştir|"
    r"toplantı\s+yeter\s+sayısı|birleşimi\s+kapatıyorum|birleşimini\s+açıyorum|oturumu\s+açıyorum|"
    r"birleşime\s+\S+\s+dakika\s+ara|ara\s+veriyorum|^\s*buyurun(?:uz)?\b|"
    r"(?:yüce\s+)?(?:meclisi|genel\s+kurulu|heyetinizi)(?:\s+\S+){0,8}\s+saygıyla\s+selamlıyorum|"
    r"saygılarımı\s+sunuyorum|saygıyla\s+selamlıyorum|^\s*teşekkür\s+ediyorum\.?$|^\s*teşekkürler\.?$|"
    r"^\s*sağ\s+olun\.?$|sözlü\s+soru\s+önergelerini|gündem\s+dışı\s+(?:ilk|ikinci|üçüncü)\s+söz|"
    r"söz\s+talebi|süreniz\s+(?:başlamıştır|dolmuştur))",
    re.I)

# Lemmatizer part-of-speech labels mapped to Universal POS.
ZEMBEREK_UPOS = {"Noun": "NOUN", "Adj": "ADJ", "Verb": "VERB", "Adv": "ADV", "Pron": "PRON",
                 "Num": "NUM", "Conj": "CCONJ", "Det": "DET", "Postp": "ADP", "Ques": "PART",
                 "Interj": "INTJ", "Punc": "PUNCT", "Dup": "X"}


# ==========================================================================================
# Turn segmentation and cleaning
# ==========================================================================================


def classify_role(label: str) -> str:
    """chair / clerk / government / committee / member, from the upper-case speaker label."""
    lab = label.strip()
    if re.fullmatch(r"BAŞKAN(?:\s+VEKİLİ)?", lab):
        return "chair"
    if lab.startswith(("KÂTİP", "KATİP")):
        return "clerk"
    if "BAKANI" in lab or lab.startswith("BAŞBAKAN") or "CUMHURBAŞKANI YARDIMCISI" in lab:
        return "government"
    if "KOMİSYON" in lab or "SÖZCÜSÜ" in lab:
        return "committee"
    return "member"


def speaker_name(label: str) -> str:
    """'İÇİŞLERİ BAKANI SÜLEYMAN SOYLU' -> 'Süleyman Soylu'; 'HAYRETTİN NUHOĞLU' -> 'Hayrettin Nuhoğlu'.
    Role prefixes end with BAKANI / BAŞBAKAN / YARDIMCISI / SÖZCÜSÜ / BAŞKANI / ADINA."""
    words = label.split()
    cut = 0
    for i, w in enumerate(words):
        if w in ("BAKANI", "BAŞBAKAN", "YARDIMCISI", "SÖZCÜSÜ", "BAŞKANI", "ADINA", "VEKİLİ"):
            cut = i + 1
    name_words = words[cut:] or words
    return " ".join(w[:1] + tr_lower(w[1:]) for w in name_words)


def is_heading(par: str) -> bool:
    """Agenda headings and session boilerplate; also short, mostly upper-case lines."""
    if HEADING_RE.match(par) or SESSION_LINE_RE.match(par):
        return True
    letters = [c for c in par if c.isalpha()]
    if letters and len(par) < 250 and par.rstrip()[-1:] not in ".!?…\"”'":
        upper = sum(1 for c in letters if c in UP)
        return upper / len(letters) > 0.85
    return False


def proceedings_body(paragraphs: list[str]) -> tuple[list[str], bool]:
    """Paragraphs between the first opening and the last closing time marker."""
    opens = [i for i, p in enumerate(paragraphs) if OPEN_RE.search(p)]
    closes = [i for i, p in enumerate(paragraphs) if CLOSE_RE.search(p)]
    if opens:
        start = opens[0]
        end = closes[-1] if closes and closes[-1] > start else len(paragraphs) - 1
        return paragraphs[start:end + 1], True
    for i, p in enumerate(paragraphs):  # fallback: start at the first chair turn
        if p.startswith("BAŞKAN"):
            return paragraphs[i:], False
    return paragraphs, False


def segment_turns(paragraphs: list[str]) -> tuple[list[dict], Counter]:
    """Group paragraphs into speaker turns. Unlabelled paragraphs continue the current turn;
    headings close it; paragraphs outside any turn (read-out motions, roll calls) are orphans."""
    turns: list[dict] = []
    stats: Counter = Counter()
    current: dict | None = None
    for par in paragraphs:
        m = SPEAKER_LINE_RE.match(par)
        if m and not ROMAN_LABEL_RE.match(m.group("label")):
            label = re.sub(r"\s+", " ", m.group("label")).strip()
            current = {"speaker_label": label, "speaker_paren": (m.group("paren") or "").strip(),
                       "role": classify_role(label), "paragraphs": [m.group("text")]}
            turns.append(current)
            stats["turns"] += 1
        elif is_heading(par):
            current = None
            stats["headings"] += 1
        elif current is not None:
            current["paragraphs"].append(par)
        else:
            stats["orphan_paragraphs"] += 1
    return turns, stats


def strip_stage_directions(text: str) -> tuple[str, list[str], int]:
    """Remove stage-direction parentheses. Returns (clean_text, applauding_groups, n_removed)."""
    groups: list[str] = []
    for m in APPLAUSE_PAREN_RE.finditer(text):
        for chunk in APPLAUSE_GROUP_RE.findall(m.group(1)):
            for g in GROUP_SPLIT_RE.split(chunk):
                g = g.strip()
                party = canonical_party(g) if 1 < len(g) <= 40 else None
                if party:
                    groups.append(party)
    removed = 0

    def repl(m: re.Match) -> str:
        nonlocal removed
        inner = normalize_tr(m.group(1)).strip()
        if inner in ("x", "*", "") or STAGE_RE.search(inner):
            removed += 1
            return " "
        return m.group(0)

    clean = PAREN_RE.sub(repl, text)
    return re.sub(r"\s{2,}", " ", clean).strip(), groups, removed


def clean_turn_text(text: str) -> tuple[str, int]:
    """Drop the opening greeting and procedural sentences. Returns (text, n_removed)."""
    text = GREETING_RE.sub("", text, count=1)
    kept, removed = [], 0
    for sp in split_sentences(text):
        if PROCEDURAL_SENTENCE_RE.search(sp.text):
            removed += 1
        else:
            kept.append(sp.text)
    return " ".join(kept).strip(), removed


# ==========================================================================================
# Lemmatizers
# ==========================================================================================


def lemmas_agree(lemmatizer_lemma: str, target: str) -> bool:
    """Lemmatizer output agrees with the rule matcher if it is the target, a spelling variant
    ('hükûmet'), or the root of a derived target (Zemberek: 'laiklik' -> laik + -lIk)."""
    if not lemmatizer_lemma:
        return False
    if lemmatizer_lemma == target or lemmatizer_lemma in SPELLING_VARIANTS.get(target, []):
        return True
    return (len(lemmatizer_lemma) >= 3 and target.startswith(lemmatizer_lemma)
            and len(target) - len(lemmatizer_lemma) <= 4)


def align_tokens(sentence: str, surfaces: list[str]) -> list[tuple[int, int]]:
    """Character spans of lemmatizer tokens in `sentence`, by left-to-right search.
    Apostrophes are compared in normalised form; tokens that cannot be found get (-1, -1)."""
    norm = normalize_tr(sentence)
    spans, pos = [], 0
    for tok in surfaces:
        t = normalize_tr(tok)
        i = norm.find(t, pos) if t else -1
        if i < 0:
            spans.append((-1, -1))
        else:
            spans.append((i, i + len(t)))
            pos = i + len(t)
    return spans


class ZemberekLemmatizer:
    """zemberek-python with sentence-level morphological disambiguation (CPU, one per worker)."""

    def __init__(self):
        logging.getLogger("zemberek").setLevel(logging.WARNING)
        from zemberek import TurkishMorphology
        self.morph = TurkishMorphology.create_with_defaults()

    def __call__(self, sentence: str) -> list[dict]:
        """[{surface, lemma, upos, start, end}] for every token of the sentence."""
        try:
            analysis = self.morph.analyze_and_disambiguate(sentence.replace("’", "'"))
        except Exception as exc:  # noqa: BLE001 - zemberek can fail on rare inputs
            log.debug("zemberek failed on %r: %s", sentence[:80], exc)
            return []
        tokens = []
        for w in analysis:
            best = w.best_analysis
            item = best.item
            upos = ZEMBEREK_UPOS.get(item.primary_pos.value, item.primary_pos.value.upper())
            if item.secondary_pos is not None and item.secondary_pos.value == "Prop":
                upos = "PROPN"
            unknown = best.is_unknown() if hasattr(best, "is_unknown") else False
            tokens.append({"surface": w.word_analysis.inp,
                           "lemma": "" if unknown else normalize_tr(str(item.lemma)), "upos": upos})
        for t, (a, b) in zip(tokens, align_tokens(sentence, [t["surface"] for t in tokens])):
            t["start"], t["end"] = a, b
        return tokens


class TrankitLemmatizer:
    """Trankit (XLM-R based) on the GPU. Runs in the main process; batches sentences."""

    def __init__(self, cache_dir: str):
        import torch
        from trankit import Pipeline
        self.pipe = Pipeline("turkish", gpu=torch.cuda.is_available(), cache_dir=cache_dir)

    def batch(self, sentences: list[str]) -> list[list[dict]]:
        out_all = []
        for i in range(0, len(sentences), 64):
            chunk = sentences[i:i + 64]
            toks = [[w.text for w in iter_words(s)] or [s] for s in chunk]
            try:
                out = self.pipe(toks)  # pre-tokenised input: token positions match iter_words
                sents_out = out.get("sentences", [])
            except Exception as exc:  # noqa: BLE001
                log.warning("trankit failed on a batch (%s); those sentences stay unlemmatized", exc)
                sents_out = [{} for _ in chunk]
            for s, so in zip(chunk, sents_out):
                words = []
                for tok in so.get("tokens", []):
                    words.extend(tok.get("expanded", [tok]))
                spans = [(w.start, w.end) for w in iter_words(s)]
                res = []
                for j, w in enumerate(words):
                    a, b = spans[j] if j < len(spans) else (-1, -1)
                    res.append({"surface": w.get("text", ""), "lemma": normalize_tr(w.get("lemma", "") or ""),
                                "upos": w.get("upos", ""), "start": a, "end": b})
                out_all.append(res)
        return out_all


# ==========================================================================================
# Per-sitting processing (worker processes)
# ==========================================================================================

_W: dict = {}  # per-process state, filled by _init_worker


def stem_list(lem: str) -> list[str]:
    """Stems of a lemma, longest first (for the root length used by 02 rootspan)."""
    return sorted({lem, STEM_OVERRIDES.get(lem, lem), *SOFT_STEMS.get(lem, []), *SPELLING_VARIANTS.get(lem, [])},
                  key=len, reverse=True)


def _init_worker(cfg: dict, backend: str, prefilter: bool, gazetteer: dict) -> None:
    """Runs once per worker: builds the form index, the entity matcher and loads the lemmatizer."""
    lemmas = extraction_lemmas(cfg)
    index = build_form_index(lemmas)
    _W.update(cfg=cfg, lemmas=lemmas, index=index, prefilter=prefilter,
              backend=backend, lemma_set=set(lemmas))
    _W["matcher"] = EntityMatcher(cfg, gazetteer, index.keys())
    _W["reducer"] = HonorificReducer(cfg)
    _W["stems"] = {lem: stem_list(lem) for lem in lemmas}
    _W["lemmatizer"] = ZemberekLemmatizer() if backend == "zemberek" else None


def _is_capitalised_name_context(sentence: str, toks: list, i: int) -> str | None:
    """For QA: 'Prev Target Next' when a kept capitalised target (not sentence-initial) touches
    another capitalised word; these are candidates for missed proper nouns."""
    t = toks[i]
    if i == 0 or not t.text[:1].isupper():
        return None
    window = [toks[j].text for j in range(max(0, i - 2), min(len(toks), i + 3))]
    neigh = [toks[j] for j in (i - 1, i + 1) if 0 <= j < len(toks)]
    if not any(n.text[:1].isupper() for n in neigh):
        return None
    return " ".join(window)


def _root_len(lemma: str, surface: str) -> int:
    """Length of the stem part of a surface form ('milletimizin' -> 6), used by 02 rootspan."""
    key = normalize_tr(surface)
    for stem in _W["stems"][lemma]:
        if key.startswith(stem):
            return len(stem)
    return len(surface)


def resolve_sentence(sent: dict, tokens: list[dict] | None, cfg: dict, stats: Counter) -> None:
    """Decide which target occurrences in a sentence count, using the lemmatizer tokens.
    Fills sent['targets'] (list of dicts) and sent['lemmatized_sentence'] in place."""
    keep_rule_only = bool(cfg["preprocess"].get("keep_rule_only", True))
    allowed_upos = set(cfg["preprocess"].get("allowed_upos", ["NOUN", "PROPN", "ADJ"]))
    by_start = {}
    for t in tokens or []:
        if t.get("start", -1) >= 0:
            by_start.setdefault(t["start"], t)
    targets = []
    for h in sent["hits"]:  # rule-matched occurrences
        tok = by_start.get(h["start"])
        if tokens is None:
            status, lz_lemma, lz_upos = "rule_only", "", ""
        elif tok is None:
            status, lz_lemma, lz_upos = "rule_only", "", ""
            stats["alignment_misses"] += 1
        else:
            lz_lemma, lz_upos = tok["lemma"], tok["upos"]
            # Unknown words carry no POS evidence. Verbal nouns in -mA ('dayanışma', 'yardımlaşma',
            # 'küreselleşme') are often analysed as verb forms; a VERB reading does not reject them.
            pos_ok = (not lz_lemma) or lz_upos in allowed_upos or \
                (lz_upos == "VERB" and h["lemma"].endswith(("ma", "me")))
            if not pos_ok:
                status = "rejected"            # e.g. 'sınırlar' read as a verb, 'devletçe' as an adverb
            elif lemmas_agree(lz_lemma, h["lemma"]):
                status = "confirmed"
            else:
                status = "rule_only"
        if status == "rule_only" and not keep_rule_only:
            status = "rejected"
        stats[f"status_{status}"] += 1
        targets.append({**h, "status": status, "lemmatizer_lemma": lz_lemma, "lemmatizer_upos": lz_upos})
    # Audit mode only (--no-prefilter): tokens the lemmatizer assigns to a target lemma that the
    # rule matcher did not flag. Zemberek strips derivations ('sınırlı' -> sınır, 'laik' family),
    # so these are NOT kept as usages; they are counted and listed in qa_report.json so the
    # prefilter's recall on genuine inflected forms can be checked by hand.
    hit_starts = {h["start"] for h in sent["hits"]}
    for t in (tokens or []) if not _W.get("prefilter", True) else []:
        lem = t["lemma"]
        if lem in _W["lemma_set"] and t["start"] >= 0 and t["start"] not in hit_starts \
                and t["upos"] in ("NOUN", "PROPN", "ADJ"):
            stats["lemmatizer_only"] += 1
            stats[f"lemmatizer_only:{lem}:{t['surface']}"] += 1
            targets.append({"lemma": lem, "surface": t["surface"], "start": t["start"],
                            "end": t["end"], "status": "lemmatizer_only",
                            "lemmatizer_lemma": lem, "lemmatizer_upos": t["upos"]})
    sent["targets"] = targets
    if tokens:
        sent["lemmatized_sentence"] = " ".join(t["lemma"] or tr_lower(t["surface"])
                                               for t in tokens if t["upos"] != "PUNCT")
    else:
        sent["lemmatized_sentence"] = None


def process_sitting(rec: dict) -> dict:
    """Clean one sitting and return candidate sentences (lemmatized when backend == zemberek)."""
    cfg = _W["cfg"]
    pp = cfg["preprocess"]
    sitting_id = f"{rec['term_no']:02d}-{rec['legislative_year']}-{rec['session_no']:03d}"
    raw_text = INVISIBLE_RE.sub("", rec["raw_text"])
    body, found_open = proceedings_body([p for p in raw_text.split("\n") if p.strip()])
    turns_raw, seg_stats = segment_turns(body)

    stats = Counter(seg_stats)
    stats.update(sittings=1, no_opening_marker=int(not found_open), chars_raw=len(raw_text))
    counts: Counter = Counter()
    turn_rows, sentences = [], []
    pending_intro: list[str] = []          # applause in the chair's turn introduces the next speaker
    last_paren: dict[str, str] = {}        # '(Devamla)' -> constituency of the same speaker
    seen_sentences: Counter = Counter()    # formulaic repetition filter within the sitting
    examples: Counter = Counter()          # excluded examples per (reason, lemma), max 3 per sitting
    example_rows: list = []
    residual: Counter = Counter()          # kept capitalised targets next to capitalised words (QA)
    drop_roles = {"chair", "clerk"}
    if pp.get("drop_government_turns", False):
        drop_roles.add("government")
    if pp.get("drop_committee_turns", False):
        drop_roles.add("committee")

    for t_idx, t in enumerate(turns_raw):
        text, applause, n_stage = strip_stage_directions(" ".join(t["paragraphs"]))
        stats["stage_directions_removed"] += n_stage
        role = t["role"]
        if role == "chair":
            pending_intro = applause[-1:] if applause else []
            stats["turns_dropped_chair"] += 1
            continue
        intro, pending_intro = pending_intro, []
        party = intro[0] if intro else (Counter(applause).most_common(1)[0][0] if applause else None)
        paren = t["speaker_paren"]
        if paren.lower() == "devamla":
            paren = last_paren.get(t["speaker_label"], "")
        elif paren:
            last_paren[t["speaker_label"]] = paren
        text, n_proc = clean_turn_text(text)
        stats["procedural_sentences_removed"] += n_proc
        text, removals = _W["reducer"](text)
        stats["honorifics_reduced"] += len(removals)
        is_oath = bool(OATH_RE.search(text))
        if role in drop_roles or is_oath or len(text) < int(pp.get("min_turn_chars", 20)):
            stats["turns_dropped_oath" if is_oath else f"turns_dropped_{role}"
                  if role in drop_roles else "turns_dropped_short"] += 1
            continue
        name = speaker_name(t["speaker_label"])
        turn_rows.append({"sitting_id": sitting_id, "session_date": rec["session_date"],
                          "year": rec["year"], "term_no": rec["term_no"], "turn_idx": t_idx,
                          "speaker_name": name, "speaker_label": t["speaker_label"],
                          "constituency": paren, "role": role, "party_guess": party, "text": text,
                          "honorifics_reduced": len(removals)})
        stats["speech_chars"] += len(text)

        sents = split_sentences(text)
        for s_idx, sp in enumerate(sents):
            key = re.sub(r"\W+", " ", normalize_tr(sp.text)).strip()
            seen_sentences[key] += 1
            if seen_sentences[key] > 1 and len(key) > 30:
                stats["duplicate_sentences_skipped"] += 1
                continue
            stats["speech_sentences"] += 1
            words = list(iter_words(sp.text))
            counts[("__tokens__", rec["year"])] += len(words)
            hits, se = [], None
            red_pos = {p - sp.start for p, _ in removals if sp.start <= p <= sp.end}
            for w in words:
                lem = _W["index"].get(match_key(w.text))
                if lem is None:
                    continue
                if se is None:
                    se = _W["matcher"].analyse(sp.text)
                ent, action = _W["matcher"].lookup(se, sp.text, w.start, w.end, lem)
                hits.append({"lemma": lem, "surface": w.text, "start": w.start, "end": w.end,
                             "entity": ent, "entity_action": action,
                             # removal directly before the target, or before "Türk " + target
                             "honorific_reduced": any(0 <= w.start - q <= 5 for q in red_pos)})
                if action == "exclude":
                    if examples[(ent, lem)] < 3:
                        examples[(ent, lem)] += 1
                        example_rows.append((ent, lem, sp.text[:300]))
                elif se is not None:
                    ctx = _is_capitalised_name_context(sp.text, se.tokens, se.by_start.get(w.start, 0))
                    if ctx:
                        residual[(lem, ctx)] += 1
            if not hits and _W["prefilter"]:
                continue
            # Context: neighbouring sentences of the same turn, for the embedding stage.
            n_ctx = int(pp.get("context_sentences", 1))
            lo, hi = max(0, s_idx - n_ctx), min(len(sents), s_idx + n_ctx + 1)
            ctx_start, ctx_end = sents[lo].start, sents[hi - 1].end
            max_ctx = int(pp.get("max_context_chars", 1200))
            if ctx_end - ctx_start > max_ctx:
                half = max(0, (max_ctx - (sp.end - sp.start)) // 2)
                ctx_start = min(max(ctx_start, sp.start - half), sp.start)
                ctx_end = max(min(ctx_end, sp.end + half), sp.end)
            sentences.append({
                "sentence_id": f"{sitting_id}:{t_idx}:{s_idx}", "sitting_id": sitting_id,
                "year": rec["year"], "term_no": rec["term_no"], "session_date": rec["session_date"],
                "turn_idx": t_idx, "speaker_name": name, "constituency": paren, "role": role,
                "party_guess": party, "original_sentence": sp.text, "hits": hits,
                "unreduced_sentence": (_W["reducer"].unreduce(text, removals, sp.start, sp.end)
                                       if red_pos else None),
                "context": text[ctx_start:ctx_end], "sent_offset_in_context": sp.start - ctx_start,
            })

    if _W["lemmatizer"] is not None:  # Zemberek: lemmatize candidates here, in the worker
        for s in sentences:
            resolve_sentence(s, _W["lemmatizer"](s["original_sentence"]), cfg, stats)
            stats["sentences_lemmatized"] += 1
    return {"turns": turn_rows, "sentences": sentences, "counts": counts, "stats": stats,
            "examples": example_rows, "residual": residual}


# ==========================================================================================
# Output assembly (main process)
# ==========================================================================================


def finalize(sentences: list[dict], counts: Counter, stats: Counter):
    """Turn resolved sentences into (sentence_rows, usage_rows). Updates counts in place."""
    sent_rows, usage_rows = [], []
    for s in sentences:
        kept = []
        for tg in s.get("targets", []):
            excluded_by = None
            if tg["status"] == "lemmatizer_only":
                continue  # audit information only, never a usage
            if tg.get("entity_action") == "exclude":
                excluded_by = "entity"
            elif tg["status"] == "rejected":
                excluded_by = "lemmatizer"
            counts[(tg["lemma"], s["year"], "total")] += 1
            counts[(tg["lemma"], s["year"], f"excluded_{excluded_by}" if excluded_by else "kept")] += 1
            if excluded_by == "entity":
                stats[f"entity_reason:{tg.get('entity')}"] += 1
            if excluded_by:
                continue
            if tg.get("honorific_reduced"):
                counts[(tg["lemma"], s["year"], "honorific_reduced")] += 1
            kept.append(tg)
            off = s["sent_offset_in_context"]
            usage_rows.append({
                "usage_id": f"{s['sentence_id']}:{tg['start']}", "sentence_id": s["sentence_id"],
                "lemma": tg["lemma"], "axis": _M["lemmas"][tg["lemma"]], "surface": tg["surface"],
                "sitting_id": s["sitting_id"], "session_date": s["session_date"], "year": s["year"],
                "term_no": s["term_no"], "turn_idx": s["turn_idx"], "role": s["role"],
                "speaker_name": s["speaker_name"], "constituency": s["constituency"],
                "party_guess": s["party_guess"], "entity": tg.get("entity"),
                "entity_action": tg.get("entity_action"), "match_status": tg["status"],
                "lemmatizer_lemma": tg["lemmatizer_lemma"], "lemmatizer_upos": tg["lemmatizer_upos"],
                "excluded": False, "sentence": s["original_sentence"], "context": s["context"],
                "honorific_reduced": bool(tg.get("honorific_reduced")),
                "unreduced_sentence": s.get("unreduced_sentence"),
                "tgt_start": off + tg["start"], "tgt_end": off + tg["end"],
                "root_end": off + tg["start"] + _root_len_main(tg["lemma"], tg["surface"]),
            })
        if not kept:
            stats["candidate_sentences_without_valid_target"] += 1
            continue
        sent_rows.append({
            "year": s["year"], "term_no": s["term_no"], "session_date": s["session_date"],
            "speaker_name": s["speaker_name"],
            "target_lemma_found": sorted({tg["lemma"] for tg in kept}),
            "original_sentence": s["original_sentence"],
            "unreduced_sentence": s.get("unreduced_sentence"),
            "lemmatized_sentence": s.get("lemmatized_sentence"),
            "sentence_id": s["sentence_id"], "sitting_id": s["sitting_id"], "turn_idx": s["turn_idx"],
            "constituency": s["constituency"], "role": s["role"], "party_guess": s["party_guess"],
            "target_surfaces": [tg["surface"] for tg in kept],
            "match_status": [tg["status"] for tg in kept],
            "n_targets": len(kept),
        })
    return sent_rows, usage_rows


_M: dict = {}  # main-process state used by finalize


def _root_len_main(lemma: str, surface: str) -> int:
    key = normalize_tr(surface)
    for stem in _M["stems"][lemma]:
        if key.startswith(stem):
            return len(stem)
    return len(surface)


def iter_records(raw_dir: Path, y0: int, y1: int, exclude: Iterable[str] = ()):
    """Stream sittings from the scraper's JSONL.gz shards (or its Parquet export).
    Sittings listed in preprocess.exclude_sittings ('22-4-124') are skipped."""
    exclude = set(exclude)
    shards = sorted(raw_dir.glob("tbmm_term*.jsonl.gz"))
    pq = raw_dir / "tbmm_transcripts.parquet"
    seen = set()
    if shards:
        for shard in shards:
            try:
                with gzip.open(shard, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        key = (rec["term_no"], rec["legislative_year"], rec["session_no"])
                        if key in seen or not (y0 <= rec["year"] <= y1):
                            continue
                        if f"{rec['term_no']:02d}-{rec['legislative_year']}-{rec['session_no']:03d}" in exclude:
                            continue
                        if sum(rec["raw_text"].count(c) for c in "ýþÝÞðÐ") > 20:
                            # wrong code page (stored before the scraper fix); a corrected
                            # copy is appended to the shard by the next scraper run
                            log.warning("Skipping mis-decoded copy of sitting %s", key)
                            continue
                        seen.add(key)
                        yield rec
            except (OSError, EOFError) as exc:  # last gzip member may be mid-write
                log.warning("Shard %s ended early (%s); using records read so far", shard.name, exc)
    elif pq.exists():
        import pandas as pd
        for rec in pd.read_parquet(pq).to_dict("records"):
            if (y0 <= rec["year"] <= y1 and
                    f"{rec['term_no']:02d}-{rec['legislative_year']}-{rec['session_no']:03d}" not in exclude):
                yield rec
    else:
        raise FileNotFoundError(f"No transcripts in {raw_dir}. Run 00_scrape_tbmm.py first.")


def count_records(raw_dir: Path) -> int | None:
    manifest = raw_dir / "manifest.csv"
    if manifest.exists():
        with manifest.open(encoding="utf-8") as fh:
            return sum(1 for line in fh if line.rstrip().endswith(",done"))
    return None


def bounded_map(executor, fn, items, max_inflight: int):
    """Executor.map with a bounded queue (the raw corpus does not fit in memory at once).
    A failing sitting is logged and skipped."""
    queue: deque = deque()

    def pop():
        fut = queue.popleft()
        try:
            return fut.result()
        except Exception as exc:  # noqa: BLE001
            log.error("A sitting failed in a worker: %r", exc)
            return None

    for item in items:
        queue.append(executor.submit(fn, item))
        if len(queue) >= max_inflight:
            res = pop()
            if res is not None:
                yield res
    while queue:
        res = pop()
        if res is not None:
            yield res


def output_schemas():
    """Explicit Arrow schemas: inferring from the first batch breaks when a column happens to be
    all-null in that batch (e.g. no named entities yet)."""
    import pyarrow as pa
    s, i, b = pa.string(), pa.int64(), pa.bool_()
    lst = pa.list_(pa.string())
    return {
        "processed_sentences": pa.schema([
            ("year", i), ("term_no", i), ("session_date", s), ("speaker_name", s),
            ("target_lemma_found", lst), ("original_sentence", s), ("unreduced_sentence", s),
            ("lemmatized_sentence", s),
            ("sentence_id", s), ("sitting_id", s), ("turn_idx", i), ("constituency", s), ("role", s),
            ("party_guess", s), ("target_surfaces", lst), ("match_status", lst), ("n_targets", i)]),
        "usages": pa.schema([
            ("usage_id", s), ("sentence_id", s), ("lemma", s), ("axis", s), ("surface", s),
            ("sitting_id", s), ("session_date", s), ("year", i), ("term_no", i), ("turn_idx", i),
            ("role", s), ("speaker_name", s), ("constituency", s), ("party_guess", s), ("entity", s),
            ("entity_action", s), ("match_status", s), ("lemmatizer_lemma", s), ("lemmatizer_upos", s),
            ("excluded", b), ("sentence", s), ("context", s), ("honorific_reduced", b),
            ("unreduced_sentence", s), ("tgt_start", i), ("tgt_end", i), ("root_end", i)]),
        "turns": pa.schema([
            ("sitting_id", s), ("session_date", s), ("year", i), ("term_no", i), ("turn_idx", i),
            ("speaker_name", s), ("speaker_label", s), ("constituency", s), ("role", s),
            ("party_guess", s), ("text", s), ("honorifics_reduced", i)]),
    }


class ParquetSink:
    """Incremental Parquet writer with a fixed schema; writes to a temp file, renamed on close."""

    def __init__(self, path: Path, schema):
        import pyarrow.parquet as papq
        self.path, self.tmp, self.schema, self.rows = path, path.with_suffix(".parquet.tmp"), schema, 0
        self.writer = papq.ParquetWriter(self.tmp, schema, compression="zstd")

    def write(self, rows: list[dict]) -> None:
        if not rows:
            return
        import pyarrow as pa
        cols = {f.name: [r.get(f.name) for r in rows] for f in self.schema}
        self.writer.write_table(pa.Table.from_pydict(cols, schema=self.schema))
        self.rows += len(rows)

    def close(self) -> None:
        self.writer.close()
        os.replace(self.tmp, self.path)


def load_or_build_gazetteer(cfg: dict, out_dir: Path, lemmas: dict) -> dict:
    """MP-name gazetteer for the person rule. Reused from interim_dir/name_gazetteer.json; built
    from an existing turns.parquet (speaker names) on the first run."""
    path = out_dir / "name_gazetteer.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    turns = out_dir / "turns.parquet"
    if not turns.exists():
        log.warning("No turns.parquet to build the MP-name gazetteer from; the person rule uses only "
                    "'Sayın X', 'X Bey/Hanım' and name_like_lemmas in this run")
        return {"given": [], "bigrams": []}
    import pandas as pd
    names = pd.read_parquet(turns, columns=["speaker_name"]).speaker_name.dropna().unique()
    common = set(build_form_index(lemmas))
    for spec in (cfg.get("mining") or {}).get("families", {}).values():
        for w in spec.get("lemmas", []):
            common |= generate_forms(w)
    gz = build_name_gazetteer(names, common)
    path.write_text(json.dumps(gz, ensure_ascii=False, indent=0), encoding="utf-8")
    log.info("MP-name gazetteer: %d given names, %d name pairs -> %s", len(gz["given"]), len(gz["bigrams"]), path)
    return gz


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=None, help="worker processes (default: CPUs - 1, max 12)")
    ap.add_argument("--lemmatizer", choices=["zemberek", "trankit", "none"], default=None)
    ap.add_argument("--no-prefilter", action="store_true",
                    help="lemmatize every sentence (slow; for measuring prefilter recall)")
    ap.add_argument("--limit", type=int, default=None, help="process only N sittings (testing)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg, "01_preprocess", args.verbose)
    pp = cfg["preprocess"]
    backend = args.lemmatizer or pp.get("lemmatizer", "zemberek")
    prefilter = not args.no_prefilter
    workers = args.workers or max(1, min(12, (os.cpu_count() or 2) - 1))
    raw_dir, out_dir = path_of(cfg, "raw_dir"), path_of(cfg, "interim_dir")
    y0, y1 = cfg["period"]["start_year"], cfg["period"]["end_year"]
    lemmas = extraction_lemmas(cfg)
    _M.update(lemmas=lemmas, stems={lem: stem_list(lem) for lem in lemmas})
    gazetteer = load_or_build_gazetteer(cfg, out_dir, lemmas)

    total = count_records(raw_dir)
    if args.limit:
        total = min(total or args.limit, args.limit)
    log.info("Lemmatizer: %s | prefilter: %s | workers: %d | sittings: %s",
             backend, "on" if prefilter else "OFF (all sentences lemmatized)", workers, total or "unknown")
    if (raw_dir / "manifest.csv").exists() and any(
            ",pending" in line for line in (raw_dir / "manifest.csv").open(encoding="utf-8")):
        log.warning("The scraper manifest lists pending sittings: 00_scrape_tbmm.py may still be running. "
                    "Results will cover only the sittings downloaded so far.")

    trankit = None
    if backend == "trankit":
        trankit = TrankitLemmatizer(str(Path(pp.get("trankit_cache_dir", "~/.cache/trankit")).expanduser()))
    worker_backend = "zemberek" if backend == "zemberek" else "none"

    records = iter_records(raw_dir, y0, y1, pp.get("exclude_sittings") or ())
    if args.limit:
        records = itertools.islice(records, args.limit)

    sinks = {name: ParquetSink(out_dir / f"{name}.parquet", schema)
             for name, schema in output_schemas().items()}
    counts: Counter = Counter()
    stats: Counter = Counter()
    residual: Counter = Counter()
    example_store: dict = defaultdict(list)
    n, t0 = 0, time.time()
    with timed(log, "Preprocessing"):
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(cfg, worker_backend, prefilter, gazetteer)) as ex:
            for res in bounded_map(ex, process_sitting, records, max_inflight=workers * 2):
                n += 1
                sentences = res["sentences"]
                stats.update(res["stats"])
                counts.update(res["counts"])
                residual.update(res["residual"])
                for reason, lem, sent in res["examples"]:
                    if len(example_store[(reason, lem)]) < 10:
                        example_store[(reason, lem)].append(sent)
                if backend == "trankit":
                    _W.update(lemma_set=set(lemmas))  # resolve_sentence needs it in this process
                    for s, toks in zip(sentences, trankit.batch([s["original_sentence"] for s in sentences])):
                        resolve_sentence(s, toks, cfg, stats)
                elif backend == "none":
                    _W.update(lemma_set=set(lemmas))
                    for s in sentences:
                        resolve_sentence(s, None, cfg, stats)
                sent_rows, usage_rows = finalize(sentences, counts, stats)
                sinks["processed_sentences"].write(sent_rows)
                sinks["usages"].write(usage_rows)
                sinks["turns"].write(res["turns"])
                if n % 25 == 0 or n == total:
                    rate = n / max(1e-9, time.time() - t0)
                    eta = f", ETA {((total - n) / rate) / 60:.0f} min" if total else ""
                    log.info("[%d/%s sittings] %.2f sittings/s%s | target sentences %d | usages %d",
                             n, total or "?", rate, eta, sinks["processed_sentences"].rows, sinks["usages"].rows)
    for sink in sinks.values():
        sink.close()
    if n == 0:
        log.error("No sittings were processed")
        return 1

    # ---- per-year counts and QA report --------------------------------------------------
    import pandas as pd
    years = sorted({k[1] for k in counts if k[0] == "__tokens__"})
    rows = []
    for year in years:
        for lem, axis in lemmas.items():
            rows.append({"year": year, "lemma": lem, "axis": axis,
                         "speech_tokens": counts[("__tokens__", year)],
                         "n_total": counts[(lem, year, "total")], "n_kept": counts[(lem, year, "kept")],
                         "n_excluded_entity": counts[(lem, year, "excluded_entity")],
                         "n_excluded_lemmatizer": counts[(lem, year, "excluded_lemmatizer")],
                         "n_honorific_reduced": counts[(lem, year, "honorific_reduced")]})
    cdf = pd.DataFrame(rows)
    cdf["per_million_tokens"] = cdf.n_kept / cdf.speech_tokens.clip(lower=1) * 1e6
    atomic_write_parquet(cdf, out_dir / "counts.parquet")

    missed = sorted(((k.split(":", 2)[1:], v) for k, v in stats.items() if k.startswith("lemmatizer_only:")),
                    key=lambda x: -x[1])[:50]
    plain_stats = {k: int(v) for k, v in stats.items()
                   if not k.startswith(("lemmatizer_only:", "entity_reason:"))}
    reasons = {k.split(":", 1)[1]: int(v) for k, v in stats.most_common() if k.startswith("entity_reason:")}
    resid_by_lemma: dict = defaultdict(list)
    for (lem, ctx), v in residual.most_common():
        if len(resid_by_lemma[lem]) < 30:
            resid_by_lemma[lem].append({"context": ctx, "count": int(v)})
    checked = sum(plain_stats.get(f"status_{s}", 0) for s in ("confirmed", "rule_only", "rejected"))
    report = {"sittings": n, "lemmatizer": backend, "prefilter": prefilter, **plain_stats,
              "lemmatizer_agreement": round(plain_stats.get("status_confirmed", 0) / checked, 4) if checked else None,
              "kept_by_lemma": cdf.groupby("lemma").n_kept.sum().astype(int).to_dict(),
              "excluded_entity_by_lemma": cdf.groupby("lemma").n_excluded_entity.sum().astype(int).to_dict(),
              "excluded_lemmatizer_by_lemma": cdf.groupby("lemma").n_excluded_lemmatizer.sum().astype(int).to_dict(),
              "honorific_reduced_by_lemma": cdf.groupby("lemma").n_honorific_reduced.sum().astype(int).to_dict(),
              "excluded_entity_by_reason": reasons,
              "excluded_examples": {f"{r}|{lem}": v for (r, lem), v in sorted(example_store.items())},
              "residual_capitalised_contexts": dict(resid_by_lemma),
              "lemmatizer_only_examples": [{"lemma": a[0], "surface": a[1], "count": v} for a, v in missed]}
    (out_dir / "qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    log.info("Done: %d sittings | %d MP turns | %d target sentences | %d target usages",
             n, sinks["turns"].rows, sinks["processed_sentences"].rows, sinks["usages"].rows)
    if checked:
        log.info("Lemmatizer agreement: %.1f%% confirmed, %d rule-only, %d rejected (of %d rule matches)",
                 100 * plain_stats.get("status_confirmed", 0) / checked,
                 plain_stats.get("status_rule_only", 0), plain_stats.get("status_rejected", 0), checked)
    if not prefilter:
        log.info("Prefilter recall check: %d target tokens found only by the lemmatizer "
                 "(examples in qa_report.json -> lemmatizer_only_examples)", plain_stats.get("lemmatizer_only", 0))
    thin = cdf.groupby("lemma").n_kept.sum()
    for lem, v in thin[thin < 200].items():
        log.warning("Lemma '%s' has only %d usages in the processed corpus", lem, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
