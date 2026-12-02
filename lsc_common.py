"""Shared utilities for the TBMM lexical semantic change (LSC) pipeline.

Contents
--------
* Configuration loading and path resolution
* Logging setup (console + rotating file)
* Turkish-aware text normalisation that preserves character offsets
* A rule-based generator of inflected surface forms for the target lemmas
  (vowel harmony, buffer consonants, final-consonant softening)
* Sentence splitting and word tokenisation with character offsets
* Reproducibility and device helpers
"""
from __future__ import annotations

import itertools
import logging
import logging.handlers
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import yaml

PIPELINE_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or malformed."""


def load_config(path: str | os.PathLike | None = None) -> dict:
    cfg_path = Path(path) if path else PIPELINE_DIR / "config.yaml"
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    try:
        with cfg_path.open(encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse {cfg_path}: {exc}") from exc
    for section in ("paths", "period", "targets"):
        if section not in cfg:
            raise ConfigError(f"Config section '{section}' is missing in {cfg_path}")
    base = cfg_path.parent
    cfg["_base_dir"] = str(base)
    resolved = {}
    for key, value in cfg["paths"].items():
        p = Path(os.path.expanduser(value))
        resolved[key] = p if p.is_absolute() else (base / p)
    cfg["_paths"] = resolved
    # Normalise lemma keys so that config typos in casing/circumflex cannot desync stages.
    cfg["targets"] = {normalize_tr(k): v for k, v in cfg["targets"].items()}
    cfg["controls"] = [normalize_tr(c) for c in (cfg.get("controls") or [])]
    cfg["concepts"] = {normalize_tr(k): {"family": v.get("family", k),
                                         "members": [normalize_tr(m) for m in v["members"]]}
                       for k, v in (cfg.get("concepts") or {}).items()}
    clash = set(cfg["concepts"]) & set(cfg["targets"])
    if clash:
        raise ConfigError(f"Concept names must differ from target lemmas: {sorted(clash)}")
    return cfg


def path_of(cfg: dict, key: str, create: bool = True) -> Path:
    try:
        p = cfg["_paths"][key]
    except KeyError as exc:
        raise ConfigError(f"paths.{key} is not defined in the config") from exc
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def concept_units(cfg: dict) -> dict[str, dict]:
    """Pooled concepts: {name: {'family': str, 'members': [lemma, ...]}}."""
    return cfg.get("concepts") or {}


def extraction_lemmas(cfg: dict) -> dict[str, str]:
    """Lemmas whose usages 01 extracts: targets, pool-only concept members (axis = the concept's
    family) and controls (axis='control')."""
    lemmas = dict(cfg["targets"])
    for spec in concept_units(cfg).values():
        for m in spec["members"]:
            lemmas.setdefault(m, spec["family"])
    for c in cfg.get("controls", []):
        lemmas.setdefault(c, "control")
    return lemmas


def analysis_lemmas(cfg: dict) -> dict[str, str]:
    """Units analysed in 02-05 (unit -> axis/family): targets, pooled concepts and controls.
    Pool-only members are embedded but not analysed on their own."""
    units = dict(cfg["targets"])
    for name, spec in concept_units(cfg).items():
        units[name] = spec["family"]
    for c in cfg.get("controls", []):
        units.setdefault(c, "control")
    return units


def unit_members(cfg: dict, unit: str) -> list[str]:
    """Member lemmas of a unit: the concept's members, or the lemma itself."""
    spec = concept_units(cfg).get(unit)
    return list(spec["members"]) if spec else [unit]


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------


def setup_logging(cfg: dict, stage: str, verbose: bool = False) -> logging.Logger:
    log_dir = path_of(cfg, "log_dir")
    logger = logging.getLogger("tbmm_lsc")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | " + stage + " | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / f"{stage}.log", maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


@contextmanager
def timed(logger: logging.Logger, label: str) -> Iterator[None]:
    t0 = time.perf_counter()
    logger.info("%s ...", label)
    try:
        yield
    finally:
        logger.info("%s done in %.1fs", label, time.perf_counter() - t0)


# --------------------------------------------------------------------------------------
# Reproducibility and devices
# --------------------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(prefer: str = "auto"):
    import torch
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "cuda":
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return torch.device("cpu")


# --------------------------------------------------------------------------------------
# Turkish normalisation (offset preserving: every function maps one char to one char)
# --------------------------------------------------------------------------------------

_CIRCUMFLEX = str.maketrans({"â": "a", "î": "i", "û": "u", "Â": "A", "Î": "İ", "Û": "U"})
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'"})
TR_UPPER = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWXÂÎÛ"
TR_LETTERS = "A-Za-zÇĞİÖŞÜçğıöşüÂÎÛâîû"


def tr_lower(text: str) -> str:
    """Turkish lowercase. Python's str.lower() maps 'İ' to 'i̇' (two code points) and 'I' to 'i'."""
    out = text.replace("I", "ı").replace("İ", "i").lower()
    if len(out) != len(text):  # extremely rare characters that expand under lower()
        out = "".join(ch if len(ch.lower()) != 1 else ch.lower()
                      for ch in text.replace("I", "ı").replace("İ", "i"))
    return out


def normalize_tr(text: str) -> str:
    """Lowercase, strip circumflexes, unify apostrophes. Same length as the input."""
    return tr_lower(text.translate(_APOSTROPHES).translate(_CIRCUMFLEX))


# Party labels from applause notes ("AK PARTİ sıralarından alkışlar"). Key: letters only, dotted and
# dotless i folded, circumflexes and a trailing "GRUBU" removed; typos seen in the corpus are listed.
_PARTY_KEYS = {
    "AK PARTİ": ["AKPARTI", "AKPARTISI", "AKP", "AKPPARTI", "AKPARITI", "AKPATI", "AKPARTIVE"],
    "CHP": ["CHP", "CUMHURIYETHALKPARTISI", "ÇHP"],
    "MHP": ["MHP"],
    "HDP": ["HDP", "HPD"],
    "DEM PARTİ": ["DEMPARTI", "DEM", "DEPPARTI"],
    "İYİ PARTİ": ["IYIPARTI", "IYI", "IYPARTI", "IYIPATI"],
    "YENİ YOL": ["YENIYOL", "YENIYOLPARTISI", "YENIYOLPARTI"],
    "SAADET": ["SAADETPARTISI", "SAADET", "SP"],
    "ANAP": ["ANAP", "ANAVATANPARTISI", "ANAVATANPARTI", "ANAVATAN"],
    "YEŞİL SOL PARTİ": ["YEŞILSOLPARTI", "YEŞILSOLPARTISI"],
    "YENİ PARTİ": ["YENIPARTI"],
    "DEVA": ["DEVAPARTISI"],
    "BAĞIMSIZ": ["BAĞIMSIZ", "BAĞIMSIZLAR"],
    "TİP": ["TIPMILLETVEKILLERINDEN"],
    **{p: [p] for p in ["DYP", "FP", "BDP", "DSP", "DTP", "HEDEP", "YTP", "SHP", "RP", "TDP"]},
}
_PARTY_INDEX = {k: canon for canon, keys in _PARTY_KEYS.items() for k in keys}


def canonical_party(label: str | None) -> str | None:
    """Canonical party name for an applause label; None for labels that are not one party
    ('BAKANLAR KURULU', 'GÜLÜŞMELER', 'MHP CHP', place names)."""
    if not isinstance(label, str) or not label:
        return None
    key = re.sub(r"[^A-ZÇĞÖŞÜ]", "", label.translate(_CIRCUMFLEX).replace("i", "I").upper().replace("İ", "I"))
    key = re.sub(r"GRUBU$", "", key)
    return _PARTY_INDEX.get(key)


# --------------------------------------------------------------------------------------
# Inflected-form generator
# --------------------------------------------------------------------------------------

VOWELS = set("aeıioöuü")
BACK = set("aıou")
VOICELESS = set("çfhkpsşt")

# Stem-final consonant softening before vowel-initial suffixes.
# For 'kürt' both spellings occur ("Kürt'ü" with apostrophe, "Kürdü"), so both are generated.
SOFT_STEMS = {
    "güvenlik": ["güvenliğ"],
    "laiklik": ["laikliğ"],
    "özgürlük": ["özgürlüğ"],
    "eşitlik": ["eşitliğ"],
    "emek": ["emeğ"],
    "bayrak": ["bayrağ"],
    "kürt": ["kürd", "kürt"],
    # Set A
    "birlik": ["birliğ"], "gençlik": ["gençliğ"], "kardeşlik": ["kardeşliğ"], "bütünlük": ["bütünlüğ"],
    "beraberlik": ["beraberliğ"], "eşitsizlik": ["eşitsizliğ"], "yoksulluk": ["yoksulluğ"],
    "insanlık": ["insanlığ"], "gelenek": ["geleneğ"], "kuşak": ["kuşağ"], "genç": ["genc"],
    "küresellik": ["küreselliğ"], "bireysellik": ["bireyselliğ"], "bireycilik": ["bireyciliğ"],
    # Set B and controls
    "bağımsızlık": ["bağımsızlığ"], "egemenlik": ["egemenliğ"], "işsizlik": ["işsizliğ"],
    "verimlilik": ["verimliliğ"], "hayvancılık": ["hayvancılığ"], "kirlilik": ["kirliliğ"],
    "kuraklık": ["kuraklığ"], "sağlık": ["sağlığ"], "atık": ["atığ"], "elektrik": ["elektriğ"],
    "değişiklik": ["değişikliğ"], "kaynak": ["kaynağ"], "güç": ["güc"], "kitap": ["kitab"], "mektup": ["mektub"], "ağaç": ["ağac"],
    "ayak": ["ayağ"], "renk": ["reng"], "kağıt": ["kağıd"],
    # Vowel elision before vowel-initial suffixes uses the same mechanism: nesil -> nesli, neslimiz.
    "nesil": ["nesl"],
}

# Compounds that already end in a 3rd-person possessive: forms are generated from the bare stem
# ('kamuoy' + -(s)I + case = 'kamuoyunu', + -(I)mIz = 'kamuoyumuz'). The lemma keeps its name.
STEM_OVERRIDES = {"kamuoyu": "kamuoy", "işgücü": "işgüc"}

# Lexicalised words the generator can produce by accident that are different lexemes:
# 'Türkiye' (türk + -I + -yA pattern), 'Türkçe' / 'Kürtçe' (languages, via equative -CA).
# Any generated form starting with one of these prefixes is dropped.
LEXICALISED_PREFIXES = {
    "türk": ("türkiye", "türkçe"),
    "kürt": ("kürtçe", "kürdçe"),
}
# Single generated forms that are lexicalised words of their own: 'birlikte' = 'together'.
BLOCKED_FORMS = {"birlik": {"birlikte"}}
# Spelling variants generated alongside the canonical lemma (after circumflex stripping,
# 'hükûmet' becomes 'hükumet', which differs from 'hükümet').
SPELLING_VARIANTS = {"hükümet": ["hükumet"], "su": ["suy"]}  # 'su': suyu, suyunu, suya
# Loanwords whose suffixes may follow front harmony despite a back final vowel
# ('liyakate', 'istiklalimiz', 'petrolü'); both harmonies are generated.
FRONT_HARMONY_OPTIONAL = {"liyakat", "istiklal", "petrol", "saat"}

# Known ambiguous forms kept on purpose (resolve with the lemmatizer if needed):
#   'halka'  = dative of halk / noun 'ring' (dative dominates in parliamentary speech)
#   'sınırlar' = plural of sınır / verb 'limits'


_FORCE_FRONT = False  # toggled inside generate_forms for FRONT_HARMONY_OPTIONAL lemmas


def _last_vowel(s: str) -> str | None:
    if _FORCE_FRONT:
        return "e"
    for ch in reversed(s):
        if ch in VOWELS:
            return ch
    return None


def _harmonize(base: str, template: str) -> str:
    """Realise a suffix template on `base`.

    Template symbols: A (a/e), I (ı/i/u/ü), D (d/t), C (c/ç); a parenthesised segment such
    as '(y)' or '(n)' or '(s)' or '(I)' is inserted only after a vowel (or, for '(I)',
    only after a consonant).
    """
    out = []
    current = base
    i = 0
    while i < len(template):
        ch = template[i]
        if ch == "(":
            j = template.index(")", i)
            seg = template[i + 1:j]
            after_vowel = current[-1] in VOWELS
            if seg == "I":
                if not after_vowel:
                    current += _vowel_I(current)
            elif after_vowel:
                current += seg
            i = j + 1
            continue
        if ch == "A":
            current += "a" if (_last_vowel(current) in BACK) else "e"
        elif ch == "I":
            current += _vowel_I(current)
        elif ch == "D":
            current += "t" if current[-1] in VOICELESS else "d"
        elif ch == "C":
            current += "ç" if current[-1] in VOICELESS else "c"
        else:
            current += ch
        i += 1
    out.append(current)
    return out[0]


def _vowel_I(s: str) -> str:
    v = _last_vowel(s) if not _FORCE_FRONT else next((c for c in reversed(s) if c in VOWELS), "e")
    if _FORCE_FRONT:
        v = {"a": "e", "ı": "i", "o": "ö", "u": "ü"}.get(v, v)
    return {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}.get(v, "i")


_PL = ["", "lAr"]
_POSS_BARE = ["", "(I)m", "(I)n", "(s)I", "(I)mIz", "(I)nIz", "lArI"]
_POSS_PL = ["", "Im", "In", "I", "ImIz", "InIz"]
_CASE_PLAIN = ["", "(y)I", "(y)A", "DA", "DAn", "(n)In", "(y)lA", "CA", "DAki", "(n)Inki"]
_CASE_POSS3 = ["", "nI", "nA", "ndA", "ndAn", "nIn", "(y)lA", "ncA", "ndAki", "nInki"]
_COPULA = ["", "DIr", "(y)DI", "(y)mIş", "(y)sA", "(y)Im", "sIn", "(y)Iz", "sInIz", "DIrlAr",
           "(y)ken", "(y)DIr"]


def _attach(stem: str, soft: list[str], template: str) -> list[str]:
    """Attach a template directly to the stem, using softened stems before vowel-initial
    suffixes (the template is realised once to find its first character)."""
    if not template:
        return [stem]
    plain = _harmonize(stem, template)
    first = plain[len(stem)] if len(plain) > len(stem) else ""
    if soft and first in VOWELS:
        return [_harmonize(s, template) for s in soft]
    return [plain]


def generate_forms(lemma: str) -> set[str]:
    """All inflected surface forms of `lemma`, including spelling and harmony variants."""
    global _FORCE_FRONT
    lemma = normalize_tr(lemma)
    forms: set[str] = set()
    for stem in [STEM_OVERRIDES.get(lemma, lemma)] + SPELLING_VARIANTS.get(lemma, []):
        forms |= _generate_forms_single(stem, SOFT_STEMS.get(lemma, []))
        if lemma in FRONT_HARMONY_OPTIONAL:
            _FORCE_FRONT = True
            try:
                forms |= _generate_forms_single(stem, SOFT_STEMS.get(lemma, []))
            finally:
                _FORCE_FRONT = False
    blocked = LEXICALISED_PREFIXES.get(lemma, ())
    if blocked:
        forms = {f for f in forms if not f.startswith(blocked)}
    return forms - BLOCKED_FORMS.get(lemma, set())


def _generate_forms_single(lemma: str, soft: list[str]) -> set[str]:
    """All inflected surface forms (normalised spelling) of a nominal lemma.

    Covers plural, possessive, case (incl. relative -ki), equative and copular suffixes.
    Derivational suffixes (-lIk, -CI, -sIz, -lI, -sAl, ...) are deliberately NOT generated:
    'milletvekili', 'devletçi', 'ulusal' and 'Türkiye' are different lexemes.
    """
    forms: set[str] = set()
    for pl in _PL:
        bases_pl = _attach(lemma, soft, pl) if pl else [lemma]
        poss_list = _POSS_PL if pl else _POSS_BARE
        for b_pl in bases_pl:
            for poss in poss_list:
                if poss:
                    bases_poss = (_attach(lemma, soft, poss) if not pl
                                  else [_harmonize(b_pl, poss)])
                else:
                    bases_poss = [b_pl]
                is_poss3 = poss in ("(s)I", "lArI", "I")
                case_list = _CASE_POSS3 if is_poss3 else _CASE_PLAIN
                for b_poss in bases_poss:
                    for case in case_list:
                        if case and not pl and not poss:
                            bases_case = _attach(lemma, soft, case)
                        elif case:
                            bases_case = [_harmonize(b_poss, case)]
                        else:
                            bases_case = [b_poss]
                        for b_case in bases_case:
                            for cop in _COPULA:
                                if cop and not (pl or poss or case):
                                    forms.update(_attach(lemma, soft, cop))
                                elif cop:
                                    forms.add(_harmonize(b_case, cop))
                                else:
                                    forms.add(b_case)
    return forms


def build_form_index(lemmas: Iterable[str]) -> dict[str, str]:
    """Map normalised surface form -> lemma. Raises on collisions between lemmas."""
    index: dict[str, str] = {}
    for lemma in lemmas:
        for form in generate_forms(lemma):
            prev = index.get(form)
            if prev is not None and prev != lemma:
                raise ValueError(f"Surface form '{form}' generated for both '{prev}' and '{lemma}'")
            index[form] = lemma
    return index


# --------------------------------------------------------------------------------------
# Tokenisation and sentence splitting with offsets
# --------------------------------------------------------------------------------------

WORD_RE = re.compile(rf"[{TR_LETTERS}]+(?:['’‘][{TR_LETTERS}]+)?")

# Speaker-turn opener in TBMM transcripts, shared by 00 (sample checks) and 01 (segmentation).
# Matches 'AD SOYAD (İl) – ...', 'BAŞKAN – ...', 'İÇİŞLERİ BAKANI AD SOYAD (İl) - ...'.
# Dash variants: en dash and em dash (2000s Word exports) and ASCII hyphen (2020s Aspose exports).
_UPPER_LABEL = TR_UPPER + "ÂÎÛ"
SPEAKER_LINE_RE = re.compile(
    rf"^(?P<label>[{_UPPER_LABEL}][{_UPPER_LABEL}.'’\-/ ]{{2,140}}?)\s*"
    rf"(?:\((?P<paren>[^()]{{1,80}})\))?\s*[–—-]\s+(?P<text>\S.*)$")

_ABBREVIATIONS = {
    "sn", "dr", "prof", "doç", "av", "vb", "vs", "no", "s", "md", "mad", "bkz", "yy", "örn",
    "st", "tel", "gn", "müd", "gen", "org", "kor", "alb", "yrd", "uzm", "ar", "gör", "ltd", "şti",
    "a.ş", "t.c", "b.m", "c", "sy", "say",
}
_SENT_END_RE = re.compile(r"([.!?…]+)([\"”’»)]*)\s+(?=[\"“«(]?[" + TR_UPPER + r"0-9])")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def split_sentences(text: str) -> list[Span]:
    """Rule-based Turkish sentence splitter returning character spans into `text`."""
    spans: list[Span] = []
    start = 0
    for m in _SENT_END_RE.finditer(text):
        end = m.end(2)
        before = text[start:m.start(1)]
        last_word = re.findall(rf"[{TR_LETTERS}.]+$", before)
        lw = normalize_tr(last_word[0]).strip(".") if last_word else ""
        if m.group(1) == "." and (lw in _ABBREVIATIONS or (len(lw) == 1 and lw.isalpha())):
            continue
        if m.group(1) == "." and re.search(r"\d$", before):  # "93." ordinal before a capital
            continue
        seg = text[start:end].strip()
        if seg:
            s = text.index(seg, start)
            spans.append(Span(s, s + len(seg), seg))
        start = m.end()
    tail = text[start:].strip()
    if tail:
        s = text.index(tail, start)
        spans.append(Span(s, s + len(tail), tail))
    return spans


def iter_words(text: str) -> Iterator[Span]:
    for m in WORD_RE.finditer(text):
        yield Span(m.start(), m.end(), m.group(0))


def match_key(word: str) -> str:
    """Normalised lookup key for a word token: lowercase, no circumflex, no apostrophe."""
    return normalize_tr(word).replace("'", "")


# --------------------------------------------------------------------------------------
# Cluster interpretation (shared by 02 and 04)
# --------------------------------------------------------------------------------------

TR_STOPWORDS = set("""
acaba ama ancak artık aslında az bana bazı belki ben beni benim beri bile bir birçok biri birkaç
birşey biz bize bizi bizim böyle böylece bu buna bunda bundan bunlar bunları bunların bunu bunun
burada çok çünkü da daha dahi de defa değil diğer diye dolayı dolayısıyla eğer en fakat gibi göre
hala hangi hatta hem hep hepsi her herhangi herkes hiç hiçbir için ile ilgili ise işte kadar
kendi kendine ki kim kimse mi mı mu mü nasıl ne neden nerede niye o olan olarak oldu olduğu
olduğunu olmak olması olmayan olsun on ona ondan onlar onları onların onu onun orada öyle pek
rağmen sadece şey şimdi şöyle şu şuna şunu tabii tüm ve veya ya yani yine yok zaten sayın
değerli arkadaşlar milletvekilleri efendim teşekkür başkan bakan bir iki üç var olan olarak
""".split())


def cluster_keywords(sentences: list[str], labels, k: int, lemma: str | list[str], n_kw: int) -> dict[int, list[str]]:
    """Distinctive words and bigrams per cluster: tf-idf with each cluster as one document
    (Montariol et al. 2021). Terms present in more than 80% of clusters are dropped, as are
    stopwords and the inflected forms of the lemma itself (all members, for a pooled concept)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    forms = set().union(*(generate_forms(m) for m in ([lemma] if isinstance(lemma, str) else lemma)))
    docs = [" ".join(s for s, l in zip(sentences, labels) if l == c) for c in range(k)]
    if not any(docs):
        return {}
    word_re = re.compile(rf"[{TR_LETTERS}]+")

    def analyzer(doc: str):
        toks = [t for t in word_re.findall(normalize_tr(doc)) if t not in TR_STOPWORDS and t not in forms and len(t) > 2]
        return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]

    vec = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
    try:
        M = vec.fit_transform(docs)
    except ValueError:
        return {}
    vocab = np.array(vec.get_feature_names_out())
    df = (M > 0).sum(0).A1
    keep = df <= max(1, int(0.8 * k)) if k >= 3 else np.ones_like(df, dtype=bool)
    out = {}
    for c in range(k):
        row = M[c].toarray()[0] * keep
        top = np.argsort(-row)[:n_kw]
        out[c] = [vocab[i] for i in top if row[i] > 0]
    return out


# --------------------------------------------------------------------------------------
# Proper nouns, templates, person names and honorific formulas (shared by 01 and 06)
# --------------------------------------------------------------------------------------

_APOS_IN_WORD = re.compile(r"['’‘]")
_CONNECTORS = {"ve", "ile"}
_PERSON_TITLES = ("bey", "hanım", "beyefendi", "hanımefendi")
_POSS_12PL = re.compile(r"(?:[iıuü]m[iıuü]z|m[iıuü]z|[iıuü]n[iıuü]z|n[iıuü]z)")
_NOT_NAME_WORDS = {"türkiye", "türk", "kürt", "azerbaycan", "cumhuriyet", "cumhuriyeti", "parti", "partisi",
                   "grubu", "adına", "büyük", "milli", "yeni", "meclis", "meclisi", "başkanı", "başkan",
                   "komisyonu", "bakanı", "sözcüsü", "vekili", "amiri", "idare", "genel", "yardımcısı"}
# A capitalised word inflected for genitive or for case after a 3rd-person possessive
# ('Milletinin', 'Halkın', 'Savaşında', 'Birliğine') normally ends a name: a capitalised run is
# split after it, except in law titles ('... Hakkında Kanun', '... Dair Kanun').
_CASE_END = re.compile(r"(?:n[iıuü]n|[iıuü]n|n[ae]|nd[ae]n?)$")
_LAW_TITLE_WORDS = {"hakkında", "dair", "ilişkin", "ait"}
_APOS_OK = {"meclis", "parlamento"}   # 'Meclis'e' refers to the TBMM, kept as a common usage


def word_base(word: str) -> str:
    """Normalised word without an apostrophe suffix: "Genç'e" -> 'genç'."""
    return normalize_tr(_APOS_IN_WORD.split(word, 1)[0])


def build_name_gazetteer(speaker_names: Iterable[str], common_forms: set[str]) -> dict:
    """MP-name evidence for the person rule: given names (first word of each name) and the
    consecutive word pairs of full names, normalised. Words that are inflected forms of analysed
    lemmas, stopwords or ethnonyms are not used as given names ('Türk' is also a surname)."""
    given, bigrams = set(), set()
    for name in speaker_names:
        words = [normalize_tr(w) for w in str(name or "").split() if w[:1].isalpha()]
        # Office and guest labels parsed as names ('Azerbaycan Milli Meclisi Başkanı ...') are skipped:
        # a person name has 2-4 words, none of them a stopword or an office/state word.
        if not 2 <= len(words) <= 4 or any(w in TR_STOPWORDS or w in _NOT_NAME_WORDS for w in words):
            continue
        if len(words[0]) >= 3 and words[0] not in common_forms and words[0] not in TR_STOPWORDS \
                and words[0] not in ("türk", "kürt"):
            given.add(words[0])
        bigrams.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return {"given": sorted(given), "bigrams": sorted(bigrams)}


@dataclass
class SentenceEntities:
    """Per-sentence analysis: (start, end, name, action) spans and the word tokens."""
    spans: list
    tokens: list
    by_start: dict


class EntityMatcher:
    """Decides whether a target occurrence lies inside a proper noun or a template.

    Rules, in order (an 'exclude' span wins over a 'tag' span):
      1. config entity_patterns (normalised text; action exclude | tag)
      2. config template_patterns (normalised text; always exclude)
      3. generic proper-noun rule on the original-case sentence (config proper_noun_heads)
      4. runs of two or more all-caps words (speaker or office labels inside the text)
      5. person names (MP-name gazetteer, 'Sayın X', 'X Bey/Hanım', name_like_lemmas) and
         capitalised_exclude lemmas (province 'Ordu')
    """

    def __init__(self, cfg: dict, gazetteer: dict | None = None, target_forms: Iterable[str] = ()):
        default = cfg.get("preprocess", {}).get("entity_policy_default", "exclude")
        # (name, regex, action, case_sensitive): case-sensitive patterns run on the original text.
        self.patterns = [(e["name"], re.compile(e["pattern"]), e.get("action", default), bool(e.get("case_sensitive")))
                         for e in cfg.get("entity_patterns", []) or []]
        self.patterns += [(f"template:{t['name']}", re.compile(t["pattern"]), "exclude", bool(t.get("case_sensitive")))
                          for t in cfg.get("template_patterns", []) or []]
        self.heads = tuple(normalize_tr(h) for h in cfg.get("proper_noun_heads", []) or [])
        forms = set(target_forms)
        # Heads that are themselves target forms ('birliği') do not count with a 1st/2nd person
        # possessive ('Birliğimiz' = our unity).
        self.target_heads = tuple(h for h in self.heads if any(f.startswith(h) for f in forms)) if forms else ()
        self.name_like = {normalize_tr(x) for x in cfg.get("name_like_lemmas", []) or []}
        self.cap_exclude = {normalize_tr(k): v for k, v in (cfg.get("capitalised_exclude") or {}).items()}
        gz = gazetteer or {}
        self.given = set(gz.get("given", []))
        self.bigrams = set(gz.get("bigrams", []))

    # -- helpers -------------------------------------------------------------------------
    def _is_head(self, word: str) -> bool:
        key = match_key(word)
        h = next((h for h in self.heads if key.startswith(h)), None)
        if h is None:
            return False
        if h in self.target_heads and _POSS_12PL.match(key[len(h):]):
            return False
        return True

    @staticmethod
    def _joined(sentence: str, a: Span, b: Span) -> bool:
        return sentence[a.end:b.start].strip() in ("", "-", "–") and not _APOS_IN_WORD.search(a.text)

    def _proper_runs(self, sentence: str, toks: list) -> list:
        spans, run = [], []

        def segments(r: list) -> list[list]:
            if any(normalize_tr(t.text) in _LAW_TITLE_WORDS for t in r):
                return [r]
            out, cur = [], []
            for j, t in enumerate(r):
                cur.append(t)
                key = match_key(t.text)
                if j < len(r) - 1 and t.text[:1].isupper() and len(key) >= 5 and _CASE_END.search(key):
                    out.append(cur)
                    cur = []
            if cur:
                out.append(cur)
            return out

        def flush():
            for seg in segments(list(run)):
                while seg and seg[0].text.lower() in _CONNECTORS:
                    seg.pop(0)
                while seg and seg[-1].text.lower() in _CONNECTORS:
                    seg.pop()
                caps = [t for t in seg if t.text[:1].isupper()]
                heads = [t for t in caps[1:] if self._is_head(t.text)]
                if len(caps) >= 2 and heads:
                    # the name ends at its last head word ('Çanakkale Savaşında | Türk Milletinin')
                    spans.append((seg[0].start, heads[-1].end, "proper_noun", "exclude"))
            run.clear()

        for t in toks:
            cap = t.text[:1].isupper()
            if run and not self._joined(sentence, run[-1], t):
                flush()
            if cap or (run and t.text.lower() in _CONNECTORS):
                run.append(t)
            elif run:
                flush()
        flush()
        caps_run = []
        for t in toks + [None]:
            if t is not None and len(t.text) >= 2 and t.text.isupper() and \
                    (not caps_run or self._joined(sentence, caps_run[-1], t)):
                caps_run.append(t)
                continue
            if len(caps_run) >= 2:
                spans.append((caps_run[0].start, caps_run[-1].end, "caps_label", "exclude"))
            caps_run = [t] if (t is not None and len(t.text) >= 2 and t.text.isupper()) else []
        return spans

    # -- public API ----------------------------------------------------------------------
    def analyse(self, sentence: str) -> SentenceEntities:
        norm = normalize_tr(sentence)
        spans = [(m.start(), m.end(), name, action)
                 for name, rx, action, cs in self.patterns for m in rx.finditer(sentence if cs else norm)]
        toks = list(iter_words(sentence))
        spans += self._proper_runs(sentence, toks)
        return SentenceEntities(spans, toks, {t.start: i for i, t in enumerate(toks)})

    def lookup(self, se: SentenceEntities, sentence: str, start: int, end: int,
               lemma: str) -> tuple[str | None, str | None]:
        """(entity_name, action) for the target occurrence at [start, end), or (None, None)."""
        hits = [(n, a) for a0, b0, n, a in se.spans if a0 <= start < b0 or a0 < end <= b0]
        for n, a in hits:
            if a == "exclude":
                return n, a
        i = se.by_start.get(start)
        word = sentence[start:end]
        if i is not None and word[:1].isupper():
            toks = se.tokens
            prev = toks[i - 1] if i > 0 and self._joined(sentence, toks[i - 1], toks[i]) else None
            nxt = toks[i + 1] if i + 1 < len(toks) and self._joined(sentence, toks[i], toks[i + 1]) else None
            if lemma in self.cap_exclude and i > 0:
                return f"capitalised:{self.cap_exclude[lemma]}", "exclude"
            # Turkish writes an apostrophe before suffixes only on proper nouns: a capitalised target
            # with an apostrophe that does not follow another capitalised word is a name
            # ('Ulus'taki', 'Ordu'da', 'Genç'in'); 'Türk Milleti'nin' is not affected.
            if _APOS_IN_WORD.search(word) and lemma not in _APOS_OK and \
                    (prev is None or not prev.text[:1].isupper()):
                return "proper_apostrophe", "exclude"
            base = word_base(word)
            if prev is not None and (normalize_tr(prev.text) == "sayın"
                                     or (prev.text[:1].isupper() and (word_base(prev.text) in self.given
                                         or f"{word_base(prev.text)} {base}" in self.bigrams))):
                return "person_name", "exclude"
            if nxt is not None:
                nb = word_base(nxt.text)
                if nb.startswith(_PERSON_TITLES) or (nxt.text[:1].isupper() and f"{base} {nb}" in self.bigrams):
                    return "person_name", "exclude"
                if lemma in self.name_like and nxt.text[:1].isupper() and nb not in _CONNECTORS \
                        and not self._is_head(nxt.text):
                    return "person_name", "exclude"
        if hits:
            return hits[0]
        return None, None


class HonorificReducer:
    """Deletes honorific words directly before a target ("aziz milletimiz" -> "milletimiz").

    Returns the reduced text and the removals as (position in the reduced text, removed text), so
    the unreduced text of any span can be rebuilt with `unreduce`."""

    def __init__(self, cfg: dict):
        hc = cfg.get("honorific_reduction") or {}
        self.enabled = bool(hc.get("enabled", False))
        hon = [normalize_tr(h) for h in hc.get("honorifics", [])]
        restricted = [normalize_tr(h) for h in hc.get("restricted", [])]
        self.restricted = set(restricted)
        words = sorted(set(hon) | self.restricted, key=len, reverse=True)
        if not self.enabled or not words:
            self.rx = None
            return
        poss = "|".join(normalize_tr(b) for b in hc.get("possessive_bases", []))
        anyf = "|".join(normalize_tr(b) for b in hc.get("any_form", []))
        word_alt = "|".join(words)
        # Matching runs on normalised text (same length as the original), so offsets carry over.
        self.rx = re.compile(rf"(?<![{TR_LETTERS}])((?:(?:{word_alt})(?:\s*,\s*|\s+ve\s+|\s+))+)"
                             rf"(?=(türk\s+)?((?:{poss})m[iıuü]z|(?:{anyf})|millet|halk))")
        self.word_rx = re.compile(rf"{word_alt}")
        self.poss_rx = re.compile(rf"(?:türk\s+)?(?:{poss})m[iıuü]z") if poss else None
        self.any_rx = re.compile(rf"(?:{anyf})") if anyf else None

    def __call__(self, text: str) -> tuple[str, list[tuple[int, str]]]:
        if self.rx is None:
            return text, []
        norm = normalize_tr(text)
        out, removals, last, shift = [], [], 0, 0
        for m in self.rx.finditer(norm):
            used = set(self.word_rx.findall(m.group(1)))
            rest = norm[m.end():]
            if m.group(3) in ("millet", "halk") and not m.group(2):
                continue                        # bare 'millet'/'halk' only after 'Türk'
            if used & self.restricted:
                if not ((self.poss_rx and self.poss_rx.match(rest)) or (self.any_rx and self.any_rx.match(rest))):
                    continue                    # 'büyük' only before 1pl possessive or Meclis
            out.append(text[last:m.start()])
            removals.append((m.start() - shift, text[m.start():m.end()]))
            shift += m.end() - m.start()
            last = m.end()
        if not removals:
            return text, []
        out.append(text[last:])
        return "".join(out), removals

    @staticmethod
    def unreduce(reduced: str, removals: list[tuple[int, str]], start: int, end: int) -> str:
        """Unreduced version of reduced[start:end] (removals at positions start..end are restored)."""
        pieces, cur = [], start
        for pos, removed in removals:
            if start <= pos <= end:
                pieces.append(reduced[cur:pos])
                pieces.append(removed)
                cur = pos
        pieces.append(reduced[cur:end])
        return "".join(pieces)


class PhraseMatcher:
    """Single lemmas and multi-word expressions (all words fixed except the inflecting last one),
    matched longest first on normalised word keys. Used by 06 for set B."""

    def __init__(self, units: dict[str, tuple[str, str]]):
        """units: {surface spec ('sosyal devlet' or 'enerji'): (family, member)}."""
        self.single: dict[str, tuple[str, str]] = {}
        self.phrases: list[tuple[list[str], set[str], tuple[str, str]]] = []
        for spec, fm in units.items():
            words = [normalize_tr(w) for w in spec.split()]
            if len(words) == 1:
                for f in generate_forms(words[0]):
                    if f in self.single and self.single[f] != fm:
                        raise ValueError(f"Surface form '{f}' generated for both {self.single[f]} and {fm}")
                    self.single[f] = fm
            else:
                self.phrases.append((words[:-1], generate_forms(words[-1]), fm))
        self.phrases.sort(key=lambda x: -len(x[0]))

    def match(self, keys: list[str]) -> list[tuple[int, int, str, str]]:
        """[(first_token, last_token_exclusive, family, member)] for a list of normalised keys."""
        out, i, n = [], 0, len(keys)
        while i < n:
            hit = None
            for mods, heads, fm in self.phrases:
                L = len(mods)
                if i + L < n and keys[i:i + L] == mods and keys[i + L] in heads:
                    hit = (i, i + L + 1, *fm)
                    break
            if hit is None and keys[i] in self.single:
                hit = (i, i + 1, *self.single[keys[i]])
            if hit:
                out.append(hit)
                i = hit[1]
            else:
                i += 1
        return out


# --------------------------------------------------------------------------------------
# IO helpers
# --------------------------------------------------------------------------------------


def atomic_write_parquet(df, path: Path) -> None:
    """Write a DataFrame to Parquet atomically (write temp file, then rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def chunked(iterable: Iterable, size: int) -> Iterator[list]:
    it = iter(iterable)
    while True:
        block = list(itertools.islice(it, size))
        if not block:
            return
        yield block
