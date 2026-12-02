# TBMM semantic change pipeline

Code for a study of semantic change in the plenary transcripts of the Turkish Grand National Assembly (Genel Kurul Tutanakları), 2000–2026. The transcripts are downloaded from tbmm.gov.tr by step 0; no transcript data or results are included in this repository. All settings live in `config.yaml`.

The study uses two word sets:

- **Set A** (`targets`, `concepts`, `controls`) is analysed for meaning change in steps 1–5: 38 lemmas in 16 families.
  - Three pooled concepts are also analysed as single units: `küresellik`, `göç_birleşik` and `kuşak_nesil`. A pooled unit can drift because the mix of its member words changes, so read it next to its members.
  - Six control words set the level of normal drift: bina, kitap, mektup, otobüs, kamyon, kahve. They were selected from 140 everyday nouns with `tools/screen_controls.py`, on frequency stability, name-likeness, collocate concentration and procedural use, followed by a reading of 30 random sentences per word. Common body and time words (göz, ayak, saat, kalem) are mostly idiomatic or procedural in parliament and make poor controls.
  - *Küresellik* itself occurs only four times, so *küresel* heads that family.
- **Set B** (`mining.families`) is not analysed for meaning change. Step 6 counts it, finds its collocations and measures its association with set A and within set B. It has 22 families of single lemmas and multi-word expressions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # install the CUDA build of torch from pytorch.org for GPU use
```

Step 2 needs a GPU for a full run (about 3 hours on an 8 GB card). Step 1 takes about 3 hours on 12 CPU cores.

## Run order

| Step | Command | Output |
|---|---|---|
| 0 | `python 00_scrape_tbmm.py --contact you@example.org --to-parquet` | `data/raw/` transcripts (resumable) |
| 1 | `python 01_preprocess_parliament.py --workers 8` | `data/interim/` turns, usages, counts, QA report |
| 2 | `python 02_embed_and_cluster.py` | `data/embeddings/<variant>/` vectors; `results/<variant>/gmm/` senses (`clustered_senses.parquet`, `sense_interpretations.json`, `sense_labels_template.csv`) |
| 3 | `python 03_temporal_slicing.py` | `data/slices/<variant>/` year slices (sparse years merged, e.g. `2001-2003`) and equal-size samples |
| 4 | `python 04_quantify_shift.py` | `results/<variant>/gmm/shift_metrics.csv`: cosine distance to the baseline and noise-corrected APD between adjacent slices, each compared with the controls (`*_vs_controls_z`, `*_above_controls`) |
| 5 | `python 05_changepoint_detection.py` | `results/<variant>/gmm/changepoints/`: break years per lemma on the series minus the per-year control mean, and abrupt changes between adjacent slices |
| 6 | `python 06_text_mining.py` | `results/mining/`: counts per year, role and party; trends (Mann–Kendall, Theil–Sen); collocations (Log Ratio, G2); sentence NPMI between units; a report |

Every script accepts `--config`, `--verbose` and `--help`. Logs go to `logs/`. For a quick test, run `00 --terms 27 --limit 5` and then `01 --limit 5`.

### Tools

| Script | Purpose |
|---|---|
| `tools/screen_controls.py` | Screens candidate control words and writes a CSV and a page of random example sentences for reading. |
| `tools/validate_clustering.py` | Tests the sense-number rule of step 2 on pseudo-words (merged lemmas) and single lemmas. |
| `tools/within_party_check.py` | Tests whether a word's change holds inside parties or comes from a change in which parties use it. |
| `tools/apply_exclusions.py` | Applies `exclude_sittings`, the `iş birliği` / `Gümrük Birliği` exclusions and canonical party labels to existing step 1 outputs, without rerunning step 1. |

## Method notes

### Which occurrences count

- A target inside a proper noun is dropped: parties, institutions, state and country names, laws, committees, holidays, organisations and people (*Türkiye Cumhuriyeti*, *Adalet Partisi*, *Avrupa Birliği*, *Gümrük Birliği*, *Kamer Genç*). The rules are in `lsc_common.EntityMatcher` and are shared by steps 1 and 6:
  - `entity_patterns`: lowercase regexes; patterns marked `case_sensitive` run on the original text;
  - `template_patterns`: procedural phrases (*Meclis araştırması*, *kamuoyunun bilgisine sunarım*);
  - a run of capitalised words containing a head word from `proper_noun_heads` (*Bakanlığı*, *Partisi*, *Kanunu*);
  - all-caps labels;
  - person names, from an MP-name gazetteer built from the speaker labels, *Sayın X*, *X Bey* and `name_like_lemmas`.
- A target inside a common phrase that is not a name is kept and tagged (*yerli ve milli*, *birlik ve beraberlik*, *insan hakları*).
- *İş birliği* is excluded from *birlik*. It was written *işbirliği* until about 2005 and *iş birliği* afterwards, so keeping it would make *birlik* drift for a spelling reason.
- Honorifics are reduced, not dropped: *aziz milletimiz* becomes *milletimiz*. Each reduced usage keeps its `unreduced_sentence`.
- Eleven sittings from 2006–2007 have letter-spaced text (*ulus la ra ra sı*) that produces false matches. They are listed in `preprocess.exclude_sittings` and skipped.
- `qa_report.json` lists exclusions by reason with examples, and the most frequent capitalised contexts that were kept, for review.

### Matching

Target matching is rule-based, with Zemberek as a second check. `lsc_common.generate_forms` lists every inflected form of a lemma: vowel harmony, buffer consonants, consonant softening, vowel elision (*nesil* → *nesli*), compounds with a possessive (*kamuoyu* → *kamuoyunu*), loanwords with front harmony (*liyakat*, *istiklal*) and blocked lexicalised forms (*birlikte*). Derivations are separate words and are not matched: *milletvekili*, *Türkiye*, *ulusal*, *vatandaş*.

### Measuring change

- Embeddings come from BERTurk (layers 8–10). The inflected target is replaced by its lemma before encoding (`toklem`, after Laicher et al. 2021); `data/embeddings/fragmentation.csv` shows how the tokenizer splits the original forms.
- The primary measures do not depend on sense clusters:
  - cosine distance of each slice's mean usage vector to the baseline slice, minus a split-half noise floor. The baseline is the lemma's first slice (2000 for most words); `slicing.baseline: years` sets a fixed range instead;
  - noise-corrected APD between adjacent slices: the mean distance between the two slices minus the mean distance within them, which is half the unbiased squared MMD with a cosine kernel. It has a permutation p-value.
- With about 300 usages per slice the APD test also picks up ordinary topic changes; the control *kitap* differs between 2005 and 2006. Every value is therefore compared with the controls for the same year, and step 5 works on the series minus the per-year control mean.
- Senses from step 2 (PCA + GMM on a year-balanced sample of 1,500 usages, with size and resampling-stability checks) are used to read results, not as evidence of change. The rule did not pass a pseudo-word test: two merged lemmas gave three senses and a 90/10 mixture gave one. `sense_labels_template.csv` is for labelling senses by hand.

### Break years

Break years come from the data; no events were fixed in advance, so they are descriptive. Each break is labelled `step` (a jump), `gradual` (steady drift, where the break year is only where the drift crosses the mean) or `ambiguous`. Read break years against `slicing_report.csv`, because merged slices blur dates.

### Party labels

The party of a speaker is inferred from applause notes in the transcript (*AK PARTİ sıralarından alkışlar*) and normalised by `lsc_common.canonical_party`. About two thirds of usages get a label. `party_lineages` in `config.yaml` merges a party with its direct successors for comparisons over time (HDP → Yeşil Sol Parti → HEDEP → DEM PARTİ).

### Collocations

Collocates in step 6 are grouped by their first five letters, a fixed-prefix stemming for Turkish (Can et al. 2008). The most frequent full form is shown. Each collocate is ranked by Log Ratio (effect size) and by G2 (evidence).
