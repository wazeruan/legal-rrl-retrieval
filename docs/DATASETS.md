# Datasets: access and expected layout

Access terms, sizes and URLs were taken from the dataset pages and papers on 2026-12-02. Of these, only the AILA zip (20.7 MB, md5 matches) has been downloaded and checked; the other sizes and links are not verified. Access terms change, so re-check before relying on them. Nothing here is downloaded automatically.

All loaders return the same `Dataset` (corpus, queries, TREC-style qrels, optional query splits).
The generic `trec` loader reads any directory in this layout:

```
data/<name>/
  corpus.jsonl     # {"doc_id": ..., "text": ..., optional "sentences": [...], "roles": [...] (gold labels)}
  queries.jsonl    # same schema; a query is itself a judgment
  qrels.trec       # "<qid> 0 <doc_id> <rel>"
  splits.json      # optional {"train": [qids], "dev": [...], "test": [...]}
```

## Retrieval benchmarks

| Dataset | Jurisdiction | Size | Access | Loader |
|---|---|---|---|---|
| FIRE AILA 2019, Task 1 (precedents) | India (Supreme Court) | 2,914 candidate docs, 50 queries (10 train / 40 test in the original task) | Public, CC BY 4.0. Zenodo record [4063986](https://zenodo.org/records/4063986), `AILA_2019_dataset.zip`, about 20.7 MB. Mirrored as [mteb/AILA_casedocs](https://huggingface.co/datasets/mteb/AILA_casedocs). | `aila2019` |
| IL-PCR (inside IL-TUR) | India | 827 / 118 / 237 train / dev / test queries; 4.3k / 1k / 1.7k candidates | [Exploration-Lab/IL-TUR](https://huggingface.co/datasets/Exploration-Lab/IL-TUR), folder `pcr`. **Gated**: log in to Hugging Face and accept the conditions. CC BY-NC-SA 4.0. The whole repo is about 1.6 GB, but only `pcr/` is needed. | `ilpcr` |
| COLIEE Task 1 (case law retrieval) | Canada (Federal Court) | ~1.7k train queries, ~400 test (2025 edition) | **Not publicly downloadable.** You apply to the COLIEE organisers and sign their data-use agreement; see the COLIEE website for the current edition. | `coliee` |

Notes:
- AILA queries are short fact descriptions, not full judgments. They have no roles, so use `retrieval.query_mode: whole` for AILA, or tag the query as well (expected to come out mostly as FAC; not yet tested).
- In IL-PCR and COLIEE the query is a full judgment whose citations are suppressed in the source data (COLIEE uses `FRAGMENT_SUPPRESSED` placeholders, which the loader keeps verbatim). There, `query_mode: roles` or `role_matched` is the intended setting.
- **AILA's format was checked against the real Zenodo release on 2026-12-02** (checksum matched; 2,914 docs, 50 queries, 195 relevant pairs). **The IL-PCR and COLIEE formats below are still assumptions from public documentation.** Each loader's docstring states its exact assumption.

**Assumed layouts and derived splits**
- **AILA** (`dataset.path: data/raw/aila2019`, searched recursively):
  - files: `Object_casedocs/C<n>.txt`, `Query_doc.txt` (`AILA_Q<n>||<text>` per line), and `relevance_judgments_priorcases.txt` (`AILA_Q<n> Q0 C<n> <rel>`, where rel > 0 is relevant);
  - splits: `train` = Q1–Q10 and `test` = Q11–Q50. `dev` is a copy of `train`, because AILA has no dev set.
- **IL-PCR** (`dataset.path: data/raw/il-tur/pcr`):
  - files: JSONL, JSON or parquet (parquet needs `uv add pyarrow`) with names containing the split and `quer` or `cand`, e.g. `test_queries.jsonl` and `test_candidates.jsonl`;
  - record fields: `id`, `text` (a list of sentences) and `relevant_candidates`;
  - each split has its own candidate pool, so one config loads one `dataset.split` (train, dev or test).
- **COLIEE** (`dataset.path: data/raw/coliee/<year>`, one year per config):
  - layout: exactly one case directory (named `*files*`, e.g. `task1_train_files_2025/`) and one `*label*.json` file;
  - every case file, query files included, is in the corpus, and a query is never its own candidate;
  - splits: `dev` is a deterministic 20% of the labelled queries and `train` the rest. `test` (and `all`) is every labelled query; use it for a test year.
- IL-PCR gives each case's text as a list of sentences. The loader keeps those sentences rather than re-splitting the text.

### Getting each one

```bash
# AILA 2019 (public; ~21 MB)
mkdir -p data/raw/aila2019 && cd data/raw/aila2019
curl -L -o AILA_2019_dataset.zip "https://zenodo.org/records/4063986/files/AILA_2019_dataset.zip?download=1"
md5 AILA_2019_dataset.zip   # expect 07f9621e385ff0d4540ce8dfd76b0c21
unzip AILA_2019_dataset.zip
```

```bash
# IL-PCR (gated: accept the terms on the HF page first; `hf` comes with `uv sync --all-extras`)
uv run hf auth login
uv run hf download Exploration-Lab/IL-TUR --repo-type dataset --include "pcr/*" --local-dir data/raw/il-tur
```

For COLIEE: once you have access, unpack the Task 1 files into `data/raw/coliee/<year>/`. The loader expects the standard layout: `task1_train_files_<year>/*.txt` and `task1_train_labels_<year>.json` (query file → list of noticed case files).

## Rhetorical-role training data (for the supervised tagger)

| Dataset | Labels | Size | Access |
|---|---|---|---|
| BUILD / LegalEval RR (Kalamkar et al. 2022; SemEval-2023 Task 6A) | The 13 labels used here (PREAMBLE … NONE) | ~246 train judgments plus a dev file (dev size not checked); ~40k sentences overall | Public, CC BY-SA 4.0. [Competition page](https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/). Files: `https://storage.googleapis.com/indianlegalbert/OPEN_SOURCED_FILES/Rhetorical_Role_Benchmark/Data/{train,dev}.json`. The test labels were never released, so evaluate on dev. |
| IL-TUR `rr` (Malik et al. 2022) | A different 13-label set (Fact, Issue, …, Dissent, PrecedentOverruled) | 100 docs (Competition Law + Income Tax) | Gated, same as IL-PCR. Only a label mapping and record converter exist (`ILTUR_RR_LABEL_MAP`, `load_iltur_rr_records` in `rrlir/data/legaleval_rr.py`). It is not yet wired to `train-tagger`. |

The format of LegalEval `train.json` is a list of documents, each `{"id", "data": {"text"}, "annotations": [{"result": [{"value": {"start", "end", "text", "labels": [LABEL]}}]}]}`. Each span is one sentence and must carry exactly one label. Documents without annotations are skipped with a warning.
