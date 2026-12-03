# Datasets: access and expected layout

Checked 2026-12-02. Access terms change, so re-check before relying on them. Nothing here is downloaded automatically.

All loaders return the same `Dataset` (corpus, queries, TREC-style qrels, optional query splits).
The generic `trec` loader reads any directory in this layout:

```
data/<name>/
  corpus.jsonl     # {"doc_id": ..., "text": ..., optional "sentences": [...], "roles": [...]}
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
- AILA queries are short fact descriptions, not full judgments. They have no roles, so use `retrieval.query_mode: whole` for AILA, or tag the query as well (it will mostly come out as FAC).
- In IL-PCR and COLIEE the query is a full judgment with its citations masked. There, `query_mode: roles` or `role_matched` is the intended setting.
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
# IL-PCR (gated: accept the terms on the HF page first, then)
uv run huggingface-cli login
uv run huggingface-cli download Exploration-Lab/IL-TUR --repo-type dataset --include "pcr/*" --local-dir data/raw/il-tur
```

For COLIEE: once you have access, unpack the Task 1 files into `data/raw/coliee/<year>/`. The loader expects the standard layout: `task1_train_files_<year>/*.txt` and `task1_train_labels_<year>.json` (query file → list of noticed case files).

## Rhetorical-role training data (for the supervised tagger)

| Dataset | Labels | Size | Access |
|---|---|---|---|
| BUILD / LegalEval RR (Kalamkar et al. 2022; SemEval-2023 Task 6A) | The 13 labels used here (PREAMBLE … NONE) | 246 train / 30 dev judgments; ~40k sentences | Public, CC BY-SA 4.0. [Competition page](https://legal-nlp-ekstep.github.io/Competitions/Rhetorical-Role/). Files: `https://storage.googleapis.com/indianlegalbert/OPEN_SOURCED_FILES/Rhetorical_Role_Benchmark/Data/{train,dev}.json`. The test labels were never released, so evaluate on dev. |
| IL-TUR `rr` (Malik et al. 2022) | A different 13-label set (Fact, Issue, …, Dissent, PrecedentOverruled) | 100 docs (Competition Law + Income Tax) | Gated, same as IL-PCR. Needs a label mapping (see `rrlir/data/legaleval_rr.py`). |

The format of LegalEval `train.json` is a list of documents, each `{"id", "data": {"text"}, "annotations": [{"result": [{"value": {"start", "end", "text", "labels": [LABEL]}}]}]}`.
