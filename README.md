# legal-rrl-retrieval

A research prototype for **prior-case retrieval using rhetorical role labelling (RRL)**. Each sentence of a court judgment gets a functional role (facts, issue, ratio, …). Those roles then shape both the first-stage embedding retrieval and the LLM reranking.

```
judgment ─► sentences ─► RRL tagger ─► role segments ─► embeddings + role metadata ─► first stage ─► LLM rerank ─► metrics
                         (LLM | supervised | gold)                            (BM25 | dense | role-aware | RRF)   (pointwise | listwise)
```

The whole pipeline runs offline on a synthetic toy dataset: a hashing embedder and a deterministic mock LLM stand in for the real models. Changing the configs switches to real models.

## Method

**Labels.** The label set comes from Kalamkar et al. (2022) and SemEval-2023 Task 6. It is configurable (`labels:` in a config).

`PREAMBLE, FAC, RLC, ISSUE, ARG_PETITIONER, ARG_RESPONDENT, ANALYSIS, STA, PRE_RELIED, PRE_NOT_RELIED, RATIO, RPC, NONE`

**Preprocessing.** The regex sentence splitter (`rrlir/preprocess/sentences.py`) does not break at legal abbreviations (`Sec.`, `v.`, `Mr.`, `No. 5`, initials, `S.C.C.`), inside citations such as `(2004) 5 SCC 1`, or at decimals. A citation at the end of a sentence still ends it. Placeholders such as `FRAGMENT_SUPPRESSED` are kept as plain text. A placeholder followed by a full stop and a capital ends a sentence like any other word. If a dataset already gives the sentences (IL-PCR, LegalEval), they are kept as given.

**RRL taggers.** The three taggers (`llm`, `supervised`, `gold`) share one interface (`rrlir/tagging`); `none` is a baseline.
- `llm`: zero- or few-shot. Sentences are tagged in windows of `tagger.window`, with `tagger.context` unlabelled context sentences on each side. The reply must contain a JSON object that passes validation: every id present, every label in the label set. A failed parse is retried and then falls back to NONE (or to the last label, if NONE is not in the label set). Fallbacks are counted and never cached. Results are cached per LLM call and per document. JSON wrapped in prose or a code fence is accepted.
- `supervised`: a hierarchical tagger. Each sentence is encoded with a BERT-style model (default `law-ai/InLegalBERT`) and mean-pooled. A sentence-level BiLSTM or small Transformer adds document context, and a linear-chain CRF (written from scratch, brute-force tested) decodes the labels. It trains on LegalEval RR (`rrlir train-tagger`). If no `train_path` is given, it trains on the gold roles of the configured dataset.
- `gold`: labels from the dataset. This gives an oracle upper bound. It is the config default, and the toy configs set it explicitly.
- `none`: every sentence is NONE. Use this with role-agnostic methods on data without roles.

**Segmentation.** Consecutive sentences with the same role are merged into segments. Segments longer than `segmentation.chunk_tokens` are split at sentence boundaries. A single sentence longer than the limit is cut into pieces by tokens.

**First-stage retrieval** (`retrieval.method`):

| Name | Config | Score |
|---|---|---|
| B1 | `bm25` | BM25 over full documents |
| B2 | `dense_doc` | cosine with a single document vector (`dense_doc_mode: truncate` or `mean` of chunks) |
| B3 | `dense_chunk` | max cosine over role-agnostic chunks |
| Ours-1 | `role_aware` | role-weighted max-sim, below |
| Ours-2 | `dense_chunk` or `role_aware` + `drop_roles` | low-value roles (e.g. PREAMBLE, NONE) removed before indexing (`dense_doc` and `bm25` ignore `drop_roles`) |
| Hybrid | `hybrid` | reciprocal rank fusion of `fusion.components` |

Ours-1 scores a query $q$ against a document $d$ as follows, where $d_r$ is the set of $d$'s segments with role $r$:

$$
s(q,d)=\sum_{r} w_r \,\max_{i\in d_r}\cos(e_q,e_i)
$$

- A role missing from $d$ contributes 0 (`missing_role: zero`).
- With `missing_role: renormalize`, the score is instead divided by the sum of the weights of the roles present in $d$.
- The weights $w_r$ come from `role_weights`, or are learned on the dev split (`learn_weights.method`):
  - `grid`: an exhaustive grid with step `grid_step` over the roles in `grid_roles`, maximising MAP, nDCG@10 or MRR. The default `grid_roles` are the roles with a nonzero initial weight. Roles outside the grid get weight 0. Ties go to the first combination in grid order.
  - `logreg`: logistic regression on per-role max-sim features of relevant versus sampled non-relevant documents. Coefficients are clipped at 0.
  - Learned weights are written to `learned_weights.json` and used for that run. To reuse them in another config (for example dev → test on IL-PCR), copy them into `role_weights`.
  - Learning refuses to run if its split shares any query with the evaluation split, or if the dataset declares no splits. Asking for a split the dataset does not declare is also an error, never a silent fallback to all queries.

In prior-case retrieval the query is itself a judgment, so for `role_aware`, `query_mode` sets how the query is embedded. BM25 and the B2/B3 dense baselines always use the whole query text.
- `whole`: the whole query text gives $e_q$.
- `roles`: $e_q$ is the mean of the query's segments whose role is in `query_roles` (default FAC and ISSUE). If the query has none of those roles, the whole text is used.
- `role_matched`: there is no single $e_q$. Each role $r$ of the query is matched against the same role of the document:

$$
s(q,d)=\sum_r w_r \max_{j\in q_r,\ i\in d_r}\cos(e_j,e_i)
$$

**LLM reranking** (`rerank`) takes the top `top_k` first-stage candidates (default 50):
- `representation: raw` uses the first `token_budget` tokens of each text.
- `representation: roles` uses role-tagged blocks (`[FACTS] … [ISSUE] … [RATIO] …`) in `role_order`. Roles not in `role_order` are left out. Inside the budget, roles that need less than an equal share pass the surplus to the others (water-filling). If no listed role occurs, the raw text is used instead.
- The query always gets the same representation as the candidates.
- `mode: pointwise` grades each candidate 0–3; ties keep the first-stage order. A reply that still fails to parse after the retries gets grade 0 and is counted in `rerank_stats.json`.
- `mode: listwise` uses a sliding window from the bottom of the list to the top (RankGPT style). Malformed permutations are repaired: duplicates and unknown ids are dropped and missing ids appended. A window whose reply never parses keeps its order.
- Candidates below `top_k` stay in first-stage order.

**Evaluation.** The metrics are Recall@{10,50,100}, MAP, MRR and nDCG@10 (graded gains $2^{rel}-1$). Ties break by doc id. Queries with no relevant document are skipped. RRL macro-F1 is added when gold roles exist. Every run updates `runs/_results/results.csv` and `results.md`, one row per config. When reranking is on, the row also shows the first-stage MAP. `rrlir compare A.yaml B.yaml --metric map` runs a paired randomisation test on the per-query scores in each config's `output_dir` (it reads the YAML only, without `--set` overrides).

## Setup

```bash
uv sync --all-extras        # core + dense (sentence-transformers) + llm (anthropic, openai) + supervised (torch, transformers) + dev
```

```bash
uv run pytest -q
```

The test suite needs no network, models or API keys.

API keys are read only from environment variables: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or whatever `llm.api_key_env` names. For a local OpenAI-compatible server (vLLM, Ollama), set `llm.provider: openai` and `llm.base_url`; no key is needed.

## Reproducing the ablation

**Toy data.** This runs offline:

```bash
bash scripts/run_ablation.sh          # runs every configs/toy_*.yaml (~15 s), then writes runs/_results/results.md
```

```bash
uv run rrlir compare configs/toy_ours1_uniform.yaml configs/toy_ours2_role_filter.yaml --metric map
```

| Ablation question | Configs |
|---|---|
| B1 vs B2 vs B3 vs Ours-1 | `toy_b1_bm25`, `toy_b2_dense_doc`, `toy_b3_dense_chunk`, `toy_ours1_role_aware` |
| Role filtering (Ours-2) | `toy_b3_dense_chunk` vs `toy_b3_filtered`; `toy_ours1_uniform` vs `toy_ours2_role_filter` |
| Learned role weights | `toy_ours1_learned_grid`, `toy_ours1_learned_logreg` |
| Query representation | `toy_ours1_role_aware` (roles) vs `toy_ours1_role_matched` |
| Hybrid | `toy_hybrid_rrf` |
| Tagger source (gold / LLM / supervised) | `toy_ours1_role_aware`, `toy_llmtag_mock_ours1`, `toy_suptag_ours1` |
| Rerank: raw vs role-structured, pointwise vs listwise | `toy_rerank_pointwise_raw`, `toy_rerank_pointwise_roles`, `toy_rerank_listwise_roles` |

The toy numbers only show that the pipeline works. The documents are synthetic, the embedder is a hashing embedder, the mock LLM tags with keyword rules and reranks by word overlap, and there are 3 test queries.

**Real experiments.** Start from `configs/templates/` and copy one config per ablation cell:

1. Get a dataset ([docs/DATASETS.md](docs/DATASETS.md)). Start from `templates/aila2019_ours1.yaml`, `ilpcr_ours1.yaml` or `coliee_ours1.yaml`, and set `dataset.path`.
2. Choose the embedder (`templates/bge_m3_role_aware.yaml`). The first use downloads `BAAI/bge-m3`, roughly 2.3 GB.
3. Choose the tagger:
   - LLM: `templates/llmtag_anthropic.yaml` or `llmtag_vllm.yaml`. Run `uv run rrlir estimate-cost <config>` first to see the call count, tokens and USD; fill the `price_*_per_mtok` fields from your provider's pricing page.
   - Supervised: download LegalEval RR, then `uv run rrlir train-tagger configs/templates/suptag_inlegalbert.yaml`. The first use downloads `law-ai/InLegalBERT`, roughly 0.5 GB.
4. Turn on reranking with `templates/rerank_anthropic.yaml` or `rerank_vllm.yaml`.
5. Run each config with `uv run rrlir run <config>`, then `uv run rrlir report runs/_results`.

The stages can also be run one at a time. Each reads the previous stage's artifacts from `output_dir`:

```bash
uv run rrlir tag CONFIG
```

```bash
uv run rrlir index CONFIG
```

```bash
uv run rrlir retrieve CONFIG
```

```bash
uv run rrlir rerank CONFIG
```

```bash
uv run rrlir evaluate CONFIG
```

Any config field can be overridden on the command line:

```bash
uv run rrlir run configs/toy_ours1_role_aware.yaml --set retrieval.k=50 --set retrieval.query_mode=whole
```

## Directory layout

```
configs/            one YAML = one experiment (toy_*.yaml run offline; templates/ for real data and models)
data/               datasets, gitignored (data/raw/<name>/ as downloaded; see docs/DATASETS.md)
docs/DATASETS.md    access instructions and assumed formats for AILA 2019, IL-PCR, COLIEE, LegalEval RR
runs/               outputs, gitignored
  <config name>/    tags.json, run_first_stage.trec, run_final.trec, metrics.json; when applicable:
                    rrl.json (gold roles exist), index/ (dense methods), learned_weights.json,
                    rerank_stats.json (rerank on); config.resolved.yaml + run.log (`rrlir run` only)
  _results/         results.csv + results.md across all configs
  _cache/           LLM replies (one JSON per request), tag cache, embedding cache, llm_usage.jsonl
  _models/          supervised tagger checkpoints
                    (by default _cache, _models and _results are relative to the working directory, not output_dir)
scripts/            run_ablation.sh
src/rrlir/
  config.py         pydantic schema for configs (experiment defaults; a few internal constants
                    such as parse-retry counts for reranking and logreg step sizes live in their modules)
  types.py          Document, Segment, Dataset, Run, Qrels
  pipeline.py       stages: tag → index → retrieve → rerank → evaluate
  cli.py            typer CLI
  data/             TREC/JSONL I/O, toy dataset, AILA / IL-PCR / COLIEE / LegalEval RR loaders
  preprocess/       legal sentence splitter
  tagging/          gold, LLM, supervised (BERT + BiLSTM/Transformer + CRF)
  segment.py        role segments and chunking
  embed/            hashing (offline) and sentence-transformers embedders, embedding cache
  index/            numpy vector store with role metadata
  retrieve/         BM25, dense doc, dense chunk, role-aware, RRF
  weights.py        grid-search and logistic-regression role-weight learning
  rerank/           representations, pointwise and listwise rerankers
  llm/              Anthropic, OpenAI-compatible and mock clients, disk cache, usage/cost log, JSON helpers
  eval/             IR metrics, RRL F1, report tables, significance test
  utils/            seeds, logging, stable hashing, JSON helpers
tests/              unit tests (splitter, segmentation, role scoring, metrics, CRF, …) + end-to-end toy runs
```

## Reproducibility

- `rrlir run` sets the seeds from `seed`, logs to `runs/<name>/run.log` and saves the resolved config. The single-stage commands do neither.
- LLM outputs are cached on disk. The cache key covers provider, model, endpoint, temperature, max tokens and the exact prompt, so re-running an unchanged config makes no new calls for replies that passed validation. Replies that failed validation are evicted and requested again.
- Every LLM call is logged, with its token counts and cost, to `runs/_cache/llm_usage.jsonl`.

## Known limitations

- The AILA loader has been checked against the real release; BM25 on its test split (Q11–Q50) gives MAP 0.124 (`configs/aila2019_b1_bm25.yaml`). The IL-PCR and COLIEE loaders were written against the layouts in their docstrings, which come from public documentation, and have not yet been checked against the real files.
- The real model and LLM paths (bge-m3, InLegalBERT, Anthropic, vLLM) are implemented but were not run while building this, because that needs downloads or API keys. The tests use offline stand-ins:
  - the supervised tagger runs with a tiny random encoder;
  - the OpenAI-compatible client runs against a fake SDK;
  - the Anthropic client is checked only for its missing-key error;
  - retrieval uses the hashing embedder.
- The splitter never splits after a single letter, so that initials are safe. As a result, a sentence ending in a judge's initial ("Rao, J. The appeal") or in "Plan A." merges with the next sentence.
