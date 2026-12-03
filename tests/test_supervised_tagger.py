"""Supervised tagger: CRF correctness, model shapes, overfitting, checkpoints, end to end.

All runs use the CPU and a randomly initialised tiny encoder (no network, no model downloads).
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
import torch

from rrlir.config import DEFAULT_LABELS, Config, SupervisedTaggerCfg, load_config
from rrlir.data.toy import build_toy
from rrlir.eval.rrl_f1 import rrl_scores
from rrlir.pipeline import run_all
from rrlir.preprocess.sentences import prepare_document
from rrlir.tagging import build_tagger
from rrlir.tagging.supervised.crf import LinearChainCRF
from rrlir.tagging.supervised.model import RoleTagger, decode_documents, load_encoder
from rrlir.tagging.supervised.train import SupervisedTagger, load_tagger, train_tagger
from rrlir.types import Document

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _tiny_cfg(tmp_path: Path, **kw) -> SupervisedTaggerCfg:
    base = dict(tiny_random_encoder=True, hidden=32, context="bilstm", epochs=1, lr=1e-3, head_lr=1e-3,
                device="cpu", checkpoint=str(tmp_path / "tagger.pt"))
    base.update(kw)
    return SupervisedTaggerCfg(**base)


def _toy_docs(n: int) -> list[Document]:
    docs = sorted(build_toy().corpus.values(), key=lambda d: d.doc_id)[:n]
    for doc in docs:
        prepare_document(doc)
    return docs


# -- CRF ------------------------------------------------------------------------

def _path_score(crf: LinearChainCRF, em: torch.Tensor, path: tuple[int, ...]) -> torch.Tensor:
    score = crf.start_transitions[path[0]] + em[0, path[0]]
    for t in range(1, len(path)):
        score = score + crf.transitions[path[t - 1], path[t]] + em[t, path[t]]
    return score + crf.end_transitions[path[-1]]


def test_crf_log_partition_matches_brute_force() -> None:
    torch.manual_seed(0)
    crf = LinearChainCRF(3)
    em = torch.randn(1, 4, 3)
    scores = torch.stack([_path_score(crf, em[0], p) for p in itertools.product(range(3), repeat=4)])
    expected = torch.logsumexp(scores, dim=0)
    got = crf._log_partition(em, torch.ones(1, 4, dtype=torch.bool))[0]
    assert torch.allclose(got, expected, atol=1e-5)


def test_crf_viterbi_matches_brute_force_argmax() -> None:
    torch.manual_seed(1)
    crf = LinearChainCRF(3)
    em = torch.randn(1, 4, 3)
    paths = list(itertools.product(range(3), repeat=4))
    best = max(paths, key=lambda p: _path_score(crf, em[0], p).item())
    assert crf.decode(em)[0] == list(best)


def test_crf_nll_is_nonnegative_and_matches_brute_force() -> None:
    torch.manual_seed(2)
    crf = LinearChainCRF(3)
    em = torch.randn(1, 4, 3)
    tags = torch.tensor([[2, 0, 0, 1]])
    scores = torch.stack([_path_score(crf, em[0], p) for p in itertools.product(range(3), repeat=4)])
    expected = torch.logsumexp(scores, 0) - _path_score(crf, em[0], (2, 0, 0, 1))
    nll = crf.neg_log_likelihood(em, tags)
    assert nll.shape == (1,)
    assert torch.allclose(nll[0], expected, atol=1e-5)
    assert nll.item() >= 0


def test_crf_padding_does_not_change_nll_or_decoding() -> None:
    torch.manual_seed(3)
    crf = LinearChainCRF(3)
    em = torch.randn(2, 4, 3)
    tags = torch.tensor([[0, 1, 2, 1], [2, 2, 0, 0]])
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    nll = crf.neg_log_likelihood(em, tags, mask)
    short_nll = crf.neg_log_likelihood(em[1:2, :2], tags[1:2, :2])
    assert torch.allclose(nll[1], short_nll[0], atol=1e-5)
    long_nll = crf.neg_log_likelihood(em[0:1], tags[0:1])
    assert torch.allclose(nll[0], long_nll[0], atol=1e-5)
    decoded = crf.decode(em, mask)
    assert len(decoded[1]) == 2
    assert decoded[1] == crf.decode(em[1:2, :2])[0]
    assert decoded[0] == crf.decode(em[0:1])[0]


def test_crf_rejects_right_padded_or_empty_masks() -> None:
    crf = LinearChainCRF(3)
    em = torch.randn(1, 3, 3)
    with pytest.raises(ValueError):
        crf.decode(em, torch.tensor([[True, False, True]]))
    with pytest.raises(ValueError):
        crf.decode(em, torch.tensor([[False, False, False]]))


# -- model ----------------------------------------------------------------------

@pytest.mark.parametrize("context", ["bilstm", "transformer"])
def test_model_forward_shapes(tmp_path: Path, context: str) -> None:
    cfg = _tiny_cfg(tmp_path, context=context)
    labels = list(DEFAULT_LABELS)
    tokenizer, encoder = load_encoder(cfg, sentences=["The court held that the appeal fails .", "Facts follow ."])
    model = RoleTagger(encoder, labels, cfg)
    vecs = model.encode_sentences(["The court held that the appeal fails .", "Facts follow .", "Ok ."], tokenizer, 32)
    assert vecs.shape == (3, encoder.config.hidden_size)
    batch = torch.randn(2, 5, encoder.config.hidden_size)
    mask = torch.tensor([[True] * 5, [True, True, True, False, False]])
    emissions = model.emissions(batch, mask)
    assert emissions.shape == (2, 5, len(labels))
    assert len(model.crf.decode(emissions, mask)[1]) == 3


# -- training, checkpoints, tagger ------------------------------------------------

def test_overfit_two_documents(tmp_path: Path) -> None:
    labels = list(DEFAULT_LABELS)
    docs = _toy_docs(2)
    cfg = _tiny_cfg(tmp_path, epochs=60, lr=1e-3, head_lr=1e-3)
    train_tagger(docs, [], labels, cfg, seed=13)
    loaded = load_tagger(cfg.checkpoint)
    preds = decode_documents(loaded.model, loaded.tokenizer, [d.sentences for d in docs], cfg.max_sentence_tokens)
    score = rrl_scores([d.gold_roles for d in docs], preds, labels)["macro_f1"]
    assert score >= 0.9, score


def test_save_load_round_trip_and_label_mismatch(tmp_path: Path) -> None:
    labels = list(DEFAULT_LABELS)
    docs = _toy_docs(2)
    cfg = _tiny_cfg(tmp_path, epochs=2)
    path = train_tagger(docs, docs[:1], labels, cfg, seed=7)
    assert (path.parent / (path.stem + "_tokenizer")).is_dir()

    tagger = SupervisedTagger(labels, cfg)
    direct = decode_documents(tagger.loaded.model, tagger.loaded.tokenizer,
                              [d.sentences for d in docs], cfg.max_sentence_tokens)
    assert [tagger.tag(d) for d in docs] == direct
    assert all(len(tagger.tag(d)) == len(d.sentences) for d in docs)

    other = labels[:-1]
    with pytest.raises(ValueError, match="retrain"):
        SupervisedTagger(other, cfg)


def test_missing_checkpoint_points_to_train_command(tmp_path: Path) -> None:
    cfg = SupervisedTaggerCfg(checkpoint=str(tmp_path / "absent.pt"), device="cpu")
    with pytest.raises(FileNotFoundError, match="train-tagger"):
        SupervisedTagger(list(DEFAULT_LABELS), cfg)


def test_build_tagger_supervised_trains_missing_tiny_checkpoint(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "toy_suptag_ours1.yaml", {
        "output_dir": str(tmp_path / "out"),
        "tagger": {"supervised": {"checkpoint": str(tmp_path / "auto.pt"), "epochs": 1}},
    })
    tagger = build_tagger(cfg)
    assert isinstance(tagger, SupervisedTagger)
    assert (tmp_path / "auto.pt").exists()


# -- end to end -------------------------------------------------------------------

def test_run_all_on_suptag_toy_config(tmp_path: Path) -> None:
    c = tmp_path / "cache"
    overrides = {
        "output_dir": str(tmp_path / "out"),
        "results_dir": str(tmp_path / "res"),
        "embedding": {"cache_dir": str(c / "emb")},
        "tagger": {"cache_dir": str(c / "tags"),
                   "supervised": {"checkpoint": str(tmp_path / "models" / "toy_rr_tagger.pt")}},
    }
    cfg: Config = load_config(CONFIG_DIR / "toy_suptag_ours1.yaml", overrides)
    metrics = run_all(cfg)
    assert (tmp_path / "out" / "tags.json").exists()
    assert (tmp_path / "out" / "rrl.json").exists()
    tags = json.loads((tmp_path / "out" / "tags.json").read_text())
    assert all(set(v) <= set(cfg.labels) for v in tags.values())
    assert 0.0 <= metrics["means"]["map"] <= 1.0
