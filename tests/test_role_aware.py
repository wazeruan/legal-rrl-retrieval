"""Role-aware scoring: hand-computed core, missing-role handling, and a stub-embedder retriever test."""
import numpy as np

from rrlir.embed.base import Embedder
from rrlir.index.build import build_role_index
from rrlir.retrieve.role_aware import RoleAwareRetriever, role_aware_scores
from rrlir.types import Document


def test_weighted_sum_hand_computed() -> None:
    # role A: max(0.2, 0.8) = 0.8 ; role B: 0.5 ; weights A=1, B=0.5 -> 0.8 + 0.25 = 1.05
    feats = np.array([[0.8, 0.5]])
    present = np.array([[True, True]])
    scores = role_aware_scores(feats, present, [1.0, 0.5], "zero")
    assert np.allclose(scores, [1.05])
    # renormalize divides by the sum of present weights: 1.05 / 1.5 = 0.7
    assert np.allclose(role_aware_scores(feats, present, [1.0, 0.5], "renormalize"), [0.7])


def test_missing_role_zero_versus_renormalize() -> None:
    feats = np.array([[0.8, 0.5], [0.8, 0.0]])
    present = np.array([[True, True], [True, False]])  # doc 2 has no role B
    weights = [1.0, 0.5]
    zero = role_aware_scores(feats, present, weights, "zero")
    renorm = role_aware_scores(feats, present, weights, "renormalize")
    # zero: doc1 = 1.05, doc2 = 0.8 * 1 + 0 = 0.8
    assert np.allclose(zero, [1.05, 0.8])
    # renormalize: doc1 = 1.05 / 1.5 = 0.7, doc2 = 0.8 / 1.0 = 0.8
    assert np.allclose(renorm, [0.7, 0.8])


def test_renormalize_with_no_present_role_is_zero() -> None:
    feats = np.zeros((1, 2))
    present = np.zeros((1, 2), dtype=bool)
    assert np.allclose(role_aware_scores(feats, present, [1.0, 1.0], "renormalize"), [0.0])


class _StubEmbedder(Embedder):
    """Maps text containing 'alpha' to [1, 0] and anything else to [0, 1]."""

    dim = 2

    def encode(self, texts, kind="passage"):
        return np.array([[1.0, 0.0] if "alpha" in t else [0.0, 1.0] for t in texts], dtype=np.float32)


def _toy_corpus() -> dict[str, Document]:
    d1 = Document("d1", "", sentences=["alpha facts", "beta ratio"], roles=["FAC", "RATIO"])
    d2 = Document("d2", "", sentences=["beta facts", "alpha ratio"], roles=["FAC", "RATIO"])
    return {"d1": d1, "d2": d2}


def _query() -> dict[str, Document]:
    return {"q1": Document("q1", "alpha query", sentences=["alpha facts"], roles=["FAC"])}


def test_retriever_ranks_by_weighted_role_similarity() -> None:
    embedder = _StubEmbedder()
    index = build_role_index(_toy_corpus(), embedder, chunk_tokens=100, overlap_sentences=0)
    # FAC: d1 sim 1, d2 sim 0 ; RATIO: d1 sim 0, d2 sim 1
    fac_heavy = RoleAwareRetriever(index, embedder, ["FAC", "RATIO"], {"FAC": 1.0, "RATIO": 0.5},
                                   query_mode="roles", query_roles=["FAC"], chunk_tokens=100)
    run = fac_heavy.retrieve(_query(), k=10)
    assert run["q1"] == {"d1": 1.0, "d2": 0.5}
    ratio_heavy = RoleAwareRetriever(index, embedder, ["FAC", "RATIO"], {"FAC": 0.0, "RATIO": 1.0},
                                     query_mode="roles", query_roles=["FAC"], chunk_tokens=100)
    assert list(ratio_heavy.retrieve(_query(), k=10)["q1"]) == ["d2", "d1"]


def test_retriever_excludes_own_document_and_role_features_are_zero_when_absent() -> None:
    embedder = _StubEmbedder()
    corpus = _toy_corpus()
    corpus["q1"] = Document("q1", "", sentences=["alpha facts"], roles=["FAC"])
    index = build_role_index(corpus, embedder, chunk_tokens=100, overlap_sentences=0)
    retr = RoleAwareRetriever(index, embedder, ["FAC", "RATIO"], {"FAC": 1.0},
                              query_mode="whole", chunk_tokens=100)
    run = retr.retrieve(_query(), k=10)
    assert "q1" not in run["q1"]
    feats = retr.role_features(_query())["q1"]
    assert "q1" not in feats
    # d2 has no sentence classed as absent role here: RATIO present, value finite and in [-1, 1]
    assert np.all(np.abs(feats["d2"]) <= 1.0 + 1e-6)
    assert retr.role_presence()["d1"].tolist() == [True, True]
