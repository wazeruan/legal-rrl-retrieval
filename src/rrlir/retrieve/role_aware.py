"""Role-aware retrieval (Ours-1 / Ours-2).

For each rhetorical role r, the per-role similarity of a (query, document) pair is the
maximum cosine between a query vector and the document's role-r segments. The score is
the weighted sum over roles.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np

from rrlir.embed.base import Embedder
from rrlir.index.store import SegmentIndex
from rrlir.retrieve.base import Retriever, top_k_run
from rrlir.segment import segment_document
from rrlir.types import Document, Run

MissingRole = Literal["zero", "renormalize"]
QueryMode = Literal["whole", "roles", "role_matched"]


def role_aware_scores(
    feature_matrix: np.ndarray,
    presence_mask: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    missing_role: MissingRole = "zero",
) -> np.ndarray:
    """Score each document from its per-role similarity features.

    ``feature_matrix`` (D, R) holds the per-role max similarity (0 where absent) and
    ``presence_mask`` (D, R) says whether the document has any segment of role r.

    * ``zero``: s = sum_r w_r * f_r, where absent roles contribute 0.
    * ``renormalize``: s = sum_r w_r * f_r / sum_{r present} w_r, and 0 when no weighted role is present.
    """
    if missing_role not in ("zero", "renormalize"):
        raise ValueError(f"unknown missing_role: {missing_role}")
    feats = np.asarray(feature_matrix, dtype=np.float64)
    present = np.asarray(presence_mask, dtype=bool)
    w = np.asarray(weights, dtype=np.float64)
    total = (np.where(present, feats, 0.0) * w).sum(axis=1)
    if missing_role == "zero":
        return total
    denom = (present * w).sum(axis=1)
    out = np.zeros_like(total)
    nonzero = denom > 0
    out[nonzero] = total[nonzero] / denom[nonzero]
    return out


class RoleAwareRetriever(Retriever):
    """Scores documents with per-role max-similarity over a role-aware segment index.

    Parameters
    ----------
    index: role-aware segments (built with the same ``drop_roles`` and ``chunk_tokens``).
    labels: role order for feature columns.
    weights: role -> weight; roles not listed get weight 0.
    query_mode: ``whole`` (one vector for the query text), ``roles`` (mean of the query's
        ``query_roles`` segments, falling back to whole text), or ``role_matched`` (per role,
        max over query role-r segments x document role-r segments).
    """

    def __init__(
        self,
        index: SegmentIndex,
        embedder: Embedder,
        labels: Sequence[str],
        weights: dict[str, float],
        *,
        missing_role: MissingRole = "zero",
        query_mode: QueryMode = "roles",
        query_roles: Iterable[str] = ("FAC", "ISSUE"),
        drop_roles: Iterable[str] = (),
        chunk_tokens: int = 256,
    ):
        self.index = index
        self.embedder = embedder
        self.labels = list(labels)
        self.weights = dict(weights)
        self.missing_role = missing_role
        self.query_mode = query_mode
        self.query_roles = set(query_roles)
        self.drop_roles = list(drop_roles)
        self.chunk_tokens = chunk_tokens
        self._role_pos = {r: i for i, r in enumerate(self.labels)}
        self._docs = index.doc_ids
        self._row_doc = index.row_doc_positions
        try:
            self._row_role = np.array([self._role_pos[s.role] for s in index.segments], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"index role {exc} is not in labels") from exc
        self._presence = np.zeros((len(self._docs), len(self.labels)), dtype=bool)
        self._presence[self._row_doc, self._row_role] = True

    @property
    def weight_vector(self) -> np.ndarray:
        return np.array([self.weights.get(r, 0.0) for r in self.labels], dtype=np.float64)

    def role_presence(self) -> dict[str, np.ndarray]:
        """doc_id -> boolean vector over labels: does the document have a segment of each role."""
        return {d: self._presence[i].copy() for i, d in enumerate(self._docs)}

    def role_features(self, queries: dict[str, Document]) -> dict[str, dict[str, np.ndarray]]:
        """qid -> doc_id -> per-role max-similarity vector (0 for absent roles). Own doc excluded."""
        out: dict[str, dict[str, np.ndarray]] = {}
        for qid, query in queries.items():
            matrix = self._feature_matrix(query)
            out[qid] = {d: matrix[i] for i, d in enumerate(self._docs) if d != query.doc_id}
        return out

    def retrieve(self, queries: dict[str, Document], k: int) -> Run:
        run: Run = {}
        weights = self.weight_vector
        for qid, query in queries.items():
            matrix = self._feature_matrix(query)
            scores = role_aware_scores(matrix, self._presence, weights, self.missing_role)
            run[qid] = top_k_run(self._docs, scores, k, exclude=query.doc_id)
        return run

    def _feature_matrix(self, query: Document) -> np.ndarray:
        n_docs, n_roles = self._presence.shape
        feats = np.full((n_docs, n_roles), -np.inf)
        if self.query_mode == "role_matched":
            self._fill_role_matched(query, feats)
        else:
            vec = self._whole_or_roles_vector(query)
            sims = self.index.vectors.astype(np.float64) @ vec
            np.maximum.at(feats, (self._row_doc, self._row_role), sims)
        feats[~np.isfinite(feats)] = 0.0
        return feats

    def _whole_or_roles_vector(self, query: Document) -> np.ndarray:
        if self.query_mode == "roles":
            segs = [s for s in self._query_segments(query) if s.role in self.query_roles]
            if segs:
                vecs = self.embedder.encode([s.text for s in segs], kind="query").astype(np.float64)
                mean = vecs.mean(axis=0)
                norm = np.linalg.norm(mean)
                if norm > 0:
                    return mean / norm
        return self.embedder.encode([query.text], kind="query")[0].astype(np.float64)

    def _fill_role_matched(self, query: Document, feats: np.ndarray) -> None:
        segs = self._query_segments(query)
        by_role = self.index.by_role
        for role, rows in by_role.items():
            q_texts = [s.text for s in segs if s.role == role]
            if not q_texts:
                continue
            q_vecs = self.embedder.encode(q_texts, kind="query").astype(np.float64)
            sims = (q_vecs @ self.index.vectors[rows].astype(np.float64).T).max(axis=0)
            col = self._role_pos[role]
            np.maximum.at(feats, (self._row_doc[rows], np.full(len(rows), col)), sims)

    def _query_segments(self, query: Document):
        if query.sentences is None or query.roles is None:
            raise ValueError(f"query {query.doc_id} needs sentences and roles (run the tag stage first)")
        return segment_document(query.doc_id, query.sentences, query.roles, self.chunk_tokens,
                                drop_roles=self.drop_roles)
