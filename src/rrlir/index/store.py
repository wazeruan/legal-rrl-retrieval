"""Vector index over segments (or whole documents), with numpy persistence."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from rrlir.types import Segment


@dataclass
class SegmentIndex:
    """One row per segment: ``vectors[i]`` embeds ``segments[i]``. Rows are L2-normalised."""

    vectors: np.ndarray
    segments: list[Segment]

    def __post_init__(self) -> None:
        self.vectors = np.asarray(self.vectors, dtype=np.float32)
        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.segments):
            raise ValueError(f"vectors {self.vectors.shape} do not match {len(self.segments)} segments")

    @cached_property
    def doc_ids(self) -> list[str]:
        """Sorted unique document ids that have at least one row."""
        return sorted({s.doc_id for s in self.segments})

    @cached_property
    def row_doc_positions(self) -> np.ndarray:
        """For each row, its position in ``doc_ids``."""
        pos = {d: i for i, d in enumerate(self.doc_ids)}
        return np.array([pos[s.doc_id] for s in self.segments], dtype=np.int64)

    @cached_property
    def by_role(self) -> dict[str, np.ndarray]:
        """Role -> integer array of the row indices carrying that role."""
        rows: dict[str, list[int]] = {}
        for i, seg in enumerate(self.segments):
            rows.setdefault(seg.role, []).append(i)
        return {role: np.array(idx, dtype=np.int64) for role, idx in rows.items()}

    def max_per_doc(self, sims: np.ndarray) -> np.ndarray:
        """Maximum of per-row similarities for each document, aligned with ``doc_ids``."""
        out = np.full(len(self.doc_ids), -np.inf)
        np.maximum.at(out, self.row_doc_positions, np.asarray(sims, dtype=np.float64))
        return out

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        with open(path / "segments.jsonl", "w", encoding="utf-8") as f:
            for seg in self.segments:
                f.write(json.dumps(asdict(seg), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> "SegmentIndex":
        path = Path(directory)
        vectors = np.load(path / "vectors.npy")
        with open(path / "segments.jsonl", encoding="utf-8") as f:
            segments = [Segment(**json.loads(line)) for line in f if line.strip()]
        return cls(vectors=vectors, segments=segments)
