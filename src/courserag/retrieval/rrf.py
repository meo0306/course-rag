"""按排名融合 Dense 与 Sparse 候选，并保留各路原始分数和名次。"""

from __future__ import annotations

from collections.abc import Sequence

from courserag.retrieval.models import RetrievalCandidate


def reciprocal_rank_fusion(
    dense: Sequence[RetrievalCandidate],
    sparse: Sequence[RetrievalCandidate],
    *,
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int | None = None,
) -> list[RetrievalCandidate]:
    """对每路候选累加 weight / (k + rank)，rank 从 1 开始。

    不同检索器的原始分数量纲不同，因此使用排名融合；同一路重复 Chunk 只计一次，
    但保留它在原列表中的名次。同分时按 Chunk ID 排序，使重放结果确定。
    """
    if k < 1:
        raise ValueError("RRF k must be positive")
    if dense_weight < 0 or sparse_weight < 0 or dense_weight + sparse_weight == 0:
        raise ValueError("RRF weights must be non-negative and not both zero")
    merged: dict[str, RetrievalCandidate] = {}
    scores: dict[str, float] = {}
    for source, weight, score_attr, rank_attr in (
        (dense, dense_weight, "dense_score", "dense_rank"),
        (sparse, sparse_weight, "sparse_score", "sparse_rank"),
    ):
        seen: set[str] = set()
        for rank, item in enumerate(source, start=1):
            if item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            current = merged.setdefault(item.chunk_id, item.clone())
            setattr(current, score_attr, getattr(item, score_attr))
            setattr(current, rank_attr, rank)
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + weight / (k + rank)
    ordered = sorted(merged.values(), key=lambda item: (-scores[item.chunk_id], item.chunk_id))
    for rank, item in enumerate(ordered, start=1):
        item.fusion_score = scores[item.chunk_id]
        item.fusion_rank = rank
    return ordered if top_k is None else ordered[:top_k]
