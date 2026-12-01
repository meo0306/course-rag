"""离线知识点抽取、评分与资产投影流水线。"""

from courserag.knowledge_points.normalize import consolidate_candidates
from courserag.knowledge_points.scoring import KnowledgePointScorer, ScoringProfile
from courserag.knowledge_points.windows import SectionSource, SectionWindowBuilder

__all__ = [
    "KnowledgePointScorer",
    "ScoringProfile",
    "SectionSource",
    "SectionWindowBuilder",
    "consolidate_candidates",
]
