"""按章节规划不可变文档版本之间的增量处理。"""

from courserag.incremental.planner import (
    ArtifactKind,
    ChangeKind,
    ImpactAction,
    IncrementalBuildPlan,
    IncrementalProfileChange,
    SectionImpact,
    SectionSnapshot,
    build_incremental_plan,
)

__all__ = [
    "ArtifactKind",
    "ChangeKind",
    "ImpactAction",
    "IncrementalBuildPlan",
    "IncrementalProfileChange",
    "SectionImpact",
    "SectionSnapshot",
    "build_incremental_plan",
]
