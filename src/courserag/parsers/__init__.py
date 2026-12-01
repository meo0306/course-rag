"""结构化 PDF/DOCX 解析及来源定位。"""

from courserag.parsers.artifact_bundle import (
    ParsedArtifactBundle,
    build_parsed_artifact_bundle,
    read_bundle_json,
)

__all__ = ["ParsedArtifactBundle", "build_parsed_artifact_bundle", "read_bundle_json"]
