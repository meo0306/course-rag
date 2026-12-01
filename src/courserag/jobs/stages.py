"""构建阶段的指纹、恢复与缓存复用；Runner 统一保存持久化产物。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Protocol

from courserag.jobs.artifacts import FileArtifactStore, StoredArtifact
from courserag.persistence.base import utc_now
from courserag.persistence.models import ArtifactRecord, BuildStageRunRecord
from courserag.persistence.repositories import CourseRAGRepository


def canonical_json_bytes(value: object) -> bytes:
    """以固定键序、紧凑分隔符和 UTF-8 输出 JSON，作为指纹及产物的确定性字节表示。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha256_json(value: object) -> str:
    """计算业务值的确定性 JSON 摘要，供阶段指纹和配置身份使用。"""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True)
class StageContext:
    build_job_id: str
    knowledge_base_id: str
    input_hashes: tuple[str, ...]
    input_identities: tuple[str, ...]
    config: dict[str, object]
    provider_metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class StageOutput:
    content: bytes
    media_type: str = "application/json"
    counts: dict[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


class BuildStage(Protocol):
    """构建阶段协议：返回产物字节，由 Runner 负责持久化保存。

    阶段可以读取输入、调用 Provider 或使用临时渲染文件；业务记录与最终产物的
    持久化由协调层和 Runner 负责，便于至少一次执行后的恢复与复用。
    """

    @property
    def name(self) -> str:
        """声明用于阶段记录、恢复和指纹计算的稳定阶段名称。"""
        ...

    @property
    def version(self) -> str:
        """声明阶段实现版本；输出语义变化时应更新，以使旧缓存失效。"""
        ...

    def execute(self, context: StageContext) -> StageOutput:
        """根据已核验的输入上下文计算产物字节及统计信息，交由 Runner 保存。"""
        ...


def stage_fingerprint(stage: BuildStage, context: StageContext) -> str:
    """计算知识库作用域内的阶段缓存键。

    输入身份与内容摘要按位置配对；版本、配置或 Provider 元数据变化都会使缓存失效。
    不包含任务 ID，因此不同任务可以复用相同语义输入的已校验产物。
    """
    if not context.knowledge_base_id:
        raise ValueError("Stage cache scope requires a knowledge base ID")
    if len(context.input_hashes) != len(context.input_identities):
        raise ValueError("Stage input hashes and identities must have equal cardinality")
    provider_metadata = _validated_provider_metadata(context.provider_metadata)
    return sha256_json(
        {
            "stage_name": stage.name,
            "stage_version": stage.version,
            "knowledge_base_id": context.knowledge_base_id,
            "inputs": [
                {"identity": identity, "sha256": digest}
                for identity, digest in zip(
                    context.input_identities, context.input_hashes, strict=True
                )
            ],
            "config": context.config,
            "provider": provider_metadata,
        }
    )


# 只允许可审计的模型身份与用量信息，避免把密钥等敏感配置带入缓存键和记录。
_ALLOWED_PROVIDER_METADATA_KEYS = {
    "provider",
    "model",
    "model_version",
    "prompt_hash",
    "usage",
}


def _validated_provider_metadata(metadata: dict[str, object]) -> dict[str, object]:
    """拒绝白名单外字段和非数值用量，返回可进入指纹与审计记录的元数据副本。"""
    unexpected = sorted(set(metadata) - _ALLOWED_PROVIDER_METADATA_KEYS)
    if unexpected:
        raise ValueError(f"Unsupported provider metadata keys: {', '.join(unexpected)}")
    usage = metadata.get("usage")
    if usage is not None and (
        not isinstance(usage, dict)
        or any(not isinstance(value, (int, float)) for value in usage.values())
    ):
        raise ValueError("Provider usage metadata must contain numeric counters")
    return dict(metadata)


class BuildStageRunner:
    def __init__(self, repository: CourseRAGRepository, artifact_store: FileArtifactStore) -> None:
        """绑定运行记录仓库和产物存储，统一管理阶段执行结果与可校验缓存。"""
        self.repository = repository
        self.artifact_store = artifact_store

    def run(
        self, stage: BuildStage, context: StageContext, *, force: bool = False
    ) -> BuildStageRunRecord:
        """恢复已有结果，或创建新 attempt 执行阶段；这里只 flush，由外层决定事务提交。"""
        fingerprint = stage_fingerprint(stage, context)
        config_hash = sha256_json(context.config)
        provider_metadata = _validated_provider_metadata(context.provider_metadata)
        # 先恢复本任务的完成记录；数据库命中后仍需验证文件存在且摘要一致。
        if not force:
            reusable = self.repository.find_reusable_job_stage(
                context.build_job_id, stage.name, fingerprint
            )
            if reusable is not None and reusable.artifact_id is not None:
                artifact = self.repository.get_artifact(reusable.artifact_id)
                if artifact is not None and self.artifact_store.verify(
                    artifact.uri, artifact.sha256
                ):
                    return reusable

        # 调用方应已取得任务执行权；此处关闭接管前遗留的 running attempt，不负责租约仲裁。
        recovered_at = utc_now()
        for stale in self.repository.list_running_stage_attempts(context.build_job_id, stage.name):
            stale.status = "failed"
            stale.error_code = "STALE_STAGE_RECOVERED"
            stale.error_message = "Previous running attempt was recovered after lease takeover"
            stale.completed_at = recovered_at
        self.repository.flush()

        attempt = self.repository.next_stage_attempt(context.build_job_id, stage.name)
        # 跨任务缓存命中也创建当前任务的 attempt，保留本次构建的审计链。
        cached = None if force else self.repository.find_cached_stage(fingerprint)
        if cached is not None and cached.artifact_id is not None:
            artifact = self.repository.get_artifact(cached.artifact_id)
            if artifact is not None and self.artifact_store.verify(artifact.uri, artifact.sha256):
                run = BuildStageRunRecord(
                    build_job_id=context.build_job_id,
                    stage_name=stage.name,
                    stage_version=stage.version,
                    fingerprint=fingerprint,
                    attempt_number=attempt,
                    status="cached",
                    cache_hit=True,
                    artifact_id=artifact.id,
                    input_hashes_json=list(context.input_hashes),
                    config_hash=config_hash,
                    provider_metadata_json=provider_metadata,
                    counts_json=cached.counts_json,
                    warnings_json=cached.warnings_json,
                    started_at=utc_now(),
                    completed_at=utc_now(),
                )
                self.repository.add(run)
                self.repository.flush()
                return run

        run = BuildStageRunRecord(
            build_job_id=context.build_job_id,
            stage_name=stage.name,
            stage_version=stage.version,
            fingerprint=fingerprint,
            attempt_number=attempt,
            status="running",
            cache_hit=False,
            input_hashes_json=list(context.input_hashes),
            config_hash=config_hash,
            provider_metadata_json=provider_metadata,
            started_at=utc_now(),
        )
        self.repository.add(run)
        self.repository.flush()
        try:
            output = stage.execute(context)
            stored = self.artifact_store.put(output.content, media_type=output.media_type)
            artifact = self._record_artifact(stored)
            run.artifact_id = artifact.id
            run.counts_json = output.counts
            run.warnings_json = list(output.warnings)
            run.status = "succeeded"
            run.completed_at = utc_now()
            self.repository.flush()
            return run
        except Exception as exc:
            run.status = "failed"
            run.error_code = type(exc).__name__
            run.error_message = "Stage execution failed; inspect protected service logs"
            run.completed_at = utc_now()
            self.repository.flush()
            raise

    def _record_artifact(self, stored: StoredArtifact) -> ArtifactRecord:
        """将已落盘产物登记为可用记录，并按内容身份复用已有数据库记录。"""
        artifact = ArtifactRecord(
            uri=stored.uri,
            sha256=stored.sha256,
            size_bytes=stored.size_bytes,
            media_type=stored.media_type,
            status="available",
            last_verified_at=utc_now(),
        )
        return self.repository.get_or_create_artifact(artifact)
