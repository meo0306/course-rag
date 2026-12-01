"""内容寻址的本地文件产物存储；对外使用摘要 URI 隐藏宿主机路径。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class StoredArtifact:
    uri: str
    sha256: str
    size_bytes: int
    media_type: str


class ArtifactIntegrityError(RuntimeError):
    pass


class FileArtifactStore:
    """按 SHA-256 保存不可变字节；重复写入同一内容可复用已有文件。"""

    URI_PREFIX = "artifact://sha256/"

    def __init__(self, root: Path) -> None:
        """解析产物根目录为绝对路径，后续文件均由摘要派生到该目录下。"""
        self.root = root.resolve()

    def put(self, content: bytes, *, media_type: str) -> StoredArtifact:
        """先完整落盘临时文件，再原子替换目标；文件写入独立于数据库事务。

        崩溃可能留下尚未登记的内容寻址产物，重放时可按摘要复用，后续由保留期清理兜底。
        """
        digest = hashlib.sha256(content).hexdigest()
        target = self._path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing = target.read_bytes()
            if hashlib.sha256(existing).hexdigest() != digest:
                raise ArtifactIntegrityError(
                    f"Existing artifact is corrupt: {self.URI_PREFIX}{digest}"
                )
        else:
            fd, temporary_name = tempfile.mkstemp(prefix=".p03-", dir=target.parent)
            try:
                with os.fdopen(fd, "wb") as output:
                    output.write(content)
                    output.flush()
                    # 先将字节刷入磁盘，再公开最终路径，降低读到不完整产物的风险。
                    os.fsync(output.fileno())
                os.replace(temporary_name, target)
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)
        return StoredArtifact(
            uri=f"{self.URI_PREFIX}{digest}",
            sha256=digest,
            size_bytes=len(content),
            media_type=media_type,
        )

    def read(self, uri: str, *, expected_sha256: str | None = None) -> bytes:
        """同时核验 URI 中的内容摘要与调用方提供的预期摘要；任一不符均拒绝读取。"""
        digest = self._digest(uri)
        content = self._path(digest).read_bytes()
        actual = hashlib.sha256(content).hexdigest()
        if actual != digest or (expected_sha256 is not None and actual != expected_sha256):
            raise ArtifactIntegrityError(f"Artifact hash mismatch for {uri}")
        return content

    def verify(self, uri: str, expected_sha256: str) -> bool:
        """将文件缺失或摘要损坏转换为 False；非法 URI 等其他错误继续抛出。"""
        try:
            self.read(uri, expected_sha256=expected_sha256)
        except (FileNotFoundError, ArtifactIntegrityError):
            return False
        return True

    def delete(self, uri: str) -> bool:
        """解析并删除指定内容寻址文件，文件原本不存在时返回 False。"""
        path = self._path(self._digest(uri))
        if not path.exists():
            return False
        path.unlink()
        return True

    def list_physical_orphans(
        self, known_uris: set[str], *, older_than: datetime
    ) -> tuple[str, ...]:
        """查找保留期前、路径与摘要结构相符且不在已知 URI 集合内的物理文件。"""
        orphans: list[str] = []
        if not self.root.exists():
            return ()
        for path in self.root.rglob("*"):
            if not path.is_file():
                continue
            digest = path.name
            if len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            ):
                continue
            if path.resolve() != self._path(digest).resolve():
                continue
            uri = f"{self.URI_PREFIX}{digest}"
            modified_at = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            if uri not in known_uris and modified_at < older_than:
                orphans.append(uri)
        return tuple(sorted(orphans))

    def _digest(self, uri: str) -> str:
        """校验产物 URI 前缀与小写 SHA-256 格式，拒绝任意宿主路径或非法摘要。"""
        if not uri.startswith(self.URI_PREFIX):
            raise ValueError("Unsupported artifact URI")
        digest = uri.removeprefix(self.URI_PREFIX)
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("Invalid artifact digest")
        return digest

    def _path(self, digest: str) -> Path:
        """将摘要映射到两层前缀分目录，避免大量产物集中在单一目录。"""
        return self.root / digest[:2] / digest[2:4] / digest
