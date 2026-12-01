"""Embedding 适配及固定索引版本的 Dense 检索；本地模型身份通过文件摘要绑定。"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import httpx

from courserag.retrieval.models import RetrievalCandidate, RetrievalFilter
from courserag.retrieval.ports import EmbeddingPort


class DenseCollection(Protocol):
    def query(self, **kwargs: object) -> Mapping[str, object]:
        """向底层向量集合查询邻近结果，返回 ID、元数据与距离的批次结构。"""
        ...

    def upsert(self, **kwargs: object) -> object:
        """向底层向量集合批量写入或更新 Chunk 身份、向量及元数据。"""
        ...


class EmbeddingMatrix(Protocol):
    def tolist(self) -> list[list[float]]:
        """把模型矩阵转换为普通二维列表，隔离张量或数组实现细节。"""
        ...


class SentenceTransformerModel(Protocol):
    max_seq_length: int

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
        prompt_name: str | None = None,
    ) -> EmbeddingMatrix:
        """按给定 prompt、归一化与批量设置编码文本，返回可转换为列表的向量矩阵。"""
        ...


class SentenceTransformerFactory(Protocol):
    def __call__(
        self,
        model_name_or_path: str,
        *,
        device: str,
        model_kwargs: Mapping[str, object],
        local_files_only: bool,
    ) -> SentenceTransformerModel:
        """从指定路径和设备创建本地模型，显式传入精度参数及仅本地文件开关。"""
        ...


class OpenAICompatibleEmbeddingAdapter:
    def __init__(
        self, *, endpoint: str, api_key: str, model: str, timeout_seconds: float = 30.0
    ) -> None:
        """校验远程 Embedding 端点、密钥与模型配置，并固定请求超时。"""
        if not endpoint or not api_key or not model:
            raise ValueError("Embedding endpoint, API key, and model are required")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    @property
    def identity(self) -> str:
        """由端点和模型名生成稳定身份，不把密钥纳入身份摘要。"""
        return hashlib.sha256(f"{self.endpoint}|{self.model}".encode()).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码正文，返回与输入顺序对应的向量列表。"""
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        """把单条查询转换为向量，复用远程批量编码协议。"""
        return self._embed([text])[0]

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        """调用 Embedding HTTP 接口，校验返回条数并按响应 index 恢复输入顺序。"""
        response = httpx.post(
            f"{self.endpoint}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "input": list(texts),
                "encoding_format": "float",
            },
            timeout=self.timeout_seconds,
        )
        if response.is_error:
            raise RuntimeError(
                f"Embedding Provider HTTP {response.status_code}: "
                f"{_provider_error_message(response)}"
            )
        data = response.json().get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError("Embedding Provider returned an invalid result count")
        ordered = sorted(data, key=lambda item: int(item["index"]))
        return [[float(value) for value in item["embedding"]] for item in ordered]


class LocalSentenceTransformerEmbeddingAdapter:
    """只加载摘要匹配的本地模型；正文与查询使用不同 prompt 设置，均输出归一化向量。"""

    def __init__(
        self,
        *,
        model_path: str | Path,
        model_name: str,
        model_bundle_sha256: str,
        weights_sha256: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_length: int = 2048,
        batch_size: int = 8,
        query_prompt_name: str = "query",
    ) -> None:
        """核对本地模型包及权重摘要，验证设备/精度后以仅本地模式加载模型。"""
        path = Path(model_path).resolve()
        weights_path = path / "model.safetensors"
        if not path.is_dir() or not weights_path.is_file():
            raise ValueError("Local Embedding model path is incomplete")
        if len(model_bundle_sha256) != 64 or len(weights_sha256) != 64:
            raise ValueError("Local Embedding model Hashes must be SHA-256 values")
        actual_bundle_sha256, file_sha256 = _model_bundle_identity(path)
        if actual_bundle_sha256 != model_bundle_sha256:
            raise ValueError(
                "Local Embedding model bundle SHA-256 does not match the frozen Profile"
            )
        actual_weights_sha256 = file_sha256.get("model.safetensors")
        if actual_weights_sha256 != weights_sha256:
            raise ValueError("Local Embedding weights SHA-256 does not match the frozen Profile")
        if dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("Unsupported local Embedding dtype")
        try:
            sentence_transformers = importlib.import_module("sentence_transformers")
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise RuntimeError(
                "Local Embedding dependencies are missing; sync local-embedding-cu126"
            ) from exc
        if device == "cuda" and not bool(torch.cuda.is_available()):
            raise RuntimeError("Local Embedding requested CUDA but no CUDA device is available")
        torch_dtype = getattr(torch, dtype)
        factory = cast(
            SentenceTransformerFactory,
            getattr(sentence_transformers, "SentenceTransformer"),
        )
        self._model = factory(
            str(path),
            device=device,
            model_kwargs={"torch_dtype": torch_dtype, "attn_implementation": "sdpa"},
            local_files_only=True,
        )
        self._model.max_seq_length = max_length
        self.model_path = path
        self.model_name = model_name
        self.model_bundle_sha256 = model_bundle_sha256
        self.weights_sha256 = weights_sha256
        self.device = device
        self.dtype = dtype
        self.max_length = max_length
        self.batch_size = batch_size
        self.query_prompt_name = query_prompt_name

    @property
    def identity(self) -> str:
        """将模型文件身份、设备、精度、长度及 prompt 等运行设置绑定为配置摘要。"""
        payload = "|".join(
            (
                self.model_name,
                self.model_bundle_sha256,
                self.weights_sha256,
                self.device,
                self.dtype,
                str(self.max_length),
                str(self.batch_size),
                self.query_prompt_name,
                "sdpa",
            )
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """不使用查询专用 prompt 编码正文，供索引构建使用。"""
        return self._encode(texts, prompt_name=None)

    def embed_query(self, text: str) -> list[float]:
        """使用查询专用 prompt 编码问题，保持模型要求的检索输入约定。"""
        return self._encode([text], prompt_name=self.query_prompt_name)[0]

    def _encode(self, texts: Sequence[str], *, prompt_name: str | None) -> list[list[float]]:
        """按批次生成归一化本地向量，验证结果条数并转换为普通浮点列表。"""
        if not texts:
            return []
        matrix = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            prompt_name=prompt_name,
        )
        rows = matrix.tolist()
        if len(rows) != len(texts):
            raise ValueError("Local Embedding result count differs from input count")
        return [[float(value) for value in row] for row in rows]


def _sha256_file(path: Path) -> str:
    """分块计算模型文件摘要，避免一次性将大型权重读入内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _model_bundle_identity(root: Path) -> tuple[str, dict[str, str]]:
    """按相对路径忽略大小写排序，计算全部模型文件的路径、大小与摘要，拒绝符号链接。"""
    files = [path for path in root.rglob("*") if path.is_file()]
    if any(path.is_symlink() for path in files):
        raise ValueError("Local Embedding model bundle must not contain symbolic links")
    files.sort(key=lambda path: path.relative_to(root).as_posix().casefold())
    entries: list[str] = []
    file_sha256: dict[str, str] = {}
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest = _sha256_file(path)
        file_sha256[relative] = digest
        entries.append(f"{relative}\0{path.stat().st_size}\0{digest}\n")
    bundle_sha256 = hashlib.sha256("".join(entries).encode()).hexdigest()
    return bundle_sha256, file_sha256


def _provider_error_message(response: httpx.Response) -> str:
    """从远程 JSON 错误信封提取 message，结构不符时返回通用错误文本。"""
    try:
        body = response.json()
    except ValueError:
        return "request failed without a structured error"
    if not isinstance(body, Mapping):
        return "request failed without a structured error"
    errors = body.get("errors")
    if isinstance(errors, Mapping) and isinstance(errors.get("message"), str):
        return str(errors["message"])
    error = body.get("error")
    if isinstance(error, Mapping) and isinstance(error.get("message"), str):
        return str(error["message"])
    return "request failed without a structured error"


class VersionedChromaDenseRetriever:
    def __init__(
        self,
        *,
        index_version_id: str,
        collection: DenseCollection,
        embedder: EmbeddingPort,
    ) -> None:
        """绑定明确的索引版本、向量集合和 Embedding 实现，供版本化写入与查询使用。"""
        self.index_version_id = index_version_id
        self.collection = collection
        self.embedder = embedder

    @staticmethod
    def collection_name(course_id: str, index_version_id: str) -> str:
        """由课程与索引版本生成稳定集合名，隔离不同课程及版本的数据。"""
        digest = hashlib.sha256(f"{course_id}|{index_version_id}".encode()).hexdigest()[:20]
        return f"courserag_{digest}"

    def index(
        self,
        *,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        metadata: Sequence[Mapping[str, object]],
        batch_size: int = 64,
    ) -> None:
        """核对 ID、正文和元数据条数相等后，分批编码并 upsert 到当前向量集合。"""
        if not (len(chunk_ids) == len(texts) == len(metadata)):
            raise ValueError("Dense index inputs must have matching lengths")
        for start in range(0, len(texts), batch_size):
            stop = start + batch_size
            self.collection.upsert(
                ids=list(chunk_ids[start:stop]),
                embeddings=self.embedder.embed_documents(texts[start:stop]),
                metadatas=list(metadata[start:stop]),
            )

    def search(
        self, query: str, *, filters: RetrievalFilter, top_k: int
    ) -> list[RetrievalCandidate]:
        """拒绝版本不匹配的查询，先按版本召回邻近项，再转换分数并执行剩余元数据过滤。"""
        if filters.index_version_id != self.index_version_id:
            raise ValueError("Dense query index version differs from loaded index")
        where: dict[str, object] = {"index_version_id": self.index_version_id}
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=top_k,
            where=where,
            include=["metadatas", "distances"],
        )
        ids = _first_list(result, "ids")
        metadatas = _first_list(result, "metadatas")
        distances = _first_list(result, "distances")
        output: list[RetrievalCandidate] = []
        for position, chunk_id in enumerate(ids):
            metadata = metadatas[position] if position < len(metadatas) else {}
            if not isinstance(metadata, Mapping):
                metadata = {}
            candidate = RetrievalCandidate(
                chunk_id=str(chunk_id),
                document_id=_optional_string(metadata.get("document_id")),
                document_version_id=str(metadata.get("document_version_id", "")),
                section_id=_optional_string(metadata.get("section_id")),
                source_tier=str(metadata.get("source_tier", "primary_source")),
                knowledge_point_ids=_string_tuple(metadata.get("knowledge_point_ids")),
                # 采用 1 - distance 的分数约定；其量纲依赖底层 collection 的距离度量，不能跨度量比较。
                dense_score=1.0 - _float_value(distances[position]),
            )
            if _matches(candidate, filters):
                output.append(candidate)
        return output


def _first_list(result: Mapping[str, object], key: str) -> list[object]:
    """从向量查询的嵌套批次返回值提取第一批条目，结构不符时返回空列表。"""
    value = result.get(key)
    if not isinstance(value, list) or not value or not isinstance(value[0], list):
        return []
    return value[0]


def _optional_string(value: object) -> str | None:
    """将非空值转换为字符串，保留 None 表示元数据缺失。"""
    return None if value is None else str(value)


def _string_tuple(value: object) -> tuple[str, ...]:
    """将列表元数据转换为字符串元组，非列表输入按空集合处理。"""
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value)


def _float_value(value: object) -> float:
    """要求距离为整数或浮点数后转换为 float，非数值输入报错。"""
    if not isinstance(value, int | float):
        raise ValueError("Dense Provider returned a non-numeric distance")
    return float(value)


def _matches(candidate: RetrievalCandidate, filters: RetrievalFilter) -> bool:
    """核对文档、版本、章节、来源层级及知识点交集，决定候选是否通过后置过滤。"""
    if (
        filters.document_version_ids
        and candidate.document_version_id not in filters.document_version_ids
    ):
        return False
    if filters.document_ids and candidate.document_id not in filters.document_ids:
        return False
    if filters.section_ids and candidate.section_id not in filters.section_ids:
        return False
    if filters.source_tiers and candidate.source_tier not in filters.source_tiers:
        return False
    return not filters.knowledge_point_ids or bool(
        set(filters.knowledge_point_ids) & set(candidate.knowledge_point_ids)
    )
