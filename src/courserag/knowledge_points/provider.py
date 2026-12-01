"""分窗口调用知识点抽取 Provider，校验引用并记录缓存、重试及运行结果。"""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

from courserag.domain.knowledge_point import (
    KnowledgePointCandidate,
    ProviderUsage,
    SectionWindow,
    WindowExtractionResult,
    canonical_json_bytes,
    sha256_bytes,
)


class KnowledgePointProviderError(RuntimeError):
    """用于受控错误码的基础异常；调用方应避免把凭据或原始响应体写入消息。"""


class KnowledgePointProviderUnavailable(KnowledgePointProviderError):
    pass


class KnowledgePointProviderTransientError(KnowledgePointProviderError):
    pass


class KnowledgePointProviderResponseError(KnowledgePointProviderError):
    pass


@dataclass(frozen=True)
class ProviderExtraction:
    candidates: tuple[KnowledgePointCandidate, ...]
    usage: ProviderUsage = ProviderUsage()


class KnowledgePointProvider(Protocol):
    @property
    def provider_name(self) -> str:
        """声明抽取服务提供方名称，纳入缓存键与运行身份。"""
        ...

    @property
    def model_name(self) -> str:
        """声明实际抽取模型名称，用于缓存隔离和结果核对。"""
        ...

    @property
    def structured_output_method(self) -> str:
        """声明结构化输出方式，使不同响应契约的结果使用不同缓存身份。"""
        ...

    def extract(self, window: SectionWindow, prompt: str) -> ProviderExtraction:
        """根据单个窗口及提示词返回知识点候选与用量，引用范围由 Runner 进一步校验。"""
        ...


class KnowledgePointExtractionCache(Protocol):
    def get(self, cache_key: str) -> WindowExtractionResult | None:
        """按缓存键读取窗口抽取结果，未命中或不可复用时返回 None。"""
        ...

    def begin(self, window: SectionWindow, cache_key: str) -> None:
        """登记即将执行的窗口及缓存身份，供持久化实现记录 attempt。"""
        ...

    def put(self, cache_key: str, result: WindowExtractionResult) -> None:
        """保存成功的窗口抽取结果，并完成对应 attempt。"""
        ...

    def fail(self, window: SectionWindow, cache_key: str, error_code: str) -> None:
        """登记失败窗口的错误码，供恢复和审计使用。"""
        ...


class InMemoryExtractionCache:
    def __init__(self) -> None:
        """创建带互斥锁的进程内结果缓存，供无数据库场景或单元测试使用。"""
        self._values: dict[str, WindowExtractionResult] = {}
        self._lock = Lock()

    def get(self, cache_key: str) -> WindowExtractionResult | None:
        """在互斥锁内读取已缓存结果，未命中返回 None。"""
        with self._lock:
            return self._values.get(cache_key)

    def begin(self, window: SectionWindow, cache_key: str) -> None:
        """满足缓存协议的空实现；内存缓存不单独保存运行 attempt。"""
        del window, cache_key

    def put(self, cache_key: str, result: WindowExtractionResult) -> None:
        """在锁内保存结果；同键已有不同结果摘要时拒绝覆盖。"""
        with self._lock:
            existing = self._values.get(cache_key)
            if existing is not None and existing.result_sha256 != result.result_sha256:
                raise KnowledgePointProviderResponseError(
                    "Knowledge Point cache identity already has different output"
                )
            self._values[cache_key] = result

    def fail(self, window: SectionWindow, cache_key: str, error_code: str) -> None:
        """满足缓存协议的空实现；内存缓存不持久化失败记录。"""
        del window, cache_key, error_code


def extraction_cache_key(
    window: SectionWindow,
    *,
    prompt_sha256: str,
    provider: str,
    model: str,
    structured_output_method: str,
    extractor_profile_sha256: str,
) -> str:
    """缓存键绑定正文、Evidence 身份、提示词、模型及抽取配置，避免跨配置误用结果。"""
    return sha256_bytes(
        canonical_json_bytes(
            {
                "window_content_sha256": window.content_sha256,
                "evidence_ids": [item.evidence_id for item in window.evidence],
                "prompt_sha256": prompt_sha256,
                "provider": provider,
                "model": model,
                "structured_output_method": structured_output_method,
                "extractor_profile_sha256": extractor_profile_sha256,
            }
        )
    )


class KnowledgePointExtractionRunner:
    def __init__(
        self,
        provider: KnowledgePointProvider,
        cache: KnowledgePointExtractionCache,
        *,
        prompt: str,
        prompt_sha256: str,
        extractor_profile_sha256: str,
        concurrency: int = 4,
        max_retries: int = 3,
        retry_base_seconds: float = 1.0,
        retry_max_seconds: float = 30.0,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        """装配 Provider、缓存、提示词身份及并发/重试预算，允许注入等待函数用于测试。"""
        if concurrency < 1:
            raise ValueError("Knowledge Point concurrency must be positive")
        if max_retries < 0:
            raise ValueError("Knowledge Point max retries cannot be negative")
        self.provider = provider
        self.cache = cache
        self.prompt = prompt
        self.prompt_sha256 = prompt_sha256
        self.extractor_profile_sha256 = extractor_profile_sha256
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self.sleeper = sleeper
        self.last_provider_call_count = 0
        self.last_cache_hit_count = 0

    def run(
        self, windows: tuple[SectionWindow, ...], *, force: bool = False
    ) -> tuple[WindowExtractionResult, ...]:
        """并发调用 Provider，并按原输入窗口顺序返回结果。

        cache.begin/put/fail 由调度线程调用，工作线程仅执行抽取与校验，避免并发使用同一
        数据库 Session；Provider 实例会被线程共享，实现方需支持配置的并发度。
        """
        if len({window.window_id for window in windows}) != len(windows):
            raise ValueError("Section Windows must be unique")
        results: dict[str, WindowExtractionResult] = {}
        missing: list[tuple[SectionWindow, str]] = []
        for window in windows:
            key = self._cache_key(window)
            cached = None if force else self.cache.get(key)
            if cached is None:
                missing.append((window, key))
            else:
                self._validate_result(window, cached)
                results[window.window_id] = cached
        self.last_provider_call_count = len(missing)
        self.last_cache_hit_count = len(windows) - len(missing)

        if missing:
            with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                futures = {}
                for window, key in missing:
                    self.cache.begin(window, key)
                    futures[executor.submit(self._extract_one, window)] = (window, key)
                for future in as_completed(futures):
                    window, key = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        self.cache.fail(window, key, type(exc).__name__)
                        raise
                    self.cache.put(key, result)
                    results[window.window_id] = result
        return tuple(results[window.window_id] for window in windows)

    def _extract_one(self, window: SectionWindow) -> WindowExtractionResult:
        """执行单窗口调用、组装并校验结果；仅对暂时性错误按受限指数退避重试。"""
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                response = self.provider.extract(window, self.prompt)
                result = WindowExtractionResult(
                    window_id=window.window_id,
                    window_content_sha256=window.content_sha256,
                    provider=self.provider.provider_name,
                    model=self.provider.model_name,
                    prompt_sha256=self.prompt_sha256,
                    extractor_profile_sha256=self.extractor_profile_sha256,
                    candidates=response.candidates,
                    usage=response.usage,
                    duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                )
                self._validate_result(window, result)
                return result
            # 仅重试显式标记的暂时性错误；响应格式或引用越界等错误直接失败。
            except KnowledgePointProviderTransientError:
                if attempt >= self.max_retries:
                    raise
                delay = min(
                    self.retry_max_seconds,
                    self.retry_base_seconds * (2**attempt),
                )
                attempt += 1
                self.sleeper(delay)

    def _cache_key(self, window: SectionWindow) -> str:
        """将窗口身份与当前提示词、Provider、模型和输出方式汇总为抽取缓存键。"""
        return extraction_cache_key(
            window,
            prompt_sha256=self.prompt_sha256,
            provider=self.provider.provider_name,
            model=self.provider.model_name,
            structured_output_method=self.provider.structured_output_method,
            extractor_profile_sha256=self.extractor_profile_sha256,
        )

    def _validate_result(self, window: SectionWindow, result: WindowExtractionResult) -> None:
        """校验缓存或 Provider 结果的窗口、模型与配置身份，候选引用必须属于当前窗口。"""
        if result.window_id != window.window_id:
            raise KnowledgePointProviderResponseError("Provider returned the wrong Window ID")
        if result.window_content_sha256 != window.content_sha256:
            raise KnowledgePointProviderResponseError(
                "Provider Result Window Hash differs from the requested Window"
            )
        if (
            result.provider != self.provider.provider_name
            or result.model != self.provider.model_name
        ):
            raise KnowledgePointProviderResponseError(
                "Provider Result identity differs from config"
            )
        if result.prompt_sha256 != self.prompt_sha256:
            raise KnowledgePointProviderResponseError("Provider Result Prompt Hash differs")
        if result.extractor_profile_sha256 != self.extractor_profile_sha256:
            raise KnowledgePointProviderResponseError("Provider Result Profile Hash differs")
        allowed = {item.evidence_id for item in window.evidence}
        for candidate in result.candidates:
            if not {item.evidence_id for item in candidate.evidence_refs}.issubset(allowed):
                raise KnowledgePointProviderResponseError(
                    "Provider Candidate references Evidence outside the Window"
                )
