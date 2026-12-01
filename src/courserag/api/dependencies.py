"""服务工厂注入边界；HTTP 路由通过该接口取得当前请求使用的应用服务。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_factory: Callable[[Any], Any] | None = None


def configure_service_factory(factory: Callable[[Any], Any]) -> None:
    """替换进程内共享工厂，适合应用启动或测试装配；调用方负责隔离并发应用实例。"""
    global _factory
    _factory = factory


def get_courserag_service(session: Any = None) -> Any:
    """把请求 Session 传给工厂；未配置工厂时直接失败，避免静默退回 demo 服务。"""
    if _factory is None:
        raise RuntimeError("CourseRAG service factory has not been configured")
    return _factory(session)
