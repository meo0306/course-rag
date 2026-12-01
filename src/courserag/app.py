"""FastAPI 应用入口；demo 模式注册内存服务，其他模式由部署装配服务依赖。"""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from courserag.api import (
    CourseRAGAPIError,
    bindings_router,
    courserag_api_error_handler,
    documents_router,
    evidence_router,
    knowledge_point_router,
    retrieval_qa_router,
    service_info_router,
    verified_content_router,
)
from courserag.api.dependencies import configure_service_factory
from courserag.demo_service import DemoCourseRAGService


def verify_bearer(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(HTTPBearer(auto_error=False)),
    ],
) -> None:
    """配置 COURSERAG_AUTH_TOKEN 时要求匹配的 Bearer 凭据；未配置时跳过这层令牌检查。"""
    expected = os.getenv("COURSERAG_AUTH_TOKEN", "")
    if expected and (credentials is None or credentials.credentials != expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)


def create_app() -> FastAPI:
    """装配路由和通用认证；生产服务工厂需通过 configure_service_factory 显式注入。"""
    runtime_mode = os.getenv("COURSERAG_RUNTIME_MODE", "production").lower()
    if runtime_mode == "demo":
        service = DemoCourseRAGService()

        def demo_factory(_session: object | None = None) -> DemoCourseRAGService:
            """为同一应用内的请求复用演示服务；该内存实现不使用数据库 Session。"""
            return service

        configure_service_factory(demo_factory)

    app = FastAPI(title="CourseRAG", version="0.1.0")
    app.add_exception_handler(CourseRAGAPIError, courserag_api_error_handler)
    protected = [Depends(verify_bearer)]
    for router in (
        documents_router,
        evidence_router,
        knowledge_point_router,
        retrieval_qa_router,
        verified_content_router,
        bindings_router,
        service_info_router,
    ):
        app.include_router(router, dependencies=protected)

    @app.get("/healthz", tags=["service"])
    def healthz() -> dict[str, str]:
        """返回进程存活状态和运行模式；此接口不探测数据库、模型或索引是否可用。"""
        return {"status": "ok", "service": "courserag", "runtime": runtime_mode}

    return app


app = create_app()
