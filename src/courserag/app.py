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
    expected = os.getenv("COURSERAG_AUTH_TOKEN", "")
    if expected and (credentials is None or credentials.credentials != expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)


def create_app() -> FastAPI:
    runtime_mode = os.getenv("COURSERAG_RUNTIME_MODE", "production").lower()
    if runtime_mode == "demo":
        service = DemoCourseRAGService()

        def demo_factory(_session: object | None = None) -> DemoCourseRAGService:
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
        return {"status": "ok", "service": "courserag", "runtime": runtime_mode}

    return app


app = create_app()
