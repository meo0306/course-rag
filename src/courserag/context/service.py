"""把检索结果及其版本传给证据打包器，供 Context 与 QA 共享同一次检索。"""

from __future__ import annotations

from collections.abc import Callable

from courserag.context.packer import ContextPacker
from courserag.contracts.retrieval import (
    ContextPackage,
    ContextRequest,
    SearchRequest,
    SearchResponse,
)


class EvidenceContextService:
    def __init__(
        self,
        *,
        search: Callable[[SearchRequest], SearchResponse],
        packer: ContextPacker,
    ) -> None:
        """组合搜索回调和证据打包器，确保打包可直接使用检索返回的证据与版本信息。"""
        self.search_backend = search
        self.packer = packer

    def build(self, request: ContextRequest) -> ContextPackage:
        """构建 ContextPackage，省略仅供 QA 等调用方使用的原始检索响应。"""
        package, _search = self.build_with_search(request)
        return package

    def build_with_search(self, request: ContextRequest) -> tuple[ContextPackage, SearchResponse]:
        """同时返回 Context 与原检索结果；当前预算取自注入的 packer.profile，不读取 request.packing。"""
        search_request = request.search_request or SearchRequest(
            context=request.context,
            course_id=request.course_id,
            query=request.query,
        )
        search = self.search_backend(search_request)
        intent = search.query.intent_route or "fact"
        return (
            self.packer.pack(
                context=request.context,
                query=request.query,
                purpose=request.purpose,
                search=search,
                intent_route=intent,
            ),
            search,
        )
