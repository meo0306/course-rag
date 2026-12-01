"""CourseRAG 服务包；跨服务交互使用版本化 HTTP 契约，运行实现属于本服务内部。"""

from courserag.contracts import CONTRACT_API_VERSION, SERVICE_VERSION

__all__ = ["CONTRACT_API_VERSION", "SERVICE_VERSION"]
