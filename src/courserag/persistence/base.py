"""CourseRAG 独立 ORM 元数据、主键与 UTC 时间辅助函数。"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class CourseRAGBase(DeclarativeBase):
    """独立的 CourseRAG 声明式基类，使用 courserag Schema 与专属元数据。

    部署可以共享 PostgreSQL 实例，但业务表与 ORM 模型归本服务所有。
    """

    metadata = MetaData(schema="courserag", naming_convention=NAMING_CONVENTION)


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid4())
