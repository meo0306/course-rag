"""数据库引擎与请求级 Session；依赖只管理 Session 生命周期，事务由业务层提交。"""

from __future__ import annotations

import os
from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def database_url() -> str:
    value = os.getenv("COURSERAG_DATABASE_URL")
    if not value:
        raise RuntimeError("COURSERAG_DATABASE_URL is required")
    return value


@lru_cache
def get_engine() -> Engine:
    return create_engine(database_url(), pool_pre_ping=True)


SessionLocal = sessionmaker(autoflush=False, autocommit=False, expire_on_commit=False)


def get_session() -> Generator[Session, None, None]:
    with SessionLocal(bind=get_engine()) as session:
        yield session
