import sqlite3
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import courserag.persistence.models  # noqa: F401
from courserag.persistence.base import CourseRAGBase


@event.listens_for(Engine, "connect")
def _attach_courserag_schema(dbapi_connection: object, _: object) -> None:
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("ATTACH DATABASE ':memory:' AS courserag")
        cursor.close()


@pytest.fixture
def p03_session() -> Iterator[Session]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    CourseRAGBase.metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as session:
        yield session
