"""工作单元退出时提交或回滚数据库事务；传入 Session 的生命周期由调用方管理。"""

from __future__ import annotations

from sqlalchemy.orm import Session

from courserag.persistence.repositories import CourseRAGRepository


class CourseRAGUnitOfWork:
    """正常退出提交，异常退出回滚；不负责文件产物或调用方 Session 的关闭。"""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.repository = CourseRAGRepository(session)

    def __enter__(self) -> CourseRAGUnitOfWork:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if exc_type is None:
            self.session.commit()
        else:
            self.session.rollback()
