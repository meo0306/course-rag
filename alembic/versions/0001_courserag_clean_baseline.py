"""CourseRAG clean public baseline."""

from alembic import op
from courserag.persistence import models as _models  # noqa: F401
from courserag.persistence.base import CourseRAGBase

revision = "0001_courserag_clean_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS courserag")
    CourseRAGBase.metadata.create_all(bind=op.get_bind())


def downgrade() -> None:
    CourseRAGBase.metadata.drop_all(bind=op.get_bind())
