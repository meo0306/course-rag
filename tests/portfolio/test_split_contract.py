from fastapi.testclient import TestClient

from courserag.app import create_app
from courserag.persistence.base import CourseRAGBase


def test_health_and_schema(monkeypatch) -> None:
    monkeypatch.setenv("COURSERAG_RUNTIME_MODE", "demo")
    response = TestClient(create_app()).get("/healthz")
    assert response.json()["service"] == "courserag"
    assert CourseRAGBase.metadata.schema == "courserag"


def test_server_package_has_no_coursepilot_import() -> None:
    from pathlib import Path

    root = Path(__file__).parents[2] / "src" / "courserag"
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "from coursepilot" in text or "import coursepilot" in text:
            offenders.append(path.relative_to(root).as_posix())
    assert offenders == []
