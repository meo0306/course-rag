from courserag.contracts import SearchRequest, SourceTier
from courserag.demo_service import DemoCourseRAGService


def test_unseeded_demo_course_returns_labelled_deterministic_evidence() -> None:
    service = DemoCourseRAGService()
    request = SearchRequest(course_id="portfolio-course", query="evidence-first planning")

    first = service.search(request)
    second = service.search(request)

    assert len(first.hits) == 1
    assert first.hits[0] == second.hits[0]
    assert first.hits[0].document_type == "portfolio_demo"
    assert first.hits[0].source_tier == SourceTier.PRIMARY_SOURCE
    assert first.hits[0].evidence_ids[0].startswith("demo-evidence-")
