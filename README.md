# CourseRAG

[中文说明](README.zh-CN.md)

CourseRAG is an evidence-first knowledge service for Chinese course material. It separates
document parsing, stable evidence, hybrid retrieval and cited QA from the CoursePilot agent
workflows.

## Highlights

- PDF/DOCX parsing, OCR routing and stable page/block/evidence identities.
- Parent/child chunks and reviewed course knowledge-point assets.
- Local Qwen embeddings, BM25, reciprocal-rank fusion and configurable reranking.
- Query processing, evidence-aware context packing and claim-to-evidence citations.
- Incremental rebuilds, citation migration and teacher-verified overlay retrieval.
- Versioned HTTP contracts, trace continuity and idempotent writeback.

## Architecture

```text
Client -> FastAPI -> Application services -> PostgreSQL facts
                    |-> parser/OCR -> Evidence/Chunk/KP
                    |-> Dense + BM25 -> RRF -> Reranker
                    `-> Context packing -> cited QA

Indexes and caches are rebuildable; PostgreSQL remains the fact source.

See [the detailed architecture and service boundary](docs/ARCHITECTURE.md).
```

## Quickstart

```bash
cp .env.example .env
docker compose up --build
```

Open `http://localhost:8090/docs`. The default Compose profile is an explicitly labelled
deterministic demo and does not represent production retrieval quality. Real deployments must
configure the embedding/reranker profiles and build their own course index.

## Tests

```bash
uv sync --frozen
uv run pytest -q
uv run ruff format --check
uv run ruff check
uv run mypy src/
```

## Evaluation and limitations

Development evaluation demonstrated the value of hybrid retrieval and reranking, while cited QA
kept emitted claim citations resolvable. Exact datasets, denominators and limitations are described
in [docs/EVALUATION.md](docs/EVALUATION.md). The automatic prompt-injection classifier was rejected
and remains disabled; authorization relies on ACL, course scope, tool denial and idempotent side
effect controls.

CourseRAG is published as a portfolio engineering MVP, not a production security certification.

## Related project

[CoursePilot](https://github.com/meo0306/course-pilot) consumes CourseRAG only through its v1 HTTP
contract.

## License

MIT. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md) and [PROVENANCE.md](PROVENANCE.md).
