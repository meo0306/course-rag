# CourseRAG

CourseRAG 是面向中文课程资料的 Evidence-first 知识服务。它负责把 PDF、DOCX 和扫描页转换成
可版本化、可检索、可回到原文位置的 Evidence，并通过 HTTP 为 CoursePilot 等上层 Agent 提供
检索、Context、引用问答和审核内容写回能力。

> 当前版本是工程作品集 MVP，不是生产质量认证。公开质量数字来自课程特定小规模 Dev 集；
> P18 正式内容质量 Gate 未通过，详见 `docs/EVALUATION.md`。

## 为什么不是普通向量库封装

- Chunk 会随切分策略变化，因此使用稳定 Evidence 作为长期 Citation 身份；
- PostgreSQL 保存文档、Evidence、版本和审批事实，向量索引与缓存均可重建；
- Dense、BM25S、RRF 和 Reranker 保留完整 Rank/Score Trace；
- 查询固定 Primary/Verified Overlay 版本，避免一次请求跨版本；
- 教师审核内容进入独立 Overlay，不覆盖教材 Primary Source。

## 核心能力

- PDF/DOCX 结构化解析、OCR 路由、页码/章节/表格/BBox/Source Span；
- Stable Evidence、Parent/Child Chunk、Knowledge Point Link；
- 本地 Qwen3 Embedding、BM25S、RRF、可插拔 HTTP Reranker；
- Query Processing、Filter、Context Packing、Citation Map；
- Claim-Evidence QA、Evidence Sufficiency 和拒答；
- Section 增量构建、Citation Migration、Verified Content Overlay；
- FastAPI、版本化合同、Trace、幂等写回和独立 Alembic Schema。

## 架构

```text
Document → Structured IR → Evidence → Child Chunk
                                      ├─ Qwen3 Dense
                                      └─ BM25S
                                           ↓
                                      RRF → Reranker
                                           ↓
                             Evidence-aware Context / Cited QA
```

CoursePilot 只能通过 HTTP Contract 调用本服务，不共享 Python 实现或业务表。

## Dev 指标

| 指标 | 结果 |
|---|---:|
| Hybrid Recall@10 | 0.9167 |
| Complete Evidence Group Recall@8 | 0.8611 |
| Rerank MRR@10 | 0.7014 |
| Rerank nDCG@10 | 0.8006 |
| QA Answer Status Accuracy | 0.9167 |
| Unanswerable Recall | 1.0 |
| Citation Resolvability | 1.0 |

以上结果仅适用于仓库冻结的课程特定 Dev 数据，不代表开放域或生产规模效果。

## 本地运行

```bash
cp .env.example .env
docker compose up --build
```

启动后访问：

- Health: `http://localhost:8001/healthz`
- Swagger: `http://localhost:8001/docs`

完整双服务演示请参考兄弟仓库
[CoursePilot](https://github.com/meo0306/course-pilot) 的 `docs/LOCAL_DEMO.md`。

## 文档

- [Architecture](docs/ARCHITECTURE.md)
- [Evaluation](docs/EVALUATION.md)
- [Interview Guide](docs/INTERVIEW_GUIDE.md)

## 已知限制

- 当前数据集规模较小且集中在课程场景；
- Knowledge Point 命名质量仍有改进空间；
- 自动 Prompt Injection Detector 未通过独立发布门槛并保持关闭；
- 作品集部署与 CoursePilot 共享 PostgreSQL 实例，但使用独立 Schema 和 Migration；
- P18 缺少可恢复的正式 CourseRAG Test Index，因此完整 Track B 未通过。

## License

MIT。上游来源和保留说明见 `NOTICE` 与 `PROVENANCE.md`。

