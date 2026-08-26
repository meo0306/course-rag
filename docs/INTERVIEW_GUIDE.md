# CourseRAG Interview Guide

## 30 秒介绍

CourseRAG 是我独立实现的中文课程资料 Evidence-first RAG 服务。它不把 Chunk 当永久引用，而是
先从 PDF、DOCX 和 OCR 结果中建立带页码、BBox、Source Span 和版本的稳定 Evidence，再使用本地
Qwen3 Dense、BM25S、RRF 和 Reranker 完成混合检索，并输出可验证 Citation。系统支持增量更新、
Citation Migration 和教师审核内容的独立 Overlay，并通过 HTTP 与 CoursePilot 解耦。

## 高频问题

### 为什么 Evidence 和 Chunk 要分开？

Chunk 是召回参数的产物，切分窗口变化会导致 ID 和边界变化。Evidence 是引用事实，必须稳定回到
原文位置。检索可以索引 Child Chunk，但正文和 Citation 通过 Repository 回源 Evidence。

### 为什么使用 RRF？

Dense 与 BM25 的原始分数语义不同，直接加权不稳定。RRF 使用 Rank 融合，默认等权、同分按
Chunk ID 稳定排序，再将有界候选交给 Reranker。

### 如何避免索引版本漂移？

请求开始固定 Primary 和 Verified Overlay Version。新索引先 Staging，校验 Manifest 后原子切换
Active Pointer；构建失败不替换旧 Active。

### 为什么 Embedding 本地部署？

教材构建需要批量处理大量 Child Chunk。本地 Qwen3-Embedding-0.6B 降低数据外发和持续费用，
同时保留 HTTP Reranker 以控制实现复杂度。RTX 4060 Laptop 8GB 实测显存约 1.13–1.28 GiB。

### 写回为什么放 Overlay？

教师审核片段不应覆盖教材事实。Verified Content 独立版本化、支持撤销和幂等发布，查询时与 Primary
融合并同时记录版本。

### 评测如何避免把 Agent 问题算成 RAG 问题？

CourseRAG 单独评价 Parser、Evidence、Recall、MRR、nDCG、Context 和 Citation。CoursePilot 的
Track A 使用固定 Context，Track B 才连接真实服务。

### 最大限制是什么？

课程特定数据规模有限，KP 命名质量仍有债务；自动 Prompt Injection Detector 未发布；P18 没有
恢复正式 Test Index。因此当前定位是工程 MVP，而不是通用生产 RAG。

## 可安全陈述的指标

- 课程特定 Dev Hybrid Recall@10 0.9167；
- Rerank nDCG@10 0.8006；
- Citation Resolvability 1.0；
- 公开仓库 199 passed、2 skipped，CI 通过。

所有质量指标必须带 Dev 和课程特定范围，不得推广为开放域表现。

