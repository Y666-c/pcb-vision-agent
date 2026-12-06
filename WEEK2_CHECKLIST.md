# Week 2 执行清单：裸板复核指南知识库 + 可解释 RAG 检索基线评测

> **目标**：在本周结束前，构建一套**按完整规则条目切块、带来源/版本/适用条件元数据**的 6 类裸板 PCB 复核指南知识库（参考 IPC-A-600 / IPC-6012 验收体系），对比 **「元数据过滤 + 关键词（BM25）」vs「纯向量语义检索」vs「过滤 + 融合检索」**，并在人工标注的离线评测集上输出 **Hit Rate@1、Hit Rate@3、MRR、无证据正确转人工率与平均延迟** 对照表。

---

## 任务 1：编写可分发的裸板复核指南知识库（`knowledge_base/`）
- [ ] 在 `knowledge_base/bare_pcb_review_guide.md` 中按**完整规则/工艺条目**编写 6 类裸板缺陷复核指南（不按固定字符数机械切断，保证条件、例外、缺失输入处理留在同一条目内）：
  - 覆盖 6 类缺陷：`missing_hole`、`mouse_bite`、`open_circuit`、`short`、`spur`、`spurious_copper`；
  - 覆盖跨母板误报复核（如未见版型上 `short`/`spur` 低置信度裁剪图复核）、缺失输入处理（缺少 `product_class` 或缺少 Gerber 线宽/线距标定）以及明确的范围边界（本指南仅适用刚性裸板 AOI，不适用 PCBA 装联 IPC-A-610 或挠性板 FPC）。
- [ ] 每条证据包含统一元数据：`chunk_id`、`defect_class`、`source`、`version`、`applicable_classes`、`applicable_process`、`missing_input_policy`、`keywords`。
- [ ] 在 `knowledge_base/README.md` 写明版权边界与本地导入授权标准文档的扩展方式。

## 任务 2：搭建三套可对比的本地检索器（`src/rag/`）
- [ ] `src/rag/kb_loader.py`：解析并校验知识库条目的 Pydantic Schema（保证无重复 `chunk_id`、元数据齐全）。
- [ ] `src/rag/retriever.py`：实现并统一接口：
  1. `keyword_filtered`（类别/工序/等级过滤 + 中英文 BM25 关键词检索）；
  2. `dense_vector`（`BAAI/bge-small-zh-v1.5` 句向量余弦相似度检索）；
  3. `hybrid_filtered`（确定性元数据门控 + BM25/向量融合 + 相似度阈值拒答机制）。
- [ ] 支持显式返回 `no_sufficient_evidence` 与 `escalation_reason`，供 Week 3 Auditor 直接路由至 `needs_review`。

## 任务 3：离线评测集标注与对比 Benchmark（`eval/`）
- [ ] 在 `eval/rag_eval_cases.json` 中编写 **30 条**人工标注评测用例：
  - 22 条可回答用例（覆盖 6 类缺陷验收、根因、Class 1/2/3 条件与跨板误报排查，标注 `acceptable_chunk_ids`）；
  - 8 条**无适用证据 / 越界用例**（PCBA 装联焊点、挠性板 FPC、缺 `product_class`、缺 Gerber 物理标定等，期望触发 `no_sufficient_evidence=True` 转人工）。
- [ ] 运行 `eval/eval_rag.py`，输出真实量化对比表至 `eval/week2_rag_benchmark.json` 并回填 `README.md`。

## 第 2 周验收标准
1. `knowledge_base/bare_pcb_review_guide.md` 通过 Pydantic 校验且每条规则自洽；
2. 有一张真实的 **规则过滤+关键词 vs 纯向量 vs 融合检索** 评测对比表（含 `Hit Rate@1/3`、`MRR`、**无证据正确转人工率**、延迟 ms）；
3. 自己能脱口说出：“为什么按完整规则条目切块而不是固定 500 字切？为什么必须单独测‘无证据转人工率’？规则过滤 + 关键词和向量检索各赢在哪里？”
