# Week 3 执行清单：三阶段状态机（Inspector → Expert → Auditor）+ 配对审计消融

> **目标**：在本周结束前，用清晰的 Python 状态机打通 **「ONNX 视觉引擎 → Inspector（纯代码聚合裁图）→ Expert（Hybrid RAG 单次检索 + 单次结构化生成）→ Auditor（确定性代码校验 + 转人工 + 可选语义审计）」** 全链路，并基于同一批缓存草稿完成 **无审计 vs 确定性审计 vs 确定性+语义审计** 的配对消融实验（同时汇报错误率、正确草稿保留率、错误拦截率与发布覆盖率）。

---

## 任务 1：定义强类型 Pydantic Schema 与三阶段模块（`src/agents/`）
- [ ] `src/agents/schemas.py`：定义 `RawDetection`、`InspectedDefect`、`InspectionPacket`、`DefectFinding`、`WorkOrderDraft`、`AuditIssue`、`FinalWorkOrder`（全部强类型校验，框面积明确命名为 `bbox_area_px2`）。
- [ ] `src/agents/inspector.py`：确定性代码聚合器——编唯一 `defect_id`、计算 `bbox_area_px2`、OpenCV 外扩 80px 裁剪局部高清图、客观改写为 `suspected_*`、按规则定 `review_priority`（P0/P1/P2）并标记跨板低置信度误报提示。
- [ ] `src/agents/expert.py`：接入 Week 2 胜出的 `HybridFilteredRetriever`，执行**单次检索 + 单次结构化生成**（支持任意 OpenAI 兼容 LLM API；同时内置本地确定性模板生成器 `RuleBasedExpertGenerator`，无外网/无 Key 亦可完整复现）。
- [ ] `src/agents/auditor.py`：
  - `deterministic_audit`：校验 Schema、必需输入（`product_class`）、证据完备性、`defect_id` 真实与覆盖性、`evidence_id` 真实与适用范围、客观表述与无依据定量参数拦截；失败或证据不足直接路由至 `decision = "needs_review"`；
  - `semantic_audit`：作为可开关的消融实验模块（检测“引用存在但张冠李戴”与“候选根因写成已确认事实”）。
- [ ] `src/agents/workflow.py`：组装 `PCBInspectionPipeline`，支持从真实测试集图像（如 `10_short_01.jpg`）一键跑通 **ONNX → Inspector → Expert → Auditor** 完整闭环。

## 任务 2：开展配对审计消融实验（`eval/`）
- [ ] 构建 32 份缓存 Expert 草稿评测集 `eval/auditor_ablation_drafts.json`（16 份正确草稿 + 16 份按错误类型标注的缺陷草稿：编造引用、引用错配、条件/版本错用、缺 `product_class`、候选根因写成事实、无标定编造定量参数）。
- [ ] 运行 `eval/eval_auditor_ablation.py`，对同一批 32 份草稿配对评测：
  1. `no_audit`（无审计）
  2. `deterministic_audit`（确定性代码审计）
  3. `deterministic_plus_semantic`（确定性 + 语义审计）
- [ ] 真实汇报：**发布工单错误率、正确草稿保留率、错误草稿拦截率、发布覆盖率、额外时延与 Token 成本**，写入 `eval/week3_auditor_ablation.json` 并同步更新 `README.md`。

## 第 3 周验收标准
1. 拿本机测试集真图（`10_short_01.jpg`）跑通端到端闭环，真实产出裁剪小图 + 带 `defect_id`/`evidence_id` 的标准化 JSON 工单；
2. 有一张真实的 **配对审计消融对照表**（含分子/分母与发布覆盖率）；
3. 自己能脱口说出：“为什么不用 3 个 LLM 串行聊天？确定性审计能拦住哪几类错、拦不住哪类错？为什么必须同时报发布覆盖率和错误率？”
