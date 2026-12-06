# Week 4 执行清单：边界回归、36 例配对端到端评测与精简单页 Demo 收官

> **目标**：先修复 Codex 审查指出的全部 P1/P2 边界缺陷并固化自动化回归测试，再完成 **36 张唯一测试图（Board 10 + Board 12）的 GT 框 vs 真实 ONNX 框配对端到端回归评测**，最后交付精简可演示的单页 Web Demo 与包含逐板失效/双语摘要的最终开源 README。

---

## 任务 1：修复 Codex 审查全部 P1/P2 问题并固化回归测试
- [x] `src/agents/workflow.py`：`product_class` 默认值改为 `None`（绝不静默填 `Class 2`），补齐坏图/缺图与 Expert 异常的安全 `needs_review` 兜底；
- [x] `src/agents/auditor.py`：审计同时扫描 `summary`、`claim`、`recommended_actions` 与 `board_level_alerts`，补齐 `board_id` 一致性与整板预警适用条件校验；外部 LLM 语义审计缺 Key 时显式报错并在 `FinalWorkOrder` 记录真实 `semantic_backend`；
- [x] `src/rag/retriever.py`：补齐逐条 `applicable_process` 过滤，修复 `defect_class="general"` 重复拼接；
- [x] `eval/recompute_week1_per_board.py` & `notebooks/week1_colab_train.ipynb`：修复固定阈值贪心匹配（先屏蔽已占用 GT 再取 `argmax`），重算并留档 Board 10 与 Board 12 逐板精确 TP/FP/FN；
- [x] `eval/test_boundaries.py`：9 项边界回归测试全部通过。

## 任务 2：36 例唯一原图配对端到端回归评测（`eval/eval_e2e_regression.py`）
- [ ] 从未见测试集抽取 **36 张唯一原图**（Board 10 18 张 + Board 12 18 张，6 类全覆盖，不重复变体充数），覆盖正常 `Class 1/2/3`、缺 `product_class`、超范围工序 `pcba_smt_aoi`；
- [ ] 对同一张图 + 同一份工单条件，配对跑 **Track A（GT 框）** 与 **Track B（真实 ONNX 推理）**，隔离视觉误差与后端诊断误差；
- [ ] 汇报：逐板视觉 TP/FN/FP、决策准确率、Schema 合法率、Board 10 过杀预警触发率、以及**首次冷启动 vs 预热后端到端延迟**，写入 `eval/week4_e2e_regression.json`。

## 任务 3：精简单页 Web 交互 Demo（`src/app/demo.py`）
- [ ] 仅保留辅助复核的核心信息：带框原图、疑似缺陷详情表、外扩 80px 局部裁剪图（按请求 UUID 目录隔离防同名覆盖）、带来源/版本号的引用证据原文、清晰审计决策（区分“未检出疑似缺陷”与“合格”）+ 拦截原因、JSON/Markdown 工单导出；
- [ ] 内置 2 个真实测试集一键演示案例：
  1. **Board 12 完整证据链案例**（`12_open_circuit_01.jpg`，`Class 3`）；
  2. **Board 10 真实跨板过杀 / 缺输入拦截案例**（`10_short_01.jpg`，支持一键演示“缺 Class 拦截转人工”与“补全 Class 2 后触发 `GUIDE-GEN-002` 过杀预警”）。

## 任务 4：最终 README 验收与收官
- [ ] 修正 README 中不严谨措辞（GPU ~38ms 差值口径、逐板误报拆分、分辨率结论收窄、本地语义审计边界）；
- [ ] 补充可复现运行命令清单与英文项目摘要（English Summary）。
