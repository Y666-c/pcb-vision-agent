# 裸板 PCB 复核指南知识库说明（`knowledge_base/`）

## 1. 适用范围与版权边界
- **适用对象**：刚性印制电路板**裸板（Bare Rigid PCB）**蚀刻后/成品前 AOI 外观复核（`applicable_process: bare_pcb_aoi`），对应行业标准体系为 **IPC-A-600（印制板可接受性）** 与 **IPC-6012（刚性印制板鉴定与性能规范）**。
- **不适用范围**：本知识库**不覆盖** PCBA 贴片/波峰焊装联缺陷（对应 IPC-A-610）、挠性板 FPC 专用规范（IPC-6013）或高频微波板材介电常数测试。遇到超范围查询时，检索器应显式触发 `no_sufficient_evidence` 转人工复核。
- **版权说明**：IPC 原版标准受版权保护，本开源仓库仅分发**参考裸板验收逻辑自编的结构化复核指南与来源元数据**（`bare_pcb_review_guide.md`）。企业或个人若持有正版授权文档，可在本地放置同格式 Markdown 条目到 `knowledge_base/local_licensed/` 目录中（已由 `.gitignore` 或本地配置隔离），无缝接入同一套检索管线。

## 2. 切块策略（Rule-Level Chunking）
工业规范最怕按固定字符数（如 500 字）机械切块，导致“允许条件”和“Class 3 例外条款”被切进两个不同片段，引发检索断章取义。
本知识库采用 **按完整规则/工艺条目切块（Rule-Level Chunking）**，每个条目用 `---` 分隔，包含完整 YAML 元数据头与正文：
- `chunk_id`：全局唯一证据编号（供 Expert 引用与 Auditor 确定性校验）；
- `defect_class`：对应缺陷类（`missing_hole` / `mouse_bite` / `open_circuit` / `short` / `spur` / `spurious_copper` / `general`）；
- `source` & `version`：文档来源与版本号（便于审计与追溯）；
- `applicable_classes`：适用产品等级（`["Class 1", "Class 2", "Class 3"]`）；
- `applicable_process`：适用工序（`bare_pcb_aoi`）；
- `missing_input_policy`：缺少关键前提（如产品等级、Gerber 线宽/线距标定、电测数据）时的强制处理策略；
- `keywords`：中英文工业检索关键词。
