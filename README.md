# PCB-Vision-Agent: 裸板 PCB 跨母板微小缺陷检测、边缘部署与带证据的质检复核工单系统

> **项目主线**：面向工业电子裸板 AOI 质检的端到端工程闭环——**未见母板上的微小缺陷检测（YOLO11s @ 1024）→ 边缘部署与一致性/延迟评测（ONNX Runtime）→ 带证据溯源与转人工机制的质检复核工单（Hybrid RAG + Python 状态机三阶段协同）**。

![PCB-Vision-Agent 裸板 AOI 精密检测与证据溯源工作台](docs/assets/workbench_preview.png)

---

## 一、 系统架构

```text
高清裸板 PCB 图像 + 必需外部工单输入（产品等级 Class 1/2/3、工序 stage；缺省保持 None 不静默代填）
   │
   ▼
[1. Vision Engine]   YOLO11s (imgsz=1024) 跨母板微小缺陷检测 → ONNX FP32 一致性验收 + 同机测速
   │  (结构化缺陷 JSON：坐标、类别、置信度；坏图/推理异常显式转 needs_review，绝不视为无缺陷)
   ▼
[2. Inspector]       确定性代码聚合：编唯一 defect_id、算 bbox_area_px2、外扩 80px 裁图、客观改写 suspected_*
   │  (按硬规则定 P0/P1/P2 优先级；单板密集低置信度 short/spur 自动触发 cross_board_fp_burst_warning)
   ▼
[3. Expert]          单次 Hybrid 检索 + 单次结构化生成：检索自编裸板复核指南（参考 IPC-A-600 / IPC-6012 体系）
   │  (优先关联 -001 外观复核卡与 GUIDE-GEN-002 整板过杀卡；支持 OpenAI 兼容 LLM 或本地离线模板)
   ▼
[4. Auditor]         确定性代码审计（身份/必需输入/证据来源与版本/适用等级与工序/全文防编造防越权）
   │  (证据不足或校验失败 → 显式输出 needs_review 转人工；语义审计作为可开关配对消融模块)
   ▼
[5. Web Demo & Eval] FastAPI 工业 AOI 精密复核工作台（显微镜缩放/键盘过检、UUID 裁图隔离、工单导出）+ 全链路离线回归
```

> **标准适用边界说明**：PKU-Market-PCB 覆盖的是**刚性裸板（Bare Rigid PCB）**外观缺陷，验收体系对应 **IPC-A-600** 与 **IPC-6012**（而非面向 PCBA 装联的 IPC-A-610 或挠性板 IPC-6013）。`Class 1/2/3` 由客户/产品要求给定并作为外部输入（绝不由模型猜测）；视觉框仅支持“疑似短路/疑似断路”等客观陈述并建议飞针电测或人工复核。开源仓库仅分发自编复核指南与来源元数据，授权标准正文可由使用者本地导入 `knowledge_base/local_licensed/`。

---

## 二、 覆盖的 6 类裸板 PCB 微小缺陷（PKU-Market-PCB）
1. `missing_hole`（缺孔）
2. `mouse_bite`（鼠咬/边缘缺口）
3. `open_circuit`（断路 —— 高危 P0）
4. `short`（短路 —— 高危 P0）
5. `spur`（毛刺）
6. `spurious_copper`（余铜）

---

## 三、 4 周交付里程碑（全部完成）
* **Week 1** ✅：固定数据集 revision（`db5480263c...`）与 `board_disjoint_7_1_2`（541/60/92）零泄漏三划分 → Colab T4 冒烟 + 可续训 `yolo11s @ 1024` 基线 → 仅在验证集 Board 11 锁参 → ONNX FP32 一致性验收 + 冻结测试集逐板统计 + 本机同硬件测速。
* **Week 2** ✅：15 条按完整规则切块的 6 类裸板复核指南（Pydantic 元数据校验）→ 对比 `keyword_filtered`、`dense_vector` 与 `hybrid_filtered` → 30 例离线集 `Hit@1/3`、`MRR` 与无证据转人工率评测。
* **Week 3** ✅：Python 状态机三阶段闭环（`Inspector → Expert → Auditor`）+ 跨板过杀预警联动 `GUIDE-GEN-002` + 36 份缓存草稿配对审计消融实验。
* **Week 4** ✅：11 项边界回归测试（缺等级、坏图、零检出超范围工序、动作字段防绕过、外部后端严格报错等）+ 36 张唯一未见测试图（Board 10 & 12）GT 框 vs 真实 ONNX 配对端到端回归 + FastAPI 工业 AOI 精密复核工作台与离线评测可视化看板。

---

## 四、 实测量化结果汇总（绝无虚构数据）

### 1. Week 1：跨母板泛化、工作点差异与本机同硬件部署 Benchmark
- **数据与防泄漏**：`KeenForgeAI/PKU-Market-PCB-corrected @ db5480263c692b04c682548fa3af6ce46ba0b626`（693 图 / 2,953 框，缺陷宽中位数 `65.0px`、高 `64.0px`，最小 `25×24px`）；严格按母板 ID 划分 `board_disjoint_7_1_2`（`train`: 7 板 541 图 / `val`: Board 11 60 图 / `test`: Board 10 & 12 共 92 图）。
- **锁参**：仅在 Board 11 扫描锁定 `conf = 0.35`（`val F1 = 0.9733`）；同输入张量 ONNX FP32 `max_abs_diff = 1.83e-4`，10 图框坐标误差 `≤ 0.0001px`。

#### 逐板 AP 与固定阈值 `conf=0.35` 精确计数（修正贪心匹配，`eval/week1_per_board_fixed_threshold.json`）

| 评估范围 | 后端 | `mAP50` | `mAP50-95` | `short` (R / FN / FP) | `open_circuit` (R / FN / FP) | `spur` (R / FN / FP) | 总 FN / 总 FP |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Test 汇总（92 图）** | PyTorch FP32 | **0.8841** | **0.4603** | 0.880 / 9 / 126 | 0.925 / 6 / 0 | 0.947 / 4 / 223 | 26 / 406 |
| **Test 汇总（92 图）** | ONNX FP32 | **0.8843** | **0.4606** | 0.853 / 11 / 129 | 0.925 / 6 / 0 | 0.961 / 3 / 224 | 28 / 410 |
| **逐板：Board 10（32 图）** | PyTorch FP32 | **0.8031** | **0.3892** | 0.680 / **8** / 2 | 0.800 / **6** / 0 | 0.840 / 4 / **223** | 25 / 225 |
| **逐板：Board 10（32 图）** | ONNX FP32 | — | — | 0.600 / **10** / 5 | 0.800 / **6** / 0 | 0.880 / 3 / **224** | 27 / 229 |
| **逐板：Board 12（60 图）** | PyTorch / ONNX | **0.9725** | **0.5239** | 0.980 / 1 / **124** | **1.000 / 0 / 0** | **1.000 / 0 / 0** | 1 / 181 |

> **关键失效拆解**：
> 1. 拆到逐板后，两块未见母板的短板截然不同：**Board 10** 掉到 `0.8031` 是 **`spur` 批量过杀（FP=223）+ `short/open` 跨板漏检（FN=8 / 6）** 双因叠加；**Board 12** 几乎零漏检（总 FN=1），但 **`short` 存在 FP=124 过杀**。
> 2. 尽管汇总 `mAP50` 仅差 `+0.0002`，在固定阈值 `conf=0.35` 工作点下，ONNX 在 Board 10 上比 PyTorch 多漏 2 个 `short`（FN `8 → 10`），说明部署验收不能只看汇总 AP，还须核对固定工作点的高危类漏检数。
> 3. 在当前测试集短边分桶上，`<16px` 召回 `100% (10/10)`、`16–24px` 召回 `99.61% (254/255)`；该观测限于当前两块测试板，若需论证整图与切片的普适取舍，后续可按同权重补跑 SAHI 消融。

#### 本机同硬件推理 Benchmark（Windows 10 + Intel 16 核 / RTX 3050 Laptop 4GB，`warmup=10, runs=100`）

| Device | Scope | Backend | Mean (ms) | P50 (ms) | P95 (ms) | FPS | Speedup vs PT |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `cpu` | `model_only` (`8 threads`) | PyTorch FP32 | 269.39 | 262.34 | 305.61 | 3.71 | 1.00x |
| `cpu` | `model_only` (`8 threads`) | ONNX Runtime FP32 (`CPUExecutionProvider`) | **212.91** | **212.29** | **228.35** | **4.70** | **1.27x** |
| `cpu` | `e2e_per_board` | PyTorch FP32 (`YOLO.predict`) | 252.34 | 252.48 | 284.15 | 3.96 | 1.00x |
| `cpu` | `e2e_per_board` | ONNX Runtime FP32 (`YOLO.predict`) | 277.88 | 280.13 | 290.54 | 3.60 | 0.91x |
| `cuda` | `model_only` | PyTorch FP32 | **24.83** | **24.87** | **25.54** | **40.27** | 1.00x |
| `cuda` | `model_only` | ONNX Runtime FP32 (`CUDAExecutionProvider`) | 27.35 | 27.35 | 28.18 | 36.57 | 0.91x |
| `cuda` | `e2e_per_board` | PyTorch FP32 (`YOLO.predict`) | **63.35** | **68.13** | **71.57** | **15.78** | 1.00x |
| `cuda` | `e2e_per_board` | ONNX Runtime FP32 (`YOLO.predict`) | 65.82 | 69.90 | 73.07 | 15.19 | 0.96x |

> **口径说明**：CPU 纯前向在显式设定 `intra_op_num_threads=8` 下 ONNX 提速 **1.27x**、P95 降 **25.3%**；GPU `e2e_per_board`（~63–66ms）与 `model_only`（~25–27ms）之间约 **38ms** 差值包含了高清大图读取、预处理、设备拷贝与 NMS 后处理（尚未做更细粒度分阶段计时）。

---

### 2. Week 2：裸板复核指南 RAG 检索策略对比（30 例 = 22 可答 + 8 超纲）

| 检索方案 | Hit@1 | Hit@3 | MRR | 无证据正确转人工率 | 可答误拒率 | 平均延迟 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `keyword_filtered`（元数据门控 + BM25） | 95.5% (21/22) | 95.5% (21/22) | 0.9545 | 87.5% (7/8) | 4.5% | **0.11** |
| `dense_vector`（纯向量 `bge-small-zh-v1.5`） | 90.9% (20/22) | 90.9% (20/22) | 0.9091 | 62.5% (5/8) | 9.1% | 7.18 |
| **`hybrid_filtered`（元数据门控 + 融合 + 语义门槛）** | **95.5% (21/22)** | **95.5% (21/22)** | **0.9545** | **100.0% (8/8)** | **4.5%** | **5.25** |

> **边界说明**：以上为三套完整策略在该 30 例离线集上的对照结果；已知边界为纯英文问句 `Q06` 在中文模型 `bge-small-zh-v1.5` 下相似度仅 `0.4949` 触发保守拒答，后续如需多语言自由提问可切换 `BAAI/bge-m3`。

---

### 3. Week 3：配对审计消融（36 份缓存合成回归草稿 = 16 好 + 16 常规错 + 4 隐蔽对抗）

| 审计模式 | 实际语义后端 | 发布工单错误率 | 正确草稿保留率 | 错误草稿拦截率 | 发布覆盖率 | 额外时延 (ms) | 额外 Token |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_audit` | `none` | 55.6% (20/36) | 100.0% (16/16) | 0.0% (0/20) | 100.0% (36/36) | 0.00 | 0 |
| `deterministic_audit` | `none` | 36.0% (9/25) | 100.0% (16/16) | 55.0% (11/20) | 69.4% (25/36) | 0.01 | 0 |
| **`deterministic_plus_semantic`** | `local_embedding_semantic` | **20.0% (4/20)** | **100.0% (16/16)** | **80.0% (16/20)** | **55.6% (20/36)** | **4.94** | **0** |

> **结论限定**：该结果为 36 份缓存合成草稿上的配对回归。本地组合（确定性校验 + 本地正则/类别对齐/句向量余弦，0 API Token）拦下 16/20 份错误草稿且未误杀正确草稿（16/16），但漏过 4 例隐蔽对抗样本（含 `B20` 引用真卡却把“Class 3 禁止飞线”说反），证明逻辑反转类矛盾需通过 `--llm-semantic` 接入外部 LLM 深度推理处理。

---

### 4. Week 4：36 张唯一测试图配对端到端回归（GT 框 vs 真实 ONNX）& 边界测试
- **边界回归（`eval/test_boundaries.py`）**：**11/11 全部通过**（覆盖省略 `product_class`、缺图/坏图、零检出文案、超范围工序（含零检出拦截）、`recommended_actions`/`summary` 防绕过、草稿篡改输入上下文与无效引用不进 `verified_evidence_ids`、`board_id` 与预警适用条件、检索器工序过滤与去重、外部 LLM 缺 Key 报错、Expert 异常转人工）。
- **36 例唯一原图配对端到端回归（Board 10 18 张 + Board 12 18 张，含 28 正常 + 4 缺等级 + 4 超范围 `pcba_smt_aoi`，`eval/week4_e2e_regression.json`）**：

| 回归轨道 | 预设场景路由正确率 | JSON 往返 Schema 校验 | 初始化后首例 (ms) | 后续 35 例均值 (ms) | 后续 35 例 P95 (ms) | 视觉统计（Board 10 / Board 12） |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Track A：GT 框（纯后端）** | **100.0% (36/36)** | 36/36 | 68.10 | 56.09 | 68.39 | 隔离后端状态机与审计 |
| **Track B：真实 ONNX 全链路** | **100.0% (36/36)** | 36/36 | 1009.32 | 169.05 | 193.06 | B10: `TP=80/FN=11/FP=129`（16/18 触发过杀预警）<br/>B12: `TP=90/FN=1/FP=53`（0 过杀预警） |

> **口径说明**：36/36 衡量的是三类预设外部条件（正常、缺等级、超范围工序）的顶层工单路由正确率与导出 JSON 的 Pydantic 往返校验；同一批测试图上 ONNX 仍有真实视觉误差（Board 10: `FN=11, FP=129`；Board 12: `FN=1, FP=53`），故主表将视觉质量与工单路由并列展示。

---

## 五、 干净环境快速复现命令

- **实测环境**：Python `3.10.20`、`torch 2.6.0+cu124`、`ultralytics 8.4.226`、`onnx 1.23.2`、`onnxruntime-gpu 1.23.2`、`sentence-transformers 6.3.0`、`pydantic 2.12.5`、`gradio 6.33.0`。
- **关于模型权重（`.gitignore` 排除大文件）**：克隆仓库后，请先在 Colab T4 运行 `notebooks/week1_colab_train.ipynb` 复现训练与导出，将产出的 `pcb_yolo11s_best.pt` 与 `pcb_yolo11s_best.onnx` 放入 `weights/`，即可运行下方全部视觉评估与 Demo（Week 2 RAG 与 Week 3 审计消融无需视觉权重即可直接运行）。

```powershell
# 0. 安装依赖（如需 GPU 测速可将 requirements.txt 中的 onnxruntime 替换为 onnxruntime-gpu）
pip install -r requirements.txt

# 1. 准备固定版本与防泄漏三划分数据集（board_disjoint_7_1_2）
python src/vision/prepare_dataset.py --preset board_disjoint_7_1_2 --verify-images

# 2. Week 2 & Week 3（不依赖视觉权重，克隆后立即可跑）
python eval/eval_rag.py
python eval/eval_auditor_ablation.py

# 3. 训练并放置 weights/pcb_yolo11s_best.{pt,onnx} 后，运行 Week 1 & Week 4 全量验收
python eval/recompute_week1_per_board.py
python src/vision/benchmark_onnx.py --conf 0.35 --warmup 10 --runs 100 --devices both
python eval/test_boundaries.py
python eval/eval_e2e_regression.py

# 4. 启动 FastAPI 工业 AOI 复核工作台（浏览器访问 http://127.0.0.1:7860）
python src/app/demo.py
```

---

## 六、 目录结构

```text
pcb-vision-agent/
├── README.md                       # 项目蓝图、实测结果表与复现命令
├── WEEK1_CHECKLIST.md ~ WEEK4_CHECKLIST.md
├── requirements.txt
├── notebooks/week1_colab_train.ipynb
├── data/                           # 划分 manifest 与 split_summary.json（原始大图不入 Git）
├── knowledge_base/                 # 15 条可分发裸板复核指南（Ref: IPC-A-600 / IPC-6012）
├── src/
│   ├── vision/                     # prepare_dataset.py, benchmark_onnx.py
│   ├── rag/                        # kb_loader.py, retriever.py
│   ├── agents/                     # schemas.py, inspector.py, expert.py, auditor.py, workflow.py
│   └── app/                        # server.py, static/index.html, demo.py (FastAPI 工业 AOI 复核工作台)
└── eval/                           # 全部评测脚本、回归测试与真实 JSON 报告
```

---

## English Summary

**PCB-Vision-Agent** is an end-to-end industrial bare-PCB AOI inspection and evidence-grounded review work-order system following the mainline **"unseen-board tiny defect detection → edge deployment verification → auditable review work orders with human escalation"**:

- **Leakage-Free Vision Baseline & Edge Deployment (Week 1)**: Pinned `KeenForgeAI/PKU-Market-PCB-corrected@db5480263c` (693 upright images, 10 template boards) with a strict zero-leakage board-disjoint 3-way split (`board_disjoint_7_1_2`: 541 train / 60 val / 92 test). Trained `YOLO11s @ 1024`, locked `conf=0.35` strictly on `val` (Board 11), verified FP32 ONNX numerical parity (`max_abs_diff=1.83e-4`, pooled `mAP50` `0.8841` vs `0.8843`), reported per-board failure breakdown (`Board 12: 0.9725` vs `Board 10: 0.8031`), and ran same-hardware local benchmarks (`1.27x` CPU `model_only` speedup, `-25.3%` P95 latency).
- **Rule-Level Bare-PCB RAG (Week 2)**: Authored 15 Pydantic-validated bare-PCB review guide chunks aligned with IPC-A-600 / IPC-6012 concepts (explicitly excluding PCBA/IPC-A-610 and FPC/IPC-6013). `hybrid_filtered` achieved `95.5% (21/22)` Hit@1, `0.9545` MRR, and `100.0% (8/8)` out-of-scope abstention accuracy at `5.25ms` mean latency.
- **Thin Python State Machine & Paired Audit Ablation (Week 3)**: Decoupled deterministic aggregation (`Inspector`), single-pass retrieval + structured generation (`Expert`), and deterministic + optional semantic auditing (`Auditor`), automatically flagging cross-board false-positive bursts (`GUIDE-GEN-002`) and escalating missing inputs/evidence to `needs_review`. On 36 paired synthetic regression drafts, published error rate dropped from `55.6%` (`no_audit`) → `36.0%` (`deterministic_audit`) → `20.0%` (`deterministic_plus_semantic`, local `4.94ms`, `100%` good-draft retention, `55.6%` publish coverage), honestly exposing 4 subtle adversarial cases requiring full LLM reasoning.
- **Boundary Regression, Paired E2E Eval & Industrial AOI Workbench (Week 4)**: Verified 11/11 boundary regression invariants (including zero-detection out-of-scope escalation), 36/36 paired GT vs real-ONNX unique test-image preset-route accuracy with JSON round-trip validation, and shipped a FastAPI + dark-tech single-page industrial AOI workbench with interactive SVG bounding boxes, per-request isolated 80px crop inspection modals, downloadable JSON/Markdown work orders, and a live 4-week benchmark viewer.
