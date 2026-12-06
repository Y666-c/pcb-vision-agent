# Week 1 执行清单：跨母板视觉检测基线 + ONNX 一致性验收与同机测速

> **目标**：在本周结束前，基于固定版本与严格防母板泄漏三划分，在 Colab T4 跑通 `yolo11s @ 1024` 可续训基线，完成 **ONNX FP32 数值与检测框一致性验收**，输出**冻结测试集的汇总与逐板指标**，并在本机完成**同硬件（CPU 对 CPU / GPU 对 GPU）推理性能对照表**。

---

## 任务 1：固定数据版本与母板不重叠三划分（`board_disjoint_7_1_2`）
- [ ] 锁定 Hugging Face 数据集 `KeenForgeAI/PKU-Market-PCB-corrected` 的不可变提交版本 `db5480263c692b04c682548fa3af6ce46ba0b626`（693 张唯一正位图，2,953 个标注框，10 块母板）。
- [ ] 运行 `src/vision/prepare_dataset.py --preset board_disjoint_7_1_2 --verify-images`，校验图像可读性与 YOLO/VOC 逐框一致，强制按母板 ID 切分并断言零泄漏：
  - `train`：7 块板（`01, 04, 05, 06, 07, 08, 09`，541 张）
  - `val`：1 块板（`11`，60 张，6 类各 10 张 —— 仅用于阈值/增强/切片参数选型）
  - `test`：2 块全新母板（`10, 12`，92 张 —— 选型冻结后一次性最终评估）
- [ ] 生成 `data/dataset.yaml`、`data/splits/{train,val,test}.txt`、`data/splits/split_summary.json`（含每板图像数与每类框数），并做可视化抽检。

## 任务 2：Colab T4 冒烟验证与可续训基线训练
- [ ] 使用 `notebooks/week1_colab_train.ipynb` 按顺序执行：
  1. **环境与数据版本锁定**（记录 GPU、CUDA、ultralytics 版本与 HF commit SHA）；
  2. **母板 manifest 与可视化抽检**（核对原图与标注框位置）；
  3. **小批量冒烟训练**（如 3 epochs，验证无报错、无 OOM、能正常保存权重到 Google Drive）；
  4. **可续训完整基线**：`yolo11s.pt`，`imgsz=1024`，`epochs=100`（作为上限，`patience=30`），采用符合工业成像条件的轻量增强（谨慎使用强透视、MixUp 及会破坏走线结构的强 Mosaic）；
  5. **验证集锁定配置**：在 `val`（板 11）上确定置信度阈值、NMS 参数，并可对同一权重做 **整图 vs SAHI 切片** 推理消融对比（先按缩放后短边分桶分析漏检原因）。

## 任务 3：ONNX FP32 导出、一致性验收与冻结测试集评估
- [ ] 导出固定输入 `1024×1024` 的 FP32 ONNX：`pcb_yolo11s_best.onnx`（与 PyTorch 同一 checkpoint、同预处理 letterbox、同坐标解码与 NMS）。
- [ ] **先验收一致性，再测速度**：
  - 抽样比对 PyTorch 与 ONNX Runtime 的原始输出及最终框（坐标、类别、分数）；
  - 在冻结 `test` 集（板 `10`、`12`）上分别报告 **pooled AP**、**逐板 AP（Board 10 / Board 12）**，以及 `short`、`open_circuit` 在固定阈值下的 **Recall、漏检数（FN）与标注总数（GT）**，并对比 PyTorch vs ONNX 的 AP/Recall 差值。
- [ ] 将 `weights/pcb_yolo11s_best.pt` 与 `weights/pcb_yolo11s_best.onnx` 拉回本机。

## 任务 4：Windows 本机同硬件推理测速（严禁跨设备混比）
- [ ] 编写 `src/vision/benchmark_onnx.py` 在**同一台 Windows 笔记本**上独立测速（不把 Colab T4 与本机数据混算加速比）：
  - CPU 对 CPU（PyTorch CPU vs ONNX Runtime CPUExecutionProvider）；
  - GPU 对 GPU（PyTorch RTX 3050 vs ONNX Runtime CUDAExecutionProvider，若 CUDA EP 依赖受阻先交付完整 CPU 对照表）；
  - 预热（Warmup 10 次）与正式采样（100 次）分离，记录线程数、GPU `synchronize()` 同步方式、实际 Execution Provider；
  - 分别汇报 **纯模型调用耗时** 与 **单板端到端耗时**（明确预处理、设备拷贝与后处理口径），含均值、P95 与 FPS。

## 第 1 周验收标准
1. 有固定 revision 的 `board_disjoint_7_1_2` manifest 与可视化抽检记录；
2. 有可复现的 `pcb_yolo11s_best.pt` / `pcb_yolo11s_best.onnx` 及 **ONNX FP32 一致性验收报告**；
3. 有冻结测试集的 **pooled + 逐板指标表** 与 **本机同硬件性能对照表**；
4. 自己能脱口说出：“如何识别并阻断母板级泄漏？如何用同一台机器量化召回与延迟的取舍？为什么裸板验收看 IPC-A-600 / IPC-6012 而不是 IPC-A-610？”
