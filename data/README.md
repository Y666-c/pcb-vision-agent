# PCB 数据集说明与防泄漏划分规范

## 1. 数据来源与固定版本
- **原始数据集**：PKU-Market-PCB（北京大学人机交互机器人开放实验室，[arXiv:1901.08204](https://arxiv.org/abs/1901.08204)），为 6 类裸板（Bare PCB）合成外观缺陷数据（`missing_hole`、`mouse_bite`、`open_circuit`、`short`、`spur`、`spurious_copper`）。
- **固定拉取源**：Hugging Face [`KeenForgeAI/PKU-Market-PCB-corrected`](https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected)，锁定不可变 commit SHA：
  `db5480263c692b04c682548fa3af6ce46ba0b626`（693 张唯一正位高清图，2,953 个标注框，含逐框校验一致的 YOLO TXT 与 VOC XML 标注）。
- **许可说明**：上游原始图像与标注未声明明确许可证，因此本仓库仅提交代码、复现脚本与划分 manifest，不直接分发原始图像。

## 2. 为什么必须按“母板 ID”三划分（`board_disjoint_7_1_2`）
693 张图全部由 **10 块原始 PCB 母板**（`01, 04, 05, 06, 07, 08, 09, 10, 11, 12`）叠加合成缺陷生成，同板背景重合度 > 99.9%。上游默认随机划分把 10 块板同时放进 `train` 与 `val`（100% 底板级泄漏）。

本项目在修正版 7 块训练板（541 张）的基础上，通过 `src/vision/prepare_dataset.py` 构建严格母板不重叠的 **`board_disjoint_7_1_2`** 三划分（代码内用断言保证三集交集为空）：
- `train`：底板 `01, 04, 05, 06, 07, 08, 09`（541 张，78.1%）
- `val`：底板 `11`（60 张，8.7%，6 类严格均衡各 10 张；所有阈值、增强与切片参数仅在此锁定）
- `test`：底板 `10, 12`（92 张，13.3%，2 块完全未见的新母板；参数冻结后报告汇总与逐板指标）

（脚本另保留备选 `ratio811` 预设：573 / 60 / 60。）

## 3. 一键拉取与校验命令
```bash
python src/vision/prepare_dataset.py --preset board_disjoint_7_1_2 --verify-images
```
运行后会在 `data/yolo/` 生成标准 YOLO 目录，在 `data/splits/` 生成划分清单与包含逐板统计的 `split_summary.json`，并在 `data/dataset.yaml` 生成配置文件。
