# 旧版视觉流程与实验归档

这个目录保存早期视觉处理流程、参数优化实验，以及相关的中间输出。它们不再是当前可复现主流程的一部分，保留在这里主要用于回溯算法演进和对比实验。

## 当前主流程

当前推荐流程已经迁移到仓库根目录下的监督式角点模型和批处理脚本：

```text
SVG pieces
-> shuffle_puzzle_svg.py
-> puzzle_cutting.py
-> run.py
-> prepare_edge_json.py
-> match_edge_scores.py
-> global_assembly.py / global_assembly_large.py
-> simulation/
```

## 文件说明

- `vision_pre.py`
  - 旧版基于规则和几何启发式的轮廓、角点、边提取主脚本。
  - 后期加入了大量调参逻辑，文件较大，职责混合。

- `vision_pre_new.py`
  - 对旧版 `vision_pre.py` 的局部重写或实验分支。
  - 没有成为稳定入口。

- `vision_pre_copy.py`
  - `vision_pre.py` 的历史副本，用于保留某个实验阶段的实现。

- `vision_preprocessing.py`
  - 早期预处理和边提取流程。
  - 包含轮廓清理、角点检测、边分段等逻辑。

- `vision_preprocessing2.py`
  - `vision_preprocessing.py` 的实验变体。

- `vision_preprocessing_copy.py`
  - `vision_preprocessing.py` 的历史副本。

- `vision_algorithm.ipynb`
  - 早期视觉算法 notebook，用于交互式探索和可视化。

- `batch_corner_optimize.py`
  - 基于 `vision_pre.py` 的批量角点参数搜索脚本。
  - 输入默认依赖旧的 JPG piece 目录，输出到 `batch_opt_results/`。

- `shuffle_puzzle_pieces.py`
  - 旧版 JPG piece shuffle 工具。
  - 当前 SVG 主流程使用 `shuffle_puzzle_svg.py`。

- `batch_opt_results/`
  - `batch_corner_optimize.py` 的实验输出，包括角点 overlay、edge JSON 和 summary。

- `batch_puzzle/`
  - 旧版批处理实验输出。

- `puzzle_pieces_output3/`
  - 旧版视觉流程使用的 JPG piece 输入或中间数据。

- `puzzle_corner/`
  - 旧版角点输出目录。

- `puzzle_corner_v3_piece_010.png`
  - 单张旧版角点调试图。

## 不再作为主流程的原因

1. 规则式角点检测对局部噪声、边缘缺口、tab/blank 形状变化比较敏感。
2. 参数较多，依赖全局随机调参和局部 refinement，跨数据集稳定性不足。
3. 输出格式和当前 `run.py -> prepare_edge_json.py -> match_edge_scores.py` 的主流程不完全一致。
4. 文件之间存在多个 copy / variant，维护成本高，难以说明哪个版本是唯一权威实现。
5. 当前监督式模型 `corner_model_640.pkl` 加上 `run.py` 的推理流程更清晰，也更容易复现完整 pipeline。

因此，这些文件保留为 archive，不建议在新的实验或 GitHub README 中作为默认运行路径。
