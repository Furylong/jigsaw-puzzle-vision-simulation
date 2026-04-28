# 补充材料

这个目录保存论文、展示、流程图和辅助说明材料。它们不是代码主流程的运行依赖，但可以作为项目背景、论文写作和结果展示的补充材料。

## 内容分类

- `*.pptx`
  - 早期项目汇报和论文图片整理文件。

- `*.pdf`
  - pipeline 流程图、论文图片导出或临时展示文档。

- `*.jpg`, `*.png`
  - 论文或展示中使用过的辅助图片。

- `THESIS_*.md`
  - 论文中关于视觉匹配、算法评估和重写段落的草稿或说明。

- `thesis_figures/`
  - 论文图表、生成图表脚本和临时图像资产。

- `Mecademic-Meca500-R3.robot`
  - 与机器人模型相关的补充资料。当前 MuJoCo 仿真主流程主要使用 `simulation/assets/` 下的 URDF、mesh 和配置。

- `drafts/`
  - 临时论文 review/export 文件，保留用于回溯，不建议作为最终文档引用。

## 与主流程的关系

这些材料不参与下面的代码执行链：

```text
SVG -> matching -> global assembly -> simulation execution
```

如果之后准备公开 GitHub，可以选择继续保留本目录作为 `supplementary_materials`，也可以只保留最终版图片和论文说明，删除临时草稿。
