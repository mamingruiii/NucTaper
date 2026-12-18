# NucTaper 中文说明

本仓库提供 PanNuke 五类核实例分割与分类的训练、预测、消融和评估代码。输入为 256 × 256 的 RGB 图块。完整模型默认使用 system_scr，关闭轮廓修正时使用 system。两种模式共用候选核、质量排序和类型预测。

[逐文件说明](docs/files.zh-CN.md) · [安装和完整训练命令](README.md) · [权重格式](docs/checkpoints.md) · [三折结果](results/accuracy.csv)

## Windows 快速检查

在仓库根目录打开 PowerShell，创建虚拟环境，并安装与机器匹配的 PyTorch。随后执行以下命令。

~~~powershell
python -m pip install -e .
python -m unittest discover -s tests -v
python -m nuctaper --help
~~~

## 复现实验

1. 按原始顺序准备三折 PanNuke 图像与掩膜，使用 prepare 转为逐图 NPZ。数据和权重需自行获取。
2. 使用 train 训练教师，缓存双视图一致的前景核心，再训练学生。若改变配置或数据，请使用新的输出目录。
3. 使用 fit 在同一折有标注训练图上拟合分类、质量与轮廓回归器。模型参数分别保存为 shared_ssl.pth 和 heads.pth。
4. 使用 evaluate 评估各折。几何匹配要求 IoU 严格大于 0.5。bPQ 按图块平均，mPQ 先按类累计再取均值。三折报告对各折等权平均。
5. 单图推理使用 predict。输出 inst 为实例编号，type_map 为类别图。0 是背景，1 至 5 依次为肿瘤、炎症、结缔、死亡和上皮核。

训练需要支持 BF16 的 CUDA 设备。CPU 可用于单元测试及预测。归档成绩来自论文实验，完整命令见英文首页。


## 标注预算对照

用同一配置的种子生成五档嵌套子集。训练、拟合和评估时传入相同的 --budget 参数，支持 5、10、25、50 和 100。省略该参数将沿用配置中的标注列表。

默认采样方式（`--protocol paper`）从标注集抽取图块，用未标注图块补足批次。未标注池为空时跳过教师训练和前景缓存。

固定采样方式（`--protocol paired`）每批从最小标注集抽取一个图块，从其余图块中抽取三个。各档使用相同的图块顺序和增强日程，密集监督只使用已标注图块。`--core on` 共享教师前景缓存，`--core off` 关闭该项监督。

[三折运行脚本](scripts/paired_budget.py) 覆盖全部预算。运行参数保存在各自的 `run.json`。详见[命令与配置](README.md#label-budget-experiments)。
