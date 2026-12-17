# 仓库文件说明

从 nuctaper/pipeline.py 的 Predictor 开始读推理流程。训练从 nuctaper/__main__.py 的 train 和 fit 分支进入。

## 项目与说明

| 文件 | 用途 |
| --- | --- |
| [README.md](../README.md) | GitHub 英文首页，含安装、三折训练、评估、推理命令和主要结果。 |
| [README.zh-CN.md](../README.zh-CN.md) | 中文入门，说明运行顺序和输出含义。 |
| [pyproject.toml](../pyproject.toml) | 指定包名、Python 版本、依赖和 nuctaper 命令入口。安装以此文件为准。 |
| [.gitignore](../.gitignore) | 排除数据集、权重、运行目录、访问凭据和本地开发缓存。 |
| [.gitattributes](../.gitattributes) | 统一文本换行，减少跨平台差异。 |
| [.github/workflows/test.yml](../.github/workflows/test.yml) | 推送和拉取请求时在 Ubuntu CPU 环境安装项目并运行测试。 |
| [docs/files.zh-CN.md](files.zh-CN.md) | 本文件，列出仓库内各文件的职责。 |
| [docs/provenance.md](provenance.md) | 交代 CellViT、DINO、HIPT、HoVer-Net 和 PanNuke 的来源。 |
| [docs/checkpoints.md](checkpoints.md) | 说明权重字段、同折配对和历史权重转换。 |

## 模型与训练

| 文件 | 用途 |
| --- | --- |
| [nuctaper/__init__.py](../nuctaper/__init__.py) | 标识 Python 包，导入时不加载模型。 |
| [nuctaper/__main__.py](../nuctaper/__main__.py) | 解析 prepare、train、fit、evaluate、predict 五个命令，检查路径和设备。 |
| [nuctaper/data.py](../nuctaper/data.py) | 转换 PanNuke 多通道标签，读取图像、实例、类型并分配三折索引。 |
| [nuctaper/model.py](../nuctaper/model.py) | 实现 ViT 编码器、共享解码器、前景、HV 和像素类型头。保留旧权重兼容字段。 |
| [nuctaper/geometry.py](../nuctaper/geometry.py) | 从前景和 HV 生成种子，通过 3×3 开运算和分水岭获得候选实例。 |
| [nuctaper/training.py](../nuctaper/training.py) | 加载 DINO，生成 HV 目标，训练教师和学生，缓存双视图一致的伪前景并处理训练断点。 |
| [nuctaper/fitting.py](../nuctaper/fitting.py) | 从标注图收集候选和真实核，拟合类型与质量头，计算参考面积和计数先验，打包推理参数。 |
| [nuctaper/fit_scr.py](../nuctaper/fit_scr.py) | 构造双向轮廓扰动，匹配预测核和真实核，训练径向位移回归器。 |
| [nuctaper/scr.py](../nuctaper/scr.py) | 实现 24 条射线、41 维轮廓特征、721 参数回归器和像素增删提议。 |
| [nuctaper/readout.py](../nuctaper/readout.py) | 池化核特征，计算分类与质量分数，应用面积偏置和轮廓更新，处理像素冲突及连通性。 |
| [nuctaper/pipeline.py](../nuctaper/pipeline.py) | 串联共享模型、分水岭和实例读出，执行批量推理和折内评估。 |
| [nuctaper/metrics.py](../nuctaper/metrics.py) | 按 IoU 大于 0.5 匹配实例，计算 bPQ、mPQ、逐类 PQ 和几何计数。 |

## 配置、复核和结果

| 文件 | 用途 |
| --- | --- |
| [configs/fold1.json](../configs/fold1.json) | 训练折 1，测试折 3，133 张标注图。 |
| [configs/fold2.json](../configs/fold2.json) | 训练折 2，测试折 1，126 张标注图。 |
| [configs/fold3.json](../configs/fold3.json) | 训练折 3，测试折 2，136 张标注图。 |
| [scripts/aggregate.py](../scripts/aggregate.py) | 检查三折测试集大小和运行模式，平均 PQ 并汇总匹配数和误报数。 |
| [scripts/benchmark.py](../scripts/benchmark.py) | 使用预加载图块，测量含后处理的每图耗时，支持批量 1 和 8。 |
| [scripts/pack_heads.py](../scripts/pack_heads.py) | 将同折的 fit.pth 与 regular.pth 合成新版 heads.pth。新训练无需转换。 |
| [tests/test_core.py](../tests/test_core.py) | 检查划分、标签、分水岭、网络输出、SCR 和统计汇总等行为。 |
| [results/accuracy.csv](../results/accuracy.csv) | 保存论文 5% 标注下三折及平均成绩，包含开关 SCR 两种模式。fold 表示训练折。 |
| [scripts/paired_budget.py](../scripts/paired_budget.py) | 在相同输入和更新次数下运行 50% 与 100% 的训练、拟合、评估和三折汇总。 |
| [tests/test_budget.py](../tests/test_budget.py) | 核查嵌套标注划分、全监督入口、配对批次、前景缓存以及跨折汇总。 |
