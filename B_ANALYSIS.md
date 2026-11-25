# B 分析程序使用说明

`b_analysis.py` 同时计算增强范围内外的预测鲁棒性和中间特征变化。它接收已有模型和测试数据，不训练模型，也不会自动下载数据。已按正式题目第 2–3 页及组内 B 分工重新核对范围；真实实验和学校内核运行仍待完成。

## 无数据下载的演示

在具有项目依赖的环境、仓库根目录运行：

```sh
python b_analysis.py demo --padding mean --output analysis/demo.json
```

该命令使用随机初始化的小模型和四个合成输入，生成 JSON、`demo_prediction.csv`、`demo_features.csv`。结果明确标为 `synthetic_demo`，没有训练，也不代表研究发现。演示报告不能传入多种子实验汇总。

## 评估已有训练权重

命令行读取现有结果 JSON 的 `settings` 和对应权重。下面使用仓库已有的一轮基线，仅说明接口；它不是完整四条件实验，且要求本地已有公开基准测试数据：

```sh
python b_analysis.py run \
  --result results/max_noaug_d3_lr0.05_e1_seed0.json \
  --checkpoint results/max_noaug_d3_lr0.05_e1_seed0.pt \
  --data-root data \
  --padding mean \
  --output analysis/max_noaug_seed0.json
```

`--padding` 必须显式选择：`mean` 表示归一化后零填充，`black` 表示每通道填入 `-mean/std`。它们对应不同的输入边界协议，正式实验应采用 C／D 最终确认的设置。程序复用共享平移函数的几何操作，未改动其原有实现。

默认检查距离 0 到 8，包含 5 和 7。可以用 `--ks` 显式指定距离，用 `--max-batches` 限制诊断批数，用 `--device` 指定设备。样本数量、样本指纹、训练增强幅度、所用位移与填边值均进入报告；不应把只评估部分批次的结果描述成完整测试集评估。

`run` 使用测试数据构造函数的 `download=False`，数据缺失会报错，不会悄悄下载或返回成功报告。输出路径已经存在时也会报错，保留原文件。

## 与训练／验证接口分离

直接调用接口是：

```python
import b_analysis

specs = b_analysis.poolnet_layer_specs(model)
report = b_analysis.analyse_shifts(
    model, test_loader,
    training_shift=augmentation_range,
    fill=normalized_padding_value,
    layer_specs=specs,
)
```

其中 `model`、`test_loader`、`augmentation_range` 和 `normalized_padding_value` 是调用方实际提供的模型、测试加载器、训练增强范围和归一化填边值。此接口不调用 `get_loaders()`，C 把它改成训练／验证／测试三个加载器时，不需要改动分析核心。

已检查 C 的 `c-augmentation` 分支提交 `c091b359f963934dde716c8a03a17da12dbd35ad`：它已加入三个加载器。分析依赖的模型、池化、测试预处理和平移几何与当前 B 组件一致；针对 C 版本的独立兼容检查记录在 `B_ANALYSIS_C_COMPAT_LOG.txt`。

当前模型每块下采样前后各记录一处特征。自动网格推导只接受已检查的模型结构；结构改变时会要求显式提供 `LayerSpec(name, stride, receptive_field, offset)`，不会猜测新结构的空间对应关系。用这种方式可从 Python 接口适配 A 后续提供的其他模型。

## 输出如何解释

`prediction.csv` 每行是一种距离和方向，保留平移后准确率、预测一致率、是否超出训练增强范围和样本数。准确率对照真实标签，一致率对照原图预测，两者分别报告。

`features.csv` 每层、每距离、每方向有三种范围：`raw` 是原位置比较；`aligned` 是按整数特征格位移对齐后的共同区域；`interior` 进一步仅保留理论感受野完全落在原始和移动后有效图像内容内的位置。

为了让两种池化的 `interior` 指标在同一片位置上比较，默认使用两种结构中较大的感受野作为共同保守边界。报告分别保存实际 `receptive_field` 和裁剪用的 `interior_field`；不同裁剪边界的报告不能混合汇总，避免把裁得更多误认为特征更稳定。

特征指标先逐图计算再平均：余弦距离，以及对称相对 L2 距离 `norm(a-b)/(norm(a)+norm(b))`。两个全零特征的距离定义为零；一个为零另一个不为零时，余弦距离和对称相对 L2 均为 1。对称相对 L2 在 0 到 1 之间，余弦距离在 0 到 2 之间。

位移不能整除该层累计步长时，`aligned`／`interior` 标记 `fractional_grid`；没有共同区域时标记 `no_overlap`；没有无边界支持时标记 `no_interior`。这几类指标在 JSON 中为 `null`、CSV 中为空白，绝不当成零误差。当前版本不计算需要额外插值约定的非整格对齐距离。

当前三块模型最深层感受野为普通分支 36、抗混叠分支 50，均超过 32 像素输入。程序会保留这一层的原位置与可用的共同区域比较，同时把不存在的无边界比较标为空值。

## 多种子汇总

将实际运行生成的报告作为 `--inputs` 传给汇总命令。每个提交的条件至少三个不同种子；普通与抗混叠配对比较须具有相同种子编号。例如已经有下列三个实际基线报告时：

```sh
python b_analysis.py summarise \
  --inputs analysis/max_noaug_seed0.json analysis/max_noaug_seed1.json analysis/max_noaug_seed2.json \
  --output analysis/baseline_summary.json
```

一个条件也可汇总；缺失的其他条件不会凭空补出。提供四条件报告后，程序先在每个模型内平均方向，再计算跨种子的均值、样本标准差，以及同增强条件下抗混叠减普通分支的配对差值。数据指纹、评估协议、空间网格或模型宽度／深度／训练长度不一致时拒绝混合汇总。各条件学习率可以按题目要求分别调优。

样本标准差用于描述种子波动，不能直接当作显著性检验。四个方向不是四次独立训练；报告的四条件齐备标记也不代表作业已经完成或模型已经充分训练。

配对差值统一计算为抗混叠减普通分支：准确率／一致率差值为正表示数值更高，特征距离差值为负表示距离更小，不能统一把正数解释为改善。

## 验证与交接

运行 `python -m unittest discover -s tests -v` 检查组件与分析程序。新测试包括手算指标、常数分类器、输入填边、整数对齐、非整格拒绝、有效边界支持、零特征、模型状态与 hook 清理、样本指纹、种子统计、缺失值及命令行运行。实际结果见 `B_ANALYSIS_TEST_LOG.txt` 与 `B_ANALYSIS_TEST_SUMMARY.json`。

需团队确认的输入见 `B_TEAM_HANDOFF.txt`。正式结论仍需四条件训练产物；关键分析代码及解释也需要整合进实验笔记本，单独导入工具模块不能替代正式题目的笔记本要求。
