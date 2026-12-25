[English](README.md) | **简体中文**

# 70050 课程作业 2：预测 2020 年房价

帝国理工学院，70050 机器学习。

2020 年的训练集只有 500 条记录。引入 1990 年的住房数据，能否让房价预测更准确？在本次测试中，单独训练的 MLP 平均绝对误差更低，为 **162,687 美元**。使用 LoRA（秩为 4）的交叉注意力模型为 **165,214 美元**。

**成绩 96/100** · [老师批改版（含评语）](report/zw726.pdf) · [原始报告](submission/70050_Housing_Values_in_2020.pdf) · [作业要求](docs/70050_5_spec.pdf) · [提交压缩包](submission/70050_CW2_zw726_submission.zip)

[课程作业 1](https://github.com/VincentLucifer/70050_CW1_Neural_Networks_zw726)

## 项目导航

- 查看实验结果可从[图表](outputs/figures/)和[指标与训练曲线](outputs/results/)开始。
- 复现实验时，在仓库根目录运行 [scripts/](scripts/) 中的脚本。模型和训练代码在 [housing/](housing/)，数据和预训练权重在 [data/](data/)。
- [report/](report/) 包含老师批改版、LaTeX 源文件和编译后的报告。[submission/](submission/) 保留原始提交的报告和 ZIP 压缩包。

## 环境

报告中的数字都是在学校实验室虚拟机上跑出来的，使用的是课程环境 `/vol/lab/ml/mlvenv`。助教也在同一环境里检查代码。在实验室机器上激活这个环境，不要再往里面装另一份 PyTorch。

```bash
source /vol/lab/ml/mlvenv/bin/activate
```

这个环境是 Python 3.14.4、PyTorch 2.14.1+cu130、NumPy 2.5.3、pandas 3.0.6、matplotlib 3.11.2。实验室虚拟机上能看见的显卡是 GTX 1050 Ti。这份 PyTorch 没有对应的核，所以 `get_device()` 使用 CPU，下面的数字来自这次 CPU 运行。

`requirements.txt` 列出的是这四个包的同样版本，给没有实验室环境的机器用：

```bash
pip install -r requirements.txt
```

随机种子是 0，每次新建模型之前都会重新设一次。标准化用当前训练子集的均值和总体标准差（`ddof=0`），房价也一样。报告里的 MAE 是美元，而且是关掉 dropout 之后算的。优化器是全批量 Adam。Attention 里用到的 1990 MLP 权重冻结，标准化用 `mlp_1990.json` 里的统计量。

2020 测试集只在下面两条命令里读：

```bash
python scripts/run_task1.py --stage a5
python scripts/run_task2.py test --tag final_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4
```

再跑一次会覆盖原来的结果文件。

## 代码

Cross-attention 在 `housing/models.py` 的 `CrossAttentionRegressor`。`dk = 64`、不用 LoRA、也不加 layer norm 时，可训练参数是 17,089 个（MLP 占 4,673，三个投影占 12,416）。LoRA rank 4 时，还在更新的参数是 6,217 个。`scripts/check_setup.py` 会核对这两个数，并把 1990 网络和 `data/mlp_1990.json` 对一遍。

库在 `housing/`。脚本之间不互相 import。箭头表示“导入”。

```mermaid
flowchart TB
  data["housing/data.py"]
  models["housing/models.py"]
  io["housing/result_files.py"]
  plots["housing/plots.py"]
  records["housing/records_1990.py"]
  training["housing/training.py"]

  records --> data
  records --> models
  training --> data
  training --> models

  check["scripts/check_setup.py"]
  task1["scripts/run_task1.py"]
  task2["scripts/run_task2.py"]
  redraw["scripts/redraw_report_figures.py"]
  redraw_bars["scripts/redraw_mse_vs_mae.py"]
  bars["scripts/plot_cv_bars.py"]
  budget["scripts/check_a4_budget.py"]

  check --> data
  check --> models
  check --> records
  check --> training
  task1 --> data
  task1 --> models
  task1 --> training
  task1 --> io
  task1 --> plots
  task2 --> data
  task2 --> records
  task2 --> training
  task2 --> io
  task2 --> plots
  redraw --> io
  redraw --> plots
  redraw_bars --> io
  redraw_bars --> plots
  bars --> plots
  budget --> data
  budget --> training
```

`housing/__init__.py` 只是包的标记。`scripts/summarise_task2.py` 不导入 `housing`，只读 `outputs/results/task2/*.json`，打印 fold 0 上验证误差最低的 epoch。

| 文件 | 做什么 | 导入本仓库里的谁 |
| --- | --- | --- |
| `housing/data.py` | 读三张表，沿用给定的折，用 `ddof=0` 标准化，并生成经纬度与房价的傅里叶编码。 | 无 |
| `housing/models.py` | Task 1 的 MLP、LoRA 投影，以及 `CrossAttentionRegressor`。 | 无 |
| `housing/records_1990.py` | 用冻结的 1990 网络跑完全部 20,640 套房，留给 attention 查找。 | `data`、`models` |
| `housing/training.py` | 一个折上的全批量 Adam。美元 MAE 在 `eval` 模式下记录。 | `data`、`models` |
| `housing/result_files.py` | 读写结果 JSON。非有限数写成 `null`。 | 无 |
| `housing/plots.py` | 每张图存成 png 和 pdf。 | 无 |
| `scripts/check_setup.py` | 核对 1990 加载和 17,089 个参数。不读测试集。 | `data`、`models`、`records_1990`、`training` |
| `scripts/run_task1.py` | Task 1A 和 1B。只有 `--stage a5` 读测试集。 | `data`、`models`、`training`、`result_files`、`plots` |
| `scripts/run_task2.py` | Task 2 的 `fit`、`ablation`、`test` 和 `compare`。`test` 只评一次测试集。 | `data`、`records_1990`、`training`、`result_files`、`plots` |
| `scripts/redraw_report_figures.py` | 用已保存的曲线重画报告里的图，不训练。 | `result_files`、`plots` |
| `scripts/redraw_mse_vs_mae.py` | 用已保存的交叉验证表重画 MSE 与 MAE 的柱状图。 | `result_files`、`plots` |
| `scripts/plot_cv_bars.py` | 用交叉验证的数画 `2c_cv.png` 和 `2d_ablation.png`。 | `plots` |
| `scripts/check_a4_budget.py` | 单线程 CPU 上比较五折 L1 dropout 实验的第 2000、4000 轮，单独保存诊断结果，不读测试集。 | `data`、`training` |
| `scripts/summarise_task2.py` | 对每个已保存的 Task 2 运行，打印 fold 0 上验证最好的 epoch。 | 无 |

## Task 1

学习率是按 fold 0 的曲线定的：`1e-4`。训练预算 2000 个 epoch。按五折平均验证 MAE 最低选出的模型是：MAE 损失，dropout 0。

```bash
# 加载检查：1990 网络、参数量、给定的折。不读测试集。
python scripts/check_setup.py

# 1A.1：fold 0 做验证，1–4 做训练。MSE，比较一组学习率。固定 2000 个 epoch。
python scripts/run_task1.py --stage a1

# 1A.2：还是 fold 0 和 MSE，学习率用上面选定的 1e-4。只改两个隐藏层的 dropout。
# 默认 --dropout-grid 是 0,0.1,0.2,0.5,0.9（0.9 用来看欠拟合）。
python scripts/run_task1.py --stage a2 --lr 1e-4

# 1A.3：五折。损失仍是 MSE，用同一学习率和 2000 个 epoch 调 dropout。
python scripts/run_task1.py --stage a3 --lr 1e-4 --epochs 2000

# 1A.4：损失换成标准化房价的 MAE，dropout 再用五折调一遍。其余设置和 1A.3 相同。
python scripts/run_task1.py --stage a4 --lr 1e-4 --epochs 2000

# 1B.1：1990 权重不动，只把标准化换成该折外面 400 条的均值和标准差。没有梯度。
python scripts/run_task1.py --stage b1

# 1B.2：迁移初始化与默认初始化都进行五折交叉验证，其他训练设置保持一致。
python scripts/run_task1.py --stage b2

# 1A.5：用全部 500 条重算均值和标准差，训练选定的模型，在测试集上覆盖一次 MAE。
python scripts/run_task1.py --stage a5
```

`b1` 和 `b2` 读的是 `outputs/results/task1/selection.json`，里面是已经选定的学习率、轮数、损失和 dropout。上面的 `a3`、`a4` 只写各自的交叉验证表，不更新这个文件。要按这两张表重新选出设置并写上，用 `python scripts/run_task1.py --stage after-a1 --lr 1e-4 --epochs 2000`，它会接着跑 1A.2 到 1B.2。A1 和 A2 固定训练 2000 个 epoch。

A4 的额外预算检查不会修改 `selection.json` 或正式的 2000 轮结果。该检查使用 seed 0、单线程 CPU，重复五折 L1 dropout 实验，记录第 2000 和 4000 轮：

```bash
python scripts/check_a4_budget.py
```

结果保存到 `outputs/results/diagnostics/a4_budget_check.json`。第 2000 轮的五折均值与原结果均相差不到 $10；第 4000 轮仍是 dropout 0 最好，平均 MAE 为 $157,466。这只检查了一个 seed 下的预算敏感性，没有证明最佳停止轮数。

## Task 2

Task 2 的评分看的是怎么探索、怎么分析和怎么呈现，不是最低 MAE。A、B 两部分只用 fold 0，不需要交叉验证。实验要有方向，不要做无目标的大网格搜索。

先在 fold 0 上用 400 个 epoch 比较 `1e-5`、`1e-4` 和 `1e-3`。随后保留的学习率、损失和统一训练预算与 Task 1 相同：`1e-4`、MAE、2000。2000 轮用于固定预算比较，并非所有配置各自的最佳停止点。下面三条探查命令使用 400 轮，其余主要比较使用 2000 轮，表里写的是该 tag 实际训练的模型。不写 `--folds` 时只用 fold 0；`--folds all` 才是五折。结果写到 `outputs/results/task2/<tag>.json`，再跑会覆盖。

隐藏层的 dropout 是 inverted dropout。`W_Q`、`W_K`、`W_V` 上的 dropout 是对有效权重的每个元素做 inverted dropout。Attention 权重上的 dropout 会把 `a_ij` 的一些项置零，再按行重新归一。LoRA 的 `B` 从全 0 开始，`W0` 冻结。

| 小问 | tag | 模型 |
| --- | --- | --- |
| 2A.2 | `a2_baseline` | 完整 attention，不用 dropout，也不用 LoRA |
| 2A.3 | `a3_hidden_0.1`、`a3_hidden_0.5` | 完整 attention，两个隐藏层的 dropout 为 0.1 或 0.5 |
| 2A.3 | `a3_proj_0.1` | 完整 attention，三个投影矩阵的元素 dropout 为 0.1 |
| 2A.3 | `a3_attn_0.1` | 完整 attention，attention 权重的 dropout 为 0.1 |
| 2A.4 | `a4_lora` | 三个投影用 LoRA rank 4 |
| 2A.4 | `a4_lora_proj` | LoRA rank 4，投影矩阵的元素 dropout 为 0.1 |
| 2B.1 | `b1_transfer` | 完整 attention，MLP 从 1990 权重开始 |
| 2B.2 | `b2_transfer_lora` | LoRA rank 4，MLP 从 1990 权重开始 |
| 2B.2 | `b2_transfer_lora_proj` | LoRA rank 4，1990 初始化，投影 dropout 为 0.1 |
| 2C | `cv_lora` | LoRA rank 4，五折 |
| 2C | `cv_lora_fourier` | 五折的 LoRA rank 4，1990 房价是 64 维傅里叶编码 |
| 2C | `cv_lora_ln` | 五折的 LoRA rank 4，隐藏状态和位置编码先做 LayerNorm 再相加 |
| 2D | `cv_attn` | 完整 attention，不用 LoRA，五折 |
| 2D | `final_lora`（`test`） | 用全部 500 条训练 LoRA rank 4，并在测试集上记 MAE |

```bash
# 有明确方向的学习率探查，不读取测试集。
python scripts/run_task2.py fit --tag probe_1e-5 --lr 1e-5 --epochs 400 --loss mae
python scripts/run_task2.py fit --tag probe_1e-4 --lr 1e-4 --epochs 400 --loss mae
python scripts/run_task2.py fit --tag probe_1e-3 --lr 1e-3 --epochs 400 --loss mae

python scripts/run_task2.py fit --tag a2_baseline --lr 1e-4 --epochs 2000 --loss mae
python scripts/run_task2.py fit --tag a3_hidden_0.1 --lr 1e-4 --epochs 2000 --loss mae --hidden-dropout 0.1
python scripts/run_task2.py fit --tag a3_hidden_0.5 --lr 1e-4 --epochs 2000 --loss mae --hidden-dropout 0.5
python scripts/run_task2.py fit --tag a3_proj_0.1 --lr 1e-4 --epochs 2000 --loss mae --proj-dropout 0.1
python scripts/run_task2.py fit --tag a3_attn_0.1 --lr 1e-4 --epochs 2000 --loss mae --attn-dropout 0.1
python scripts/run_task2.py fit --tag a4_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4
python scripts/run_task2.py fit --tag a4_lora_proj --lr 1e-4 --epochs 2000 --loss mae --lora 4 --proj-dropout 0.1
python scripts/run_task2.py fit --tag b1_transfer --lr 1e-4 --epochs 2000 --loss mae --transfer
python scripts/run_task2.py fit --tag b2_transfer_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4 --transfer
python scripts/run_task2.py fit --tag b2_transfer_lora_proj --lr 1e-4 --epochs 2000 --loss mae --lora 4 --proj-dropout 0.1 --transfer
python scripts/run_task2.py fit --tag cv_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4 --folds all
python scripts/run_task2.py fit --tag cv_lora_fourier --lr 1e-4 --epochs 2000 --loss mae --lora 4 --price-fourier --folds all
python scripts/run_task2.py fit --tag cv_lora_ln --lr 1e-4 --epochs 2000 --loss mae --lora 4 --layer-norm --folds all
python scripts/run_task2.py fit --tag cv_attn --lr 1e-4 --epochs 2000 --loss mae --folds all
python scripts/run_task2.py test --tag final_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4
```

报告里的图是用这些已经保存的曲线重画的，不会再训练。`compare` 的图例是运行标签。报告里用的是 `hidden 0.1`、`projection 0.1` 这种名字。

```bash
python scripts/redraw_report_figures.py
```

图在 `outputs/figures/`。数字和曲线在 `outputs/results/`。LaTeX 实际插入的副本仍在 `report/figures/`。

## 结果

MAE 的单位是美元。± 是五折的样本标准差。交叉验证的数是第 2000 个 epoch 的验证 MAE。完整的表在 `outputs/results/summary.md`。

Task 1 保留的设置是学习率 `1e-4`、2000 个 epoch、MAE 损失、dropout 0。五折交叉验证是 158227 ± 12138。用全部 500 条训练后，测试 MAE 是 162687。

矩匹配是 207049 ± 12189。用 1990 权重微调是 183638 ± 16902，高于同样设置下从头训练的 MLP。

在固定训练预算下，rank-4 LoRA 的五折平均 MAE 低于完整 attention，但整体表现最好的仍是普通 MLP。五折交叉验证：

| 模型 | 交叉验证 MAE |
| --- | ---: |
| Task 1 MLP | 158227 ± 12138 |
| LoRA rank 4 | 163503 ± 15508 |
| LoRA + 房价傅里叶编码 | 176596 ± 10442 |
| LoRA + layer norm | 176419 ± 16720 |
| 完整 attention，不用 LoRA | 194613 ± 10668 |

房价傅里叶编码和层归一化均未降低五折平均 MAE，因此都未保留。折间标准差描述不同划分的波动，其区间是否重叠不是统计显著性检验。保留的注意力组合是 cross-attention + rank-4 LoRA，不使用迁移初始化或 dropout。消融路径先移除 LoRA，再移除 cross-attention，恢复 Task 1A MLP；每行使用相同折划分及训练设置。测试集上，LoRA attention 的 MAE 为 165214，整体 CV 最优的 Task 1A MLP 为 162687。


## 报告

报告源文件为 [`report/main.tex`](report/main.tex)，编译后的报告为 [`report/main.pdf`](report/main.pdf)，[`report/overleaf-ready.zip`](report/overleaf-ready.zip) 包含 Overleaf 所需的 LaTeX 源文件和图片。

本地安装 LaTeX 后，可执行：

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

重画图片不会自动重新编译 PDF，也不会更新 Overleaf 压缩包。修改正文或图片后，需要重新编译，并在分享前更新压缩包。
