[English](README.md) | **简体中文**

# 70050 课程作业 2：预测 2020 年房价

帝国理工学院，70050 机器学习。

课程作业 1：https://github.com/VincentLucifer/70050_CW1_Neural_Networks_zw726

Cross-attention 在 `housing/models.py` 的 `CrossAttentionRegressor`。`dk = 64`、不用 LoRA、也不加 layer norm 时，可训练参数是 17,089 个（MLP 占 4,673，三个投影占 12,416）。LoRA rank 4 时，还在更新的参数是 6,217 个。`scripts/check_setup.py` 会核对这两个数，并把 1990 网络和 `data/mlp_1990.json` 对一遍。

## 环境

助教在实验室环境 `/vol/lab/ml/mlvenv` 里检查代码。在实验室电脑上激活这个环境，不要再往里面装另一份 PyTorch。

```bash
source /vol/lab/ml/mlvenv/bin/activate
```

这个环境是 Python 3.14.4、PyTorch 2.14.1+cu130、NumPy 2.5.3、pandas 3.0.6、matplotlib 3.11.2。这台机器上能看见的显卡是 GTX 1050 Ti。这份 PyTorch 没有对应的核，所以 `get_device()` 使用 CPU，下面的数字来自这次 CPU 运行。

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

结果文件已经在的话，对应命令会停下来，不会再评一次。

## 代码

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
| `scripts/run_task2.py` | Task 2 的 `fit`、`test` 和 `compare`。`test` 只评一次测试集。 | `data`、`records_1990`、`training`、`result_files`、`plots` |
| `scripts/redraw_report_figures.py` | 用已保存的曲线重画报告里的图，不训练。 | `result_files`、`plots` |
| `scripts/redraw_mse_vs_mae.py` | 用已保存的交叉验证表重画 MSE 与 MAE 的柱状图。 | `result_files`、`plots` |
| `scripts/plot_cv_bars.py` | 用交叉验证的数画 `2c_cv.png` 和 `2d_ablation.png`。 | `plots` |
| `scripts/summarise_task2.py` | 对每个已保存的 Task 2 运行，打印 fold 0 上验证最好的 epoch。 | 无 |

## Task 1

学习率是按 fold 0 的曲线定的：`1e-4`。训练预算 2000 个 epoch。按五折平均验证 MAE 最低选出的模型是：MAE 损失，dropout 0。

```bash
python scripts/check_setup.py
python scripts/run_task1.py --stage a1
python scripts/run_task1.py --stage a2 --lr 1e-4
python scripts/run_task1.py --stage a3 --lr 1e-4 --epochs 2000
python scripts/run_task1.py --stage a4 --lr 1e-4 --epochs 2000
python scripts/run_task1.py --stage b1
python scripts/run_task1.py --stage b2
python scripts/run_task1.py --stage a5
```

`b1` 和 `b2` 读的是 `outputs/results/task1/selection.json`。这个文件由 A3、A4 的表选出设置之后写出来。A1 和 A2 固定训练 2000 个 epoch。

## Task 2

学习率、损失和 epoch 预算与 Task 1 相同。正则的比较用 fold 0。结构比较和消融用五折。隐藏层的 dropout 是 inverted dropout。`W_Q`、`W_K`、`W_V` 上的 dropout 是对有效权重的每个元素做 inverted dropout。Attention 权重上的 dropout 会把 `a_ij` 的一些项置零，再按行重新归一。LoRA 的 `B` 从全 0 开始，`W0` 冻结。

```bash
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

在 attention 模型内部，起作用的改动是 LoRA rank 4。五折交叉验证：

| 模型 | 交叉验证 MAE |
| --- | ---: |
| Task 1 MLP | 158227 ± 12138 |
| LoRA rank 4 | 163503 ± 15508 |
| LoRA + 房价傅里叶编码 | 176596 ± 10442 |
| LoRA + layer norm | 176419 ± 16720 |
| 完整 attention，不用 LoRA | 194613 ± 10668 |

房价傅里叶编码和 layer norm 的均值都高于 LoRA，但一个折的标准差仍和 LoRA 的区间重叠，所以两个改动都没有保留。测试集上，LoRA attention 是 165214，Task 1 MLP 是 162687。
