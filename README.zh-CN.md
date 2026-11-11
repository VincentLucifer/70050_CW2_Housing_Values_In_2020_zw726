[English](README.md) | **简体中文**

# 70050 课程作业 2：预测 2020 年房价

帝国理工学院，70050 机器学习。

课程作业 1：https://github.com/VincentLucifer/70050_CW1_Neural_Networks_zw726

Cross-attention 在 `housing/models.py` 的 `CrossAttentionRegressor`。`dk = 64`、不用 LoRA、也不加 layer norm 时，可训练参数是 17,089 个（MLP 占 4,673，三个投影占 12,416）。LoRA rank 4 时，还在更新的参数是 6,217 个。`scripts/check_setup.py` 会核对这两个数，并把 1990 网络和 `data/mlp_1990.json` 对一遍。

## 环境

需要 PyTorch、NumPy、pandas、matplotlib。这次跑实验用的是 PyTorch 2.12.0+cpu。随机种子是 0，每次新建模型之前都会重新设一次。标准化用当前训练子集的均值和总体标准差（`ddof=0`），房价也一样。报告里的 MAE 是美元，而且是关掉 dropout 之后算的。优化器是全批量 Adam。Attention 里用到的 1990 MLP 权重冻结，标准化用 `mlp_1990.json` 里的统计量。

2020 测试集只在下面两条命令里读：

```bash
python scripts/run_task1.py --stage a5
python scripts/run_task2.py test --tag final_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4
```

结果文件已经在的话，对应命令会停下来，不会再评一次。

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

`b1` 和 `b2` 读的是 `results/task1/selection.json`。这个文件由 A3、A4 的表选出设置之后写出来。A1 和 A2 固定训练 2000 个 epoch。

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

图在 `figures/`。数字和曲线在 `results/`。`results/summary.md` 里是报告用到的验证 MAE 和测试 MAE。
