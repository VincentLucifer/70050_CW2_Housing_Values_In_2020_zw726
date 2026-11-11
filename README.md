**English** | [简体中文](README.zh-CN.md)

# 70050 Coursework 2: Predicting housing values in 2020

Imperial College London, 70050 Machine Learning.

Coursework 1: https://github.com/VincentLucifer/70050_CW1_Neural_Networks_zw726

Cross-attention is `CrossAttentionRegressor` in `housing/models.py`. With `dk = 64` and no LoRA or layer norm, the network has 17,089 trainable parameters (4,673 from the MLP and 12,416 from the projections). LoRA rank 4 leaves 6,217 trainable parameters. `scripts/check_setup.py` checks both counts and the 1990 network against `data/mlp_1990.json`.

## Setup

PyTorch, NumPy, pandas, matplotlib. This run used PyTorch 2.12.0+cpu. Seed is 0, set again before every model is built. Standardisation uses the training-split mean and population standard deviation (`ddof=0`), including the price. Reported MAE is in dollars, with dropout turned off. Full-batch Adam. The 1990 MLP used inside cross-attention is frozen and is standardised with the statistics in `mlp_1990.json`.

The 2020 test set is read only by:

```bash
python scripts/run_task1.py --stage a5
python scripts/run_task2.py test --tag final_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4
```

Each of those stops if its result file already exists.

## Task 1

Learning rate chosen from the fold-0 curves: `1e-4`. Epoch budget: 2000. Selected model, by lowest five-fold mean validation MAE: MAE loss, dropout 0.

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

`b1` and `b2` read `results/task1/selection.json`, which is written by the selection step from the A3 and A4 tables. A1 and A2 always train for 2000 epochs.

## Task 2

Same learning rate, loss and epoch budget as Task 1. Fold 0 was used to compare regularisers. Five-fold CV was used for the architecture comparison and the ablation. Dropout on hidden units is inverted dropout. Dropout on `W_Q`, `W_K`, `W_V` is inverted dropout on the entries of the effective weight. Dropout on attention weights zeroes entries of `a_ij` and renormalises each row. LoRA matrices `B` start at zero and `W0` is frozen.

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

Figures are under `figures/`. Numbers and the curves are under `results/`. `results/summary.md` lists the validation and test MAE used in the report.
