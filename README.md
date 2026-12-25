**English** | [简体中文](README.zh-CN.md)

# 70050 Coursework 2: Predicting housing values in 2020

Imperial College London, 70050 Machine Learning.

This project tests whether housing data from 1990 can improve price predictions with only 500 training examples from 2020. The standalone MLP achieved a lower test mean absolute error (**$162,687**) than cross-attention with rank-4 LoRA (**$165,214**).

**Mark 96/100** · [Marked report with feedback](report/zw726.pdf) · [Submitted report](submission/70050_Housing_Values_in_2020.pdf) · [Coursework brief](docs/70050_5_spec.pdf) · [Submission ZIP](submission/70050_CW2_zw726_submission.zip)

[Coursework 1](https://github.com/VincentLucifer/70050_CW1_Neural_Networks_zw726)

## Repository guide

- Explore the [figures](outputs/figures/) and [metrics and training curves](outputs/results/) to review the experiments.
- To reproduce the results, run the [scripts](scripts/) from the repository root. The [housing package](housing/) implements the models and training routines. [data/](data/) holds the datasets and pretrained weights.
- [report/](report/) contains the marked report, LaTeX source and compiled PDF. [submission/](submission/) holds the original submitted report and ZIP archive.

## Setup

All reported numbers were produced on a college lab virtual machine, using the course environment `/vol/lab/ml/mlvenv`. TAs check the code in that same environment. On a lab machine, activate it and do not install another PyTorch into it.

```bash
source /vol/lab/ml/mlvenv/bin/activate
```

That environment is Python 3.14.4, PyTorch 2.14.1+cu130, NumPy 2.5.3, pandas 3.0.6 and matplotlib 3.11.2. On the lab VM the visible GPU is a GTX 1050 Ti. This PyTorch build has no kernel for it, so `get_device()` uses the CPU, and the numbers below come from that CPU run.

`requirements.txt` lists those four packages for a machine that does not already have the lab environment:

```bash
pip install -r requirements.txt
```

Seed is 0, set again before every model is built. Standardisation uses the training-split mean and population standard deviation (`ddof=0`), including the price. Reported MAE is in dollars, with dropout turned off. Full-batch Adam. The 1990 MLP used inside cross-attention is frozen and is standardised with the statistics in `mlp_1990.json`.

The 2020 test set is read only by:

```bash
python scripts/run_task1.py --stage a5
python scripts/run_task2.py test --tag final_lora --lr 1e-4 --epochs 2000 --loss mae --lora 4
```

Running either command again overwrites its result file.

## Code

Cross-attention is `CrossAttentionRegressor` in `housing/models.py`. With `dk = 64` and no LoRA or layer norm, the network has 17,089 trainable parameters (4,673 from the MLP and 12,416 from the projections). LoRA rank 4 leaves 6,217 trainable parameters. `scripts/check_setup.py` checks both counts and the 1990 network against `data/mlp_1990.json`.

The library is `housing/`. The scripts do not import each other. An arrow means “imports”.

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

`housing/__init__.py` only marks the package. `scripts/summarise_task2.py` does not import `housing`; it reads `outputs/results/task2/*.json` and prints the best validation epoch.

| File | What it does | Imports from this repo |
| --- | --- | --- |
| `housing/data.py` | Loads the three tables, keeps the given folds, standardises with `ddof=0`, and builds the latitude, longitude and price Fourier codes. | none |
| `housing/models.py` | Task 1 MLP, LoRA projections, and `CrossAttentionRegressor`. | none |
| `housing/records_1990.py` | Runs the frozen 1990 MLP over all 20,640 houses and keeps the result for attention to look up. | `data`, `models` |
| `housing/training.py` | One full-batch Adam fold. Dollar MAE is recorded in `eval` mode. | `data`, `models` |
| `housing/result_files.py` | Reads and writes the result JSON. Non-finite numbers become `null`. | none |
| `housing/plots.py` | Saves each figure as png and pdf. | none |
| `scripts/check_setup.py` | Checks the 1990 load and the 17,089 parameter count. Does not read the test set. | `data`, `models`, `records_1990`, `training` |
| `scripts/run_task1.py` | Task 1A and 1B. Only `--stage a5` reads the test set. | `data`, `models`, `training`, `result_files`, `plots` |
| `scripts/run_task2.py` | Task 2 `fit`, `ablation`, `test` and `compare`. `test` reads the test set once. | `data`, `records_1990`, `training`, `result_files`, `plots` |
| `scripts/redraw_report_figures.py` | Redraws the report figures from saved curves. Does not train. | `result_files`, `plots` |
| `scripts/redraw_mse_vs_mae.py` | Redraws the MSE versus MAE bar chart from the saved cross-validation tables. | `result_files`, `plots` |
| `scripts/plot_cv_bars.py` | Draws `2c_cv.png` and `2d_ablation.png` from the cross-validation numbers. | `plots` |
| `scripts/check_a4_budget.py` | Repeats five-fold L1 dropout comparisons at epochs 2000 and 4000 on one CPU thread; saves separate diagnostics without reading the test set. | `data`, `training` |
| `scripts/summarise_task2.py` | Prints, for each saved Task 2 run, the best validation epoch on fold 0. | none |

## Task 1

Learning rate chosen from the fold-0 curves: `1e-4`. Epoch budget: 2000. Selected model, by lowest five-fold mean validation MAE: MAE loss, dropout 0.

```bash
# Loading check: the 1990 network, the parameter counts, and the given folds. Does not read the test set.
python scripts/check_setup.py

# 1A.1: fold 0 is validation, folds 1–4 are training. MSE, a grid of learning rates. Fixed at 2000 epochs.
python scripts/run_task1.py --stage a1

# 1A.2: still fold 0 and MSE, at the chosen learning rate 1e-4. Only the dropout on the two hidden layers changes.
# Default --dropout-grid is 0,0.1,0.2,0.5,0.9 (0.9 shows underfitting).
python scripts/run_task1.py --stage a2 --lr 1e-4

# 1A.3: five folds. The loss stays MSE, and dropout is tuned at the same learning rate and 2000 epochs.
python scripts/run_task1.py --stage a3 --lr 1e-4 --epochs 2000

# 1A.4: the loss becomes the MAE of the standardised price, and dropout is tuned again with five folds. Everything else matches 1A.3.
python scripts/run_task1.py --stage a4 --lr 1e-4 --epochs 2000

# 1B.1: the 1990 weights stay fixed. Only the standardisation is swapped for the mean and standard deviation of the other 400 rows. No gradient.
python scripts/run_task1.py --stage b1

# 1B.2: five-fold CV for both 1990-weight initialisation and default initialisation, with identical training settings.
python scripts/run_task1.py --stage b2

# 1A.5: recompute the mean and standard deviation on all 500 rows, train the selected model, and overwrite the test MAE.
python scripts/run_task1.py --stage a5
```

`b1` and `b2` read `outputs/results/task1/selection.json`, which holds the chosen learning rate, epoch budget, loss and dropout. The `a3` and `a4` commands above only write their own cross-validation tables. They do not update that file. To choose again from the two tables and write it, run `python scripts/run_task1.py --stage after-a1 --lr 1e-4 --epochs 2000`. That continues through 1A.2 to 1B.2. A1 and A2 always train for 2000 epochs.

The separate A4 budget diagnostic does not change `selection.json` or the official 2000-epoch results. It repeats the five-fold L1 dropout grid with seed 0 on one CPU thread, recording epochs 2000 and 4000:

```bash
python scripts/check_a4_budget.py
```

Results are saved to `outputs/results/diagnostics/a4_budget_check.json`. The 2000-epoch CV means differ from the original runs by less than $10, and dropout 0 remains best at epoch 4000 (mean MAE $157,466). This checks budget sensitivity for one seed; it does not establish an optimal stopping epoch.

## Task 2

Task 2 is marked on how you explore, analyse and present, not on the lowest MAE. Parts A and B use fold 0 only (no cross-validation there). Keep the search directed; do not run an undirected grid.

A 400-epoch fold-0 probe compares learning rates `1e-5`, `1e-4` and `1e-3`. The retained settings match Task 1: learning rate `1e-4`, MAE loss and a common budget of 2000 epochs. This budget is fixed for comparison, rather than established as optimal for every configuration. The main comparisons below use those settings; the three probe commands use 400 epochs. The table states the model that tag actually trains. Without `--folds` the run uses fold 0. `--folds all` is the five-fold run. The file is `outputs/results/task2/<tag>.json`, and running the command again overwrites it.

Dropout on hidden units is inverted dropout. Dropout on `W_Q`, `W_K`, `W_V` is inverted dropout on the entries of the effective weight. Dropout on attention weights zeroes entries of `a_ij` and renormalises each row. LoRA matrices `B` start at zero and `W0` is frozen.

| Part | tag | Model |
| --- | --- | --- |
| 2A.2 | `a2_baseline` | Full attention, no dropout and no LoRA |
| 2A.3 | `a3_hidden_0.1`, `a3_hidden_0.5` | Full attention, dropout 0.1 or 0.5 on both hidden layers |
| 2A.3 | `a3_proj_0.1` | Full attention, dropout 0.1 on the entries of the three projections |
| 2A.3 | `a3_attn_0.1` | Full attention, dropout 0.1 on the attention weights |
| 2A.4 | `a4_lora` | The three projections use LoRA rank 4 |
| 2A.4 | `a4_lora_proj` | LoRA rank 4, with dropout 0.1 on the projection entries |
| 2B.1 | `b1_transfer` | Full attention, with the MLP started from the 1990 weights |
| 2B.2 | `b2_transfer_lora` | LoRA rank 4, with the MLP started from the 1990 weights |
| 2B.2 | `b2_transfer_lora_proj` | LoRA rank 4, 1990 initialisation, projection dropout 0.1 |
| 2C | `cv_lora` | LoRA rank 4, five folds |
| 2C | `cv_lora_fourier` | Five-fold LoRA rank 4, with the 1990 price as a 64-dimensional Fourier code |
| 2C | `cv_lora_ln` | Five-fold LoRA rank 4, with LayerNorm on the hidden state and the position code before they are added |
| 2D | `cv_attn` | Full attention, no LoRA, five folds |
| 2D | `final_lora` (`test`) | LoRA rank 4 trained on all 500 rows, then scored on the test set |

```bash
# Directed learning-rate probe; no test-set access.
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

The report figures are redrawn from these saved runs, without training again. `compare` puts the run tag in the legend. The report uses names such as `hidden 0.1` and `projection 0.1` instead.

```bash
python scripts/redraw_report_figures.py
```

Figures are under `outputs/figures/`. Numbers and the curves are under `outputs/results/`. The copies that LaTeX includes stay in `report/figures/`.

## Results

MAE is in dollars. A ± value is the sample standard deviation across the five folds. Cross-validation numbers are the validation MAE at epoch 2000. The full tables are in `outputs/results/summary.md`.

Task 1 keeps learning rate `1e-4`, 2000 epochs, MAE loss and dropout 0. Five-fold CV is 158227 ± 12138. After training on all 500 rows, the test MAE is 162687.

Moment matching scores 207049 ± 12189. Fine-tuning the 1990 weights scores 183638 ± 16902, above training the same MLP from scratch.

Rank-4 LoRA improves mean CV MAE over full attention under the fixed training budget, although the plain MLP remains best overall. Five-fold CV:

| model | CV MAE |
| --- | ---: |
| Task 1 MLP | 158227 ± 12138 |
| LoRA rank 4 | 163503 ± 15508 |
| LoRA + price Fourier | 176596 ± 10442 |
| LoRA + layer norm | 176419 ± 16720 |
| full attention, no LoRA | 194613 ± 10668 |

Neither price Fourier encoding nor layer normalisation reduces mean CV MAE, so neither is retained. Fold standard deviations describe variation across splits; their overlap is not a statistical significance test. The retained attention combination uses cross-attention and rank-4 LoRA, without transferred initialisation or dropout. Its ablation removes LoRA first, then cross-attention to recover the Task 1A MLP, with the same folds and training settings throughout. On the test set, LoRA attention scores 165214 and the overall CV-selected Task 1A MLP scores 162687.


## Report

The report source is [`report/main.tex`](report/main.tex), the compiled report is [`report/main.pdf`](report/main.pdf), and [`report/overleaf-ready.zip`](report/overleaf-ready.zip) contains the LaTeX source and required figures for Overleaf.

To compile locally with a LaTeX installation:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Redrawing figures does not rebuild the PDF or update the Overleaf archive. Recompile the report after changing its source or figures, and refresh the archive before sharing it.
