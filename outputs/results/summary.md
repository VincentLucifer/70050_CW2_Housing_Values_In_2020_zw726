# Numbers for the report

Seed 0. Learning rate `1e-4` unless a row says otherwise. Epoch budget 2000. MAE is in dollars. The ± value is the sample standard deviation across the five folds (`ddof=1`), not the feature standardisation.

These numbers were computed on the CPU in `/vol/lab/ml/mlvenv`. The GTX 1050 Ti on this machine cannot run the installed PyTorch build, so `get_device()` stays on CPU.

Cross-validation means below are the validation MAE at epoch 2000.

## Task 1A

Fold 0, MSE, no dropout, final validation MAE:

| learning rate | final validation MAE | note |
| --- | ---: | --- |
| 1e-5 | 194180 | still falling at epoch 2000 |
| 1e-4 | 158733 | lowest curve that does not turn up sharply; best epoch 1519, MAE 153910 |
| 1e-3 | 237791 | training MAE 12849, validation rises after epoch 132 |
| 1e-2 | 248741 | training curve is unstable |
| 1e-1 | 273308 | early spike, then unstable |
| 1 | exploded | validation MAE about 3.95e8 after 2 epochs |

Dropout on fold 0, MSE, learning rate 1e-4:

| dropout | training MAE | validation MAE |
| --- | ---: | ---: |
| 0 | 121526 | 158733 |
| 0.1 | 135882 | 152908 |
| 0.2 | 143911 | 153355 |
| 0.5 | 162108 | 155849 |
| 0.9 | 266160 | 267173 |

Five-fold CV:

| dropout | MSE | MAE loss |
| --- | ---: | ---: |
| 0 | 169176 ± 9245 | 158227 ± 12138 |
| 0.1 | 165706 ± 7425 | 159921 ± 12472 |
| 0.2 | 166292 ± 9050 | 160800 ± 12939 |
| 0.5 | 169569 ± 13491 | 165926 ± 15424 |
| 0.9 | 265840 ± 7472 | 258406 ± 7912 |

Selected for the rest of Task 1: MAE loss, dropout 0. Test MAE after training on all 500 rows: 162687.

## Task 1B

Moment matching: 207049 ± 12189.

Fine-tune versus training from scratch, same settings as the selected Task 1 model:

| initialisation | CV MAE |
| --- | ---: |
| from scratch | 158227 ± 12138 |
| 1990 weights | 183638 ± 16902 |

## Task 2 fold 0

MAE loss, learning rate 1e-4, 2000 epochs. Final validation MAE, and the best validation MAE along the curve:

| run | best validation MAE | epoch | final validation MAE |
| --- | ---: | ---: | ---: |
| full attention | 152879 | 458 | 196695 |
| hidden dropout 0.1 | 149833 | 467 | 184466 |
| hidden dropout 0.5 | 154322 | 909 | 170253 |
| projection dropout 0.1 | 152992 | 739 | 162300 |
| attention dropout 0.1 | 152310 | 419 | 187355 |
| LoRA rank 4 | 141840 | 1771 | 142294 |
| LoRA + projection dropout 0.1 | 142144 | 1868 | 143081 |
| 1990 init, full attention | 181004 | 290 | 205336 |
| 1990 init + LoRA | 168645 | 487 | 185915 |
| 1990 init + LoRA + projection dropout 0.1 | 170122 | 626 | 185864 |

## Task 2 five-fold CV

| model | CV MAE |
| --- | ---: |
| LoRA rank 4 | 163503 ± 15508 |
| LoRA + price Fourier encoding | 176596 ± 10442 |
| LoRA + layer norm on the tokens | 176419 ± 16720 |
| full attention, no LoRA | 194613 ± 10668 |
| Task 1A MLP, same training settings | 158227 ± 12138 |

Ablation, same training settings on every row:

| model | cross-attention | LoRA | CV MAE |
| --- | --- | --- | ---: |
| LoRA attention | yes | rank 4 | 163503 ± 15508 |
| remove LoRA | yes | no | 194613 ± 10668 |
| remove attention (Task 1A MLP) | no | no | 158227 ± 12138 |

Test MAE, trained on all 500 rows: LoRA attention 165214, Task 1A MLP 162687.
