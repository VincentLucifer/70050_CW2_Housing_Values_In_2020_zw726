# Numbers for the report

Seed 0. Learning rate `1e-4` unless a row says otherwise. Epoch budget 2000. MAE is in dollars. The ± value is the sample standard deviation across the five folds (`ddof=1`), not the feature standardisation.

Cross-validation means below are the validation MAE at epoch 2000.

## Task 1A

Fold 0, MSE, no dropout, final validation MAE:

| learning rate | final validation MAE | note |
| --- | ---: | --- |
| 1e-5 | 194180 | still falling at epoch 2000 |
| 1e-4 | 158456 | lowest curve that does not turn up sharply; best epoch 1517, MAE 153802 |
| 1e-3 | 236474 | training MAE 14049, validation rises after epoch 132 |
| 1e-2 | 257025 | training curve is unstable |
| 1e-1 | 241322 | early spike, then unstable |
| 1 | exploded | validation MAE about 3.95e8 after 2 epochs |

Dropout on fold 0, MSE, learning rate 1e-4:

| dropout | training MAE | validation MAE |
| --- | ---: | ---: |
| 0 | 121484 | 158456 |
| 0.1 | 135882 | 152901 |
| 0.2 | 143897 | 153343 |
| 0.5 | 162109 | 155851 |

Five-fold CV:

| dropout | MSE | MAE loss |
| --- | ---: | ---: |
| 0 | 168768 ± 9035 | 158235 ± 12221 |
| 0.1 | 165699 ± 7427 | 159933 ± 12476 |
| 0.2 | 166292 ± 9054 | 160793 ± 12942 |
| 0.5 | 169567 ± 13490 | 165919 ± 15417 |

Selected for the rest of Task 1: MAE loss, dropout 0. Test MAE after training on all 500 rows: 162678.

## Task 1B

Moment matching: 207049 ± 12189.

Fine-tune versus training from scratch, same settings as the selected Task 1 model:

| initialisation | CV MAE |
| --- | ---: |
| from scratch | 158235 ± 12221 |
| 1990 weights | 183501 ± 16896 |

## Task 2 fold 0

MAE loss, learning rate 1e-4, 2000 epochs. Final validation MAE, and the best validation MAE along the curve:

| run | best validation MAE | epoch | final validation MAE |
| --- | ---: | ---: | ---: |
| full attention | 152879 | 458 | 196341 |
| hidden dropout 0.1 | 149817 | 467 | 184422 |
| hidden dropout 0.5 | 154410 | 800 | 170266 |
| projection dropout 0.1 | 153009 | 739 | 161957 |
| attention dropout 0.1 | 152310 | 419 | 187071 |
| LoRA rank 4 | 141899 | 1773 | 142448 |
| LoRA + projection dropout 0.1 | 142157 | 1868 | 143145 |
| 1990 init, full attention | 181004 | 290 | 205146 |
| 1990 init + LoRA | 168646 | 506 | 185617 |
| 1990 init + LoRA + projection dropout 0.1 | 170122 | 626 | 186093 |

## Task 2 five-fold CV

| model | CV MAE |
| --- | ---: |
| LoRA rank 4 | 163665 ± 15480 |
| LoRA + price Fourier encoding | 176670 ± 10407 |
| LoRA + layer norm on the tokens | 175373 ± 16800 |
| full attention, no LoRA | 194242 ± 11586 |
| Task 1A MLP, same training settings | 158235 ± 12221 |

Ablation, same training settings on every row:

| model | cross-attention | LoRA | CV MAE |
| --- | --- | --- | ---: |
| LoRA attention | yes | rank 4 | 163665 ± 15480 |
| remove LoRA | yes | no | 194242 ± 11586 |
| remove attention (Task 1A MLP) | no | no | 158235 ± 12221 |

Test MAE, trained on all 500 rows: LoRA attention 165462, Task 1A MLP 162678.
