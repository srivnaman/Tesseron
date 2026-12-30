# Other experiments

Seed-matched changes of the Seasonal-Naive-normalized geometric mean over the 97 GIFT-Eval configurations (negative
is better). Screens ran for 150,000 steps and were read on the validation windows against a seed-matched control;
rows marked test were read once on the test split. The per-configuration results of the final models are in
`results/gift_eval_results.csv`.

| Question | Comparison | Seeds | MASE / CRPS change |
|---|---|---|---|
| Does finer temporal resolution help at a nearly matched parameter count? | patch 16 vs patch 32, 150k steps, validation | 3 | -3.11% / -2.09%, every seed |
| Does it hold at full length? | same, 762,646 steps, validation | 3 | -2.86% / -2.73%, every seed |
| Does validation predict the test margin? | same, test | 3 | -1.20% / -1.19%, smaller than on validation |
| Is depth at a fixed size better? | 8 blocks of width 160 vs 5 blocks of width 208 | 2 | +1.92% / +1.91% (worse) |
| Does the horizon weight help? | earlier version of the model without vs with the weight, test | 1 | +3.09% / +3.83% (worse); long horizons +0.42% / +1.28%, intervals include zero |
| Does training five times longer help? | full length vs 150k steps, Tesseron | 3 | -0.6% to -1.5% MASE |
| Does the training recipe help at 669K parameters? | synthetic data, Muon and snapshots vs none, test, each in its own final inference configuration | 3 vs 5 | -2.75% / -1.70% |
| Does checkpoint averaging help? | average of 8 snapshots vs the last, validation | 3 | -0.4% to -0.8% MASE |
| Does flip equivariance help? | flip vs single pass, validation | 3 | -0.8% to -1.9% MASE |
| Does the clamp ever hurt? | clamp vs none, validation | 3 | -0.3% to -0.4% / -0.6% to -0.8%, no configuration worse |
| Do lag features help a plain mixer at patch 32? | lag features vs patch-32 baseline | 3 | -2.30% / +0.07%, worse than patch 16 on every seed |
| Do lag features help a plain mixer at patch 16? | lag features vs Tesseron | 2 | -0.01% / +2.10% |
| Does attention alone help? | attention backbone without lag features vs Tesseron | 3 | +3.81% / +3.42% (worse); its attention layers train with AdamW, so this also reflects the optimizer |
| Do lag features help inside attention? | with vs without lag features, same backbone | 3 | -4.79% / -3.46% |
| Does a learned lag path help? | learned lag path vs patch-32 baseline | 1 | +0.15% / +0.56% (no gain) |
