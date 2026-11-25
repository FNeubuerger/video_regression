# Current Results

This file is the single place for headline numbers. Raw per-fold CSVs live in
[`results/`](../results/); paper tables in [`paper/tables/`](../paper/tables/).

## Corrected two-model LOSO campaign

All 30 fresh runs completed: CNNLSTM and SimpleResNet, one held-out sequence
at a time, seed 42. Every test window was scored. Two non-test sequences
were reserved for validation and checkpoint selection; the other 12 were
used for fitting. Training used AdamW (learning rate 0.001, weight decay 0),
batch size 32, no augmentation, artifact masking, and at most 10 epochs.
RGB inputs were scaled to [0, 1], without ImageNet normalization. CNNLSTM
was initialized randomly; SimpleResNet used ImageNet-pretrained ResNet-18
weights with newly initialized flow-channel weights and regression layers.

| Model | Four-probe mean MAE | Individual-probe MAE |
|---|---:|---:|
| CNNLSTM | 11.36 ± 6.92 K | 16.26 ± 7.22 K |
| SimpleResNet | 8.74 ± 4.76 K | 13.94 ± 6.03 K |

Values are unweighted mean ± sample standard deviation of per-fold MAEs for
the 14 sequences with all four probes. The first metric compares predicted
and measured four-probe means per last-frame window; the second measures
individual readings. US_001 is excluded from both columns because M3/M4 are
missing; its individual-probe MAE is 36.82 K and 36.90 K respectively.
These single-seed phantom results do not validate clinical performance, a
dense field, or the legacy comparisons.

The [fold plot](../paper/figures/loso_corrected_folds.png) and
[summary table](../paper/tables/loso_corrected.tex) are regenerated with
`uv run --locked python -m evaluation.plot_corrected_loso`; the source is
the 30 `baseline-b5434ab-*` fold CSVs in
[`results/loso_corrected/`](../results/loso_corrected/). The run name records
the initial upstream base, not an exact source snapshot: the campaign began
with the corrected trainer uncommitted on `b5434ab`; later folds recorded
`2ed3a2e`. Checkpoint configuration records and weights remain local in the
git-ignored checkpoint directory. Video-to-log alignment uses proportional
frame/log indexing, which has not been independently validated by timestamps.

## Corrected LOSO retraining smoke tests

CNNLSTM and SimpleResNet were freshly trained on the second H200 with seed 42
and artifact masking, using the initialization described above. The loss
matches the four outputs to measured final-frame thermometry, excluding
missing readings. Checkpoints were
selected by measured-probe MSE on whole validation sequences US_008 and
US_009, disjoint from both training and test.

| Model and test fold | Epochs | Train / val / test windows | Four-probe mean MAE | Measured-probe MAE |
|---|---:|---:|---:|---:|
| [CNNLSTM, US_002](../results/loso_corrected/train-pilot-cnnlstm-us002/folds.csv) | 3 | 768 / 768 / 512 | 29.56 K | 29.56 K |
| [SimpleResNet, US_001](../results/loso_corrected/train-pilot-simpleresnet-us001/folds.csv) | 1 | 128 / 128 / 128 | Unavailable | 49.32 K |

These are capped pipeline smoke tests, not converged fits or comparable model
scores. The earlier full-fold CNNLSTM checkpoint rescore
([CSV](../results/loso_corrected/gpu-cnnlstm-us002-full/folds.csv)) used a
different checkpoint, fitted with the legacy protocol.

To reproduce the CNNLSTM smoke test, select the intended GPU with
`CUDA_VISIBLE_DEVICES` and run with a fresh run ID:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  uv run --locked python -m evaluation.loso_cross_validation \
  --model CNNLSTM --folds US_002_30W_10min --masked --no-wandb \
  --epochs 3 --max_fit_windows 768 --max_test_windows 512 \
  --run_id reproduce-train-cnnlstm-us002
```

Omit the window caps for full-fold fitting and scoring. Models other than
CNNLSTM and SimpleResNet still use legacy training; do not combine those
runs with corrected retraining in a benchmark.

## Corrected held-out checkpoint pilots

Six masked CPU runs rescored existing checkpoints on 128 evenly spaced
five-frame windows per fold (seed 42). The corrected scorer uses the final
frame, takes preprocessed images as-is, and samples spatial outputs only at
measured probe locations. The primary metric is MAE of the four-probe mean.
`US_001` had no M3/M4 readings and is ineligible for that metric. Individual
probe MAE is a separate endpoint, not dense field validation.

| Model | US_001 probe MAE (256 readings) | US_002 four-probe mean MAE (128 windows) | US_002 probe MAE (512 readings) |
|---|---:|---:|---:|
| CNNLSTM | 34.17 K | 8.83 K | 19.89 K |
| ConvectionBioheat | 55.34 K | 42.29 K | 42.29 K |
| SpatialKANBioheat | 55.21 K | 42.19 K | 42.19 K |

These are diagnostics, not a model comparison: checkpoint training provenance
is incomplete, some original baselines were overwritten, and only two folds
were sampled. No models were retrained. Example reproduction (use a fresh run ID):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python -m evaluation.loso_cross_validation \
  --model CNNLSTM --folds US_002_30W_10min \
  --evaluation_checkpoint checkpoints/loso/CNNLSTM/fold_US_002_30W_10min.pth \
  --masked --cpu --no-wandb --max_test_windows 128 --run_id reproduce-cnn-us002
```

The six final CSVs are in the `pilot-<model>-<fold>` directories under
[`results/loso_corrected/`](../results/loso_corrected/). The earlier `pilot-v2-*`
outputs predate the endpoint split and should not be used. Blank primary
metrics mean the endpoint was unavailable, not zero error.

## Historical evaluation protocol (invalidated)

**All legacy LOSO scores, rankings, and statistical comparisons below are
retained for provenance only.** The old evaluation could mispair predictions
and targets, apply the physics prior as an input mask, and score unmeasured
pixels. Do not mix it with corrected results or use it in a submission.

- **LOSO (Leave-One-Sequence-Out):** 15 phantom sequences (`US_001` … `US_015`),
  each held out once.
- All LOSO runs: 10 epochs, batch size 32, thermometer artifact masking
  (`--masked`), scalar MAE/RMSE in Kelvin on the held-out sequence.
- Mixed/random-split numbers (e.g. "BioheatPINN 0.26 K", "SimpleResNet 1.31 K")
  leak subject identity between train and test and are **not** comparable to LOSO.

## LOSO baseline (no weight decay, no augmentation)

Source: `results/loso_<Model>_masked.csv`, aggregated in `results/loso_summary.csv`.
Mean ± 95 % CI over 15 folds.

| Model | MAE (K) | RMSE (K) | Notes |
| :--- | ---: | ---: | :--- |
| SpatialResNet | 23.08 ± 5.05 | 25.93 ± 4.75 | best mean MAE |
| CNNLSTM | 23.71 ± 4.05 | 27.25 ± 4.18 | |
| BayesianCNNLSTM | 25.68 ± 4.25 | 30.48 ± 4.68 | |
| SimpleResNet | 26.67 ± 5.14 | 30.94 ± 6.03 | |
| FullBayesianResNet | 32.09 ± 13.36 | 36.68 ± 13.31 | |
| PretrainedCNNLSTM | 32.10 ± 5.91 | 36.89 ± 5.96 | |
| PhysicsCNNLSTM | 34.68 ± 7.35 | 40.08 ± 7.15 | |
| SpatialKANBioheat | 47.78 ± 11.82 | 49.60 ± 12.09 | |
| ConvectionBioheat | 49.85 ± 10.42 | 51.64 ± 10.72 | field MAE 0.05 K is suspiciously low, see TODO |
| BayesianResNet | 55.82 ± 29.65 | 61.92 ± 30.15 | a few folds diverge (US_005: 237 K) |
| ConvLTC | 97.14 ± 19.14 | 98.30 ± 19.26 | |
| KANResNet | 3359 ± 3504 | 3385 ± 3533 | diverges, numerically unstable |

## LOSO regularized (weight decay 1e-4 + flip/brightness augmentation + seed 42)

Source: `results/loso_<Model>_seed42_aug_masked.csv` (committed 2026-11-02).
Paper table: [`paper/tables/loso_regularized.tex`](../paper/tables/loso_regularized.tex).
`p` = paired two-sided Wilcoxon signed-rank on per-fold MAE vs. baseline.

| Model | MAE (K) | Baseline MAE (K) | Δ MAE | Folds improved | p |
| :--- | ---: | ---: | ---: | ---: | ---: |
| SimpleResNet | 22.88 ± 4.59 | 26.67 ± 5.14 | −3.79 | 10/15 | 0.135 |
| CNNLSTM | 31.15 ± 6.59 | 23.71 ± 4.05 | **+7.44** | 5/15 | **0.026** |
| BayesianResNet | 75.66 ± 50.59 | 55.82 ± 29.65 | +19.84 | 9/15 | 0.978 |
| KANResNet | 3414 ± 2851 | 3359 ± 3504 | +55.51 | 6/15 | 0.720 |

### Interpretation

1. **Regularization does not close the generalization gap.** The best regularized
   model (SimpleResNet, 22.9 K) is on par with the best unregularized one
   (SpatialResNet, 23.1 K). Every image-only scalar model stays above 20 K MAE.
2. **The effect is architecture-dependent:** small, non-significant gain for
   SimpleResNet; significant degradation for CNNLSTM. Weight decay and
   augmentation were changed together and only one seed was run, so the two
   effects (and seed variance) are confounded.
3. **BayesianResNet** median MAE is ~33 K, but single folds blow up
   (US_006: 395 K, US_008: 184 K), so its mean is not meaningful.
4. **KANResNet** diverges regardless of regularization (median ~700 K).
5. `results/loso_SimpleResNet_seed123_aug_unmasked.csv` contains a single fold
   (US_001: 26.0 K) from an aborted run and should not be reported.

## Fold-level statistics (baseline configuration)

Generated by `make paper_figures` (`evaluation/make_paper_figures.py`); paper
Tables `tab:loso_robust`, `tab:loso_vs_best`, `tab:loso_per_fold` and Figures
`fig:loso_mae_distribution`, `fig:loso_wilcoxon_heatmap`,
`fig:loso_fold_difficulty`, `fig:loso_regularization_paired`.

| Model | Median [IQR] | Mean ± SD | Worst fold | Mean rank | 30 W/10 min | 25–50 W/5 min |
|---|---|---|---|---|---|---|
| CNNLSTM | 21.2 [17.4–28.4] | 23.7 ± 8.0 | 40.2 | **3.9** | 25.9 | 20.5 |
| BayesianCNNLSTM | 21.5 [20.1–30.5] | 25.7 ± 8.4 | 48.1 | 4.8 | 26.2 | 25.0 |
| SpatialResNet | 21.5 [15.6–30.3] | 23.1 ± 10.0 | 45.2 | **3.9** | 25.1 | 20.0 |
| SimpleResNet | 25.3 [18.1–32.6] | 26.7 ± 10.2 | 46.4 | 4.4 | 27.0 | 26.1 |
| BayesianResNet | 26.6 [22.4–81.9] | 55.8 ± 58.6 | 237.0 | 6.6 | 75.4 | 26.5 |
| FullBayesianResNet | 27.0 [18.2–33.3] | 32.1 ± 26.4 | 121.9 | 5.3 | 25.8 | 41.6 |
| PretrainedCNNLSTM | 33.0 [23.1–40.4] | 32.1 ± 11.7 | 53.9 | 6.3 | 35.0 | 27.8 |
| PhysicsCNNLSTM | 39.0 [22.3–47.4] | 34.7 ± 14.5 | 52.1 | 6.7 | 35.9 | 32.9 |
| ConvectionBioheat | 56.1 [39.6–63.9] | 49.9 ± 20.6 | 71.9 | 7.9 | 42.4 | 61.0 |
| SpatialKANBioheat | 56.1 [39.0–63.3] | 47.8 ± 23.3 | 71.7 | 7.6 | 39.2 | 60.7 |
| ConvLTC | 91.8 [78.0–125.7] | 97.1 ± 37.8 | 147.6 | 10.5 | 83.9 | 117.0 |
| KANResNet | 604 [39–1079] | 3359 ± 6924 | 23092 | 10.2 | 1156 | 6663 |

1. **The top is not resolvable with 15 folds.** Friedman p = 1.8e-9 overall, but
   after Holm correction over all 66 pairs no two of the eight leading models
   differ significantly (`results/pairwise_wilcoxon_holm.csv`). Against the
   best-median model (CNNLSTM, 11 comparisons) only ConvectionBioheat,
   SpatialKANBioheat, ConvLTC and KANResNet are significantly worse.
2. **Protocol effect:** physics-constrained models degrade on the 5 min power
   sweep (`US_010`–`US_015`), while CNNLSTM/SpatialResNet slightly improve.
3. **No universally hard fold:** best-model MAE is 7.6–18.3 K on every fold
   (except the suspicious `US_001`, below); median across models 21–42 K.
4. **Suspicious:** ConvectionBioheat (0.009 K) and SpatialKANBioheat (0.043 K)
   on `US_001` — almost certainly an evaluation artifact; flagged in the paper.

## Caveats

- Regularized LOSO checkpoints overwrote the baseline ones in
  `checkpoints/loso/<Model>/` (same file names), so the baseline checkpoints for
  SimpleResNet, CNNLSTM, BayesianResNet and KANResNet are gone; only the CSVs remain.
- All LOSO runs were produced on host `dsfhswf-vinson` (git sha `ece528b` for
  the regularized runs, see `checkpoints/loso/<Model>/fold_*_config.json`).

## Reproducing

```bash
make loso_aggregate   # results/loso_summary.csv + results/loso_per_fold.csv
make stat_tests       # pairwise Wilcoxon matrix (all runs, unadjusted)
make paper_figures    # fold-level figures + tables (Holm-adjusted tests)
make loso_plots       # complete masked baseline figures + loso_summary.tex
```

`make loso_plots` filters to complete 15-fold masked baseline runs. Regularized
variants are covered by `tables/loso_regularized.tex` and the paired
regularization figure; partial runs remain in the aggregate CSVs but do not
appear in paper-facing baseline figures or tables.
