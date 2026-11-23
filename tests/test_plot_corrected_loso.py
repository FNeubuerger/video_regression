import pandas as pd
import pytest

from evaluation.plot_corrected_loso import MODELS, generate, load_results


def _write_folds(root):
    for model in MODELS:
        for i in range(1, 16):
            fold = f"US_{i:03d}_30W_10min"
            directory = root / f"baseline-b5434ab-{model}-{fold}"
            directory.mkdir()
            partial = i == 1
            pd.DataFrame(
                [
                    {
                        "model": model,
                        "fold": fold,
                        "training_protocol": "measured_probe_sequence_val",
                        "evaluation_only": False,
                        "masked": True,
                        "seed": 42,
                        "sampled_windows": 4,
                        "available_windows": 4,
                        "scored_windows": 0 if partial else 4,
                        "scored_probes": 8 if partial else 16,
                        "mae": None if partial else float(i),
                        "probe_mae": float(i + 1),
                    }
                ]
            ).to_csv(directory / "folds.csv", index=False)


def test_paper_outputs_exclude_partial_fold(tmp_path):
    _write_folds(tmp_path)
    df = load_results(tmp_path)
    figure = tmp_path / "figure.png"
    table = tmp_path / "table.tex"
    generate(df, figure, table)
    assert figure.stat().st_size > 0
    assert r"$8.50 \pm 4.18$" in table.read_text()


def test_rejects_mixed_window_counts(tmp_path):
    _write_folds(tmp_path)
    path = next(tmp_path.glob("*CNNLSTM-US_002*/folds.csv"))
    row = pd.read_csv(path)
    row.loc[0, "scored_probes"] = 15
    row.to_csv(path, index=False)
    with pytest.raises(ValueError, match="endpoint counts"):
        load_results(tmp_path)
