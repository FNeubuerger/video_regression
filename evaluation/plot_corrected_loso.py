"""Generate the corrected two-model LOSO figure and summary table."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("CNNLSTM", "SimpleResNet")


def load_results(root):
    rows = []
    for model in MODELS:
        paths = sorted(root.glob(f"baseline-b5434ab-{model}-US_*/folds.csv"))
        for path in paths:
            frame = pd.read_csv(path)
            if len(frame) != 1 or frame.iloc[0]["model"] != model:
                raise ValueError(f"Invalid model or row count in {path}")
            rows.append(frame.iloc[0])
    df = pd.DataFrame(rows)
    if len(df) != 30 or df.duplicated(["model", "fold"]).any():
        raise ValueError("Expected 15 distinct folds for each model")
    for model in MODELS:
        group = df[df["model"] == model]
        ids = set(group["fold"].str.extract(r"^US_(\d{3})_", expand=False))
        if ids != {f"{i:03d}" for i in range(1, 16)}:
            raise ValueError(f"Unexpected folds for {model}")
        if not (
            (group["training_protocol"] == "measured_probe_sequence_val")
            & (group["evaluation_only"] == False)  # noqa: E712
            & group["masked"]
            & (group["seed"] == 42)
            & (group["sampled_windows"] == group["available_windows"])
        ).all():
            raise ValueError(f"Non-comparable runs for {model}")
        complete = group[~group["fold"].str.startswith("US_001_")]
        partial = group[group["fold"].str.startswith("US_001_")]
        if (
            complete["mae"].isna().any()
            or complete["probe_mae"].isna().any()
            or not np.isfinite(complete[["mae", "probe_mae"]].to_numpy()).all()
            or (complete["scored_windows"] != complete["available_windows"]).any()
            or (complete["scored_probes"] != 4 * complete["scored_windows"]).any()
            or partial["mae"].notna().any()
            or (partial["scored_windows"] != 0).any()
            or (partial["scored_probes"] != 2 * partial["available_windows"]).any()
        ):
            raise ValueError(f"Incomplete or inconsistent endpoint counts for {model}")
    return df.sort_values(["model", "fold"])


def generate(df, figure_path, table_path):
    eligible = df[df["mae"].notna()]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5), sharex=True)
    for model, marker in zip(MODELS, ("o", "s")):
        rows = eligible[eligible["model"] == model].sort_values("fold")
        x = range(14)
        axes[0].plot(x, rows["mae"], marker=marker, label=model)
        axes[1].plot(x, rows["probe_mae"], marker=marker, label=model)
    axes[0].set_ylabel("Four-probe mean\nMAE (K)")
    axes[1].set_ylabel("Individual-probe\nMAE (K)")
    axes[1].set_xticks(range(14), [f"{i:03d}" for i in range(2, 16)])
    axes[1].set_xlabel("Held-out sequence (US ID)")
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Corrected LOSO results: mean $\pm$ standard deviation "
        r"of per-fold MAEs across 14 four-probe-eligible sequences.}",
        r"\label{tab:corrected_loso}",
        r"\begin{tabular}{lrr}",
        r"\hline",
        r"Model & Four-probe mean MAE (K) & Individual-probe MAE (K) \\",
        r"\hline",
    ]
    for model in MODELS:
        rows = eligible[eligible["model"] == model]
        a, b = rows["mae"], rows["probe_mae"]
        lines.append(
            f"{model} & ${a.mean():.2f} \\pm {a.std():.2f}$"
            f" & ${b.mean():.2f} \\pm {b.std():.2f}$ \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    table_path.write_text("\n".join(lines))


def main():
    df = load_results(ROOT / "results" / "loso_corrected")
    generate(
        df,
        ROOT / "paper" / "figures" / "loso_corrected_folds.png",
        ROOT / "paper" / "tables" / "loso_corrected.tex",
    )


if __name__ == "__main__":
    main()
