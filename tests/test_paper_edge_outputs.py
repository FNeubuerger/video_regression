import pandas as pd
import pytest

from paper.generate_tables import generate_edge_table
from paper.viz_performance import plot_edge_fps


def test_edge_table_uses_onnx_values_and_valid_latex_rows(tmp_path):
    results = pd.DataFrame(
        [
            {
                "model": "CNNLSTM",
                "device": device,
                "format": "ONNX",
                "simulated_fps": fps,
            }
            for device, fps in [
                ("Raspberry Pi 4 (4GB)", 12.24),
                ("NVIDIA Jetson Nano", 44.24),
                ("NVIDIA Jetson Orin Nano", 96.34),
            ]
        ]
        + [
            {
                "model": "CNNLSTM",
                "device": "Raspberry Pi 4 (4GB)",
                "format": "PyTorch",
                "simulated_fps": 999.0,
            }
        ]
    )
    output = tmp_path / "edge.tex"

    generate_edge_table(results, output)

    table = output.read_text()
    assert r"\begin{tabular*}{\linewidth}" in table
    assert "\\textbf{Orin Nano} \\\\\n\\hline" in table
    assert "CNNLSTM & 12.2 & 44.2 & 96.3 \\\\\n" in table
    assert "999.0" not in table


@pytest.mark.parametrize("generate", [generate_edge_table, plot_edge_fps])
def test_edge_outputs_reject_missing_onnx_results(generate, tmp_path):
    results = pd.DataFrame(
        [{"format": "PyTorch", "model": "CNNLSTM", "simulated_fps": 1.0}]
    )

    with pytest.raises(ValueError, match="No ONNX results"):
        generate(results, tmp_path / "edge_output")
