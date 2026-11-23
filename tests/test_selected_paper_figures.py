"""Selected-paper adapters, independent references, and rendering contracts."""
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest

from clustering_reproduction.figures import paper

ROOT = Path(__file__).resolve().parents[1]


def test_vector_precision_and_independent_marginal_references():
    _, source, scores, logs, metadata = paper._score_context(ROOT, inference=True)
    assert logs is not None
    frame = pd.read_csv(ROOT / "resources/paper/figure2_scores.csv")
    np.testing.assert_array_equal(scores[frame.i, frame.j], frame.score)
    # Do not replace input scores with their printed one-decimal annotations.
    assert not np.array_equal(scores, paper.upper_matrix(source["score_upper_rows"]))
    assert len(metadata["pairs"]) == 55
    assert metadata["verification"]["figure2_vector_reference"]["max_absolute_error"] < .002
    np.testing.assert_array_equal(np.round(logs, 1),
                                  paper.upper_matrix(source["reference_log_pair_upper_rows"]))
    assert metadata["verification"]["figure5_rounded_reference"]["passed"]
    assert logs.min() < -660  # computed in log space, not underflowed probabilities


@pytest.mark.parametrize("figure_id", ["1", "2", "3", "4"])
def test_distinct_cli_from_unrelated_working_directory(tmp_path, figure_id):
    output = tmp_path / f"{figure_id}.png"
    process = subprocess.run(
        [sys.executable, str(ROOT / f"scripts/figures/figure_{figure_id}.py"),
         "--project-root", str(ROOT), "--output", str(output)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    printed = json.loads(process.stdout)
    stored = json.loads(output.with_suffix(".verification.json").read_text())
    assert stored["figure_id"] == figure_id == printed["figure_id"]
    assert stored["render_verification"]["plot_values_equal_source_arrays"]
    actual = mpimg.imread(output)
    expected_size = [1460, 920] if figure_id in ("1", "2") else [1618, 1460]
    assert stored["render_verification"]["png_size_pixels"] == expected_size
    assert [actual.shape[1], actual.shape[0]] == expected_size
    assert "<svg" in output.with_suffix(".svg").read_text()
    assert {p.name for p in tmp_path.iterdir()} == {
        f"{figure_id}.png", f"{figure_id}.svg", f"{figure_id}.verification.json"}
    if figure_id == "2":
        assert stored["new_simulation"] is False
        assert stored["inference_executed"] is False
        assert stored["n_points"] == 55
        assert "NOT a new simulation" in output.with_suffix(".svg").read_text()


def test_reference_renderer_never_calls_numerical_model(tmp_path, monkeypatch):
    import greenberg_clustering.paper_model as model

    def forbidden(*args, **kwargs):
        raise AssertionError("reference renderer must not infer or simulate")

    monkeypatch.setattr(model, "fit_paper", forbidden)
    monkeypatch.setattr(model, "perturb_and_map", forbidden)
    metadata = paper.figure_2(ROOT, tmp_path / "reference.png")
    assert metadata["figure_status"] == "digitized published reference, NOT a new simulation"
    assert metadata["verification"]["plotted_coordinates_equal_digitized_reference"]


def test_loader_rejects_missing_or_misidentified_pairs(tmp_path):
    source = ROOT / "resources/paper/published_figures.json"
    frame = pd.read_csv(ROOT / "resources/paper/figure2_scores.csv")
    target = tmp_path / "bad.csv"
    frame.iloc[:-1].to_csv(target, index=False)
    with pytest.raises(ValueError, match="missing/duplicate"):
        paper.load_scores(source, target)
    frame.loc[0, "patient_i"] = "wrong-label"
    frame.to_csv(target, index=False)
    with pytest.raises(ValueError, match="identity"):
        paper.load_scores(source, target)


def test_rules_have_distinct_scripts_and_declared_sidecars():
    rules = (ROOT / "workflow/rules/figures_paper.smk").read_text()
    assert rules.count("\nrule figure_") == 4
    for figure_id, path in paper.DEFAULT_OUTPUTS.items():
        stem = path.removesuffix(".png")
        assert f"rule figure_{figure_id}:" in rules
        assert f'script="scripts/figures/figure_{figure_id}.py"' in rules
        for extension in ("png", "svg", "verification.json"):
            assert f'"{stem}.{extension}"' in rules
    assert "reproduction.py" not in rules
    assert ".reproduction import" not in (ROOT / "reproduction/src/clustering_reproduction/figures/paper.py").read_text()
