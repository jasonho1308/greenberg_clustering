"""Integration contracts for the CLI and the expression preprocessing example."""
import json

import numpy as np
import pytest

from demo import expression_affinities, load_matrix, main


def check_artifacts(folder, n):
    expected = {"summary.json", "scores.csv", "pairwise_exact.csv", "pairwise_sparse.csv",
                "pairwise_tree.csv"}
    assert {p.name for p in folder.iterdir()} == expected
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["n_items"] == n
    assert not list(folder.glob("*.png"))  # Numerical demo no longer generates an unselected plot.
    for name in ["exact", "sparse", "tree"]:
        pairs = np.loadtxt(folder / f"pairwise_{name}.csv", delimiter=",", ndmin=2)
        assert pairs.shape == (n, n)
        np.testing.assert_allclose(pairs, pairs.T)
        np.testing.assert_allclose(np.diag(pairs), 1)
        assert ((pairs >= 0) & (pairs <= 1)).all()
    for name in ["paired_atom_sparse", "hierarchical_tree"]:
        assert 0 <= summary[name]["retained_probability_mass"] <= 1 + 1e-10
    return summary


def test_synthetic_demo_artifacts(tmp_path):
    main(["--n-items", "5", "--seed", "7", "--output-dir", str(tmp_path / "run")])
    summary = check_artifacts(tmp_path / "run", 5)
    assert "synthetic" in summary["source"]
    assert summary["exact"]["vertices"] == 31


def test_score_csv_cli_and_small_max_items(tmp_path):
    scores = np.array([[0, 2, -1], [2, 0, 0.25], [-1, 0.25, 0]])
    source = tmp_path / "input.csv"
    np.savetxt(source, scores, delimiter=",")
    main(["--scores", str(source), "--max-items", "3", "--output-dir", str(tmp_path / "run")])
    summary = check_artifacts(tmp_path / "run", 3)
    assert summary["source"] == str(source.resolve())
    np.testing.assert_allclose(np.loadtxt(tmp_path / "run" / "scores.csv", delimiter=","), scores)


def test_expression_npy_cli(tmp_path):
    expression = np.array([[1, 2, 0, 8], [1, 1, 3, 4], [9, 3, 3, 1]], dtype=float)
    source = tmp_path / "input.npy"
    np.save(source, expression)
    main(["--expression", str(source), "--top-genes", "2", "--epsilon", "0.01",
          "--score-scale", "4", "--output-dir", str(tmp_path / "run")])
    summary = check_artifacts(tmp_path / "run", 3)
    assert summary["expression_preprocessing"] == {"top_genes": 2, "epsilon": 0.01}
    np.testing.assert_allclose(np.loadtxt(tmp_path / "run" / "scores.csv", delimiter=","),
                               4 * expression_affinities(expression, 2, 0.01))


def test_single_sample_csv_and_cli(tmp_path):
    source = tmp_path / "one.csv"
    np.savetxt(source, [[0]], delimiter=",")
    assert load_matrix(source).shape == (1, 1)
    main(["--scores", str(source), "--output-dir", str(tmp_path / "run")])
    summary = check_artifacts(tmp_path / "run", 1)
    assert summary["exact"]["log_partition"] == 0
    assert summary["exact"]["map"]["clusters"] == [[0]]


def test_expression_preprocessing_order_and_centering():
    x = np.array([[1, 2, 1], [1, 4, 9], [1, 6, 3]], dtype=float)
    actual = expression_affinities(x, top_genes=1, epsilon=0.1)
    # Feature 2 has greatest variance BEFORE logging; feature 0 is constant.
    log_values = np.log(x[:, 2] + 0.1)
    pair_values = np.array([-abs(log_values[i] - log_values[j])
                            for i, j in [(0, 1), (0, 2), (1, 2)]])
    expected = pair_values - pair_values.mean()
    np.testing.assert_allclose(actual[np.triu_indices(3, 1)], expected, atol=1e-15)
    np.testing.assert_allclose(actual, actual.T)
    np.testing.assert_array_equal(np.diag(actual), 0)
    assert abs(actual[np.triu_indices(3, 1)].mean()) < 1e-15


@pytest.mark.parametrize("x", [[], [[-1, 2]], [[np.nan]], [[np.inf]], np.empty((0, 3))])
def test_invalid_expression(x):
    with pytest.raises(ValueError):
        expression_affinities(x)


@pytest.mark.parametrize("options", [{"top_genes": 0}, {"epsilon": 0}, {"epsilon": np.inf}])
def test_invalid_expression_options(options):
    with pytest.raises(ValueError):
        expression_affinities([[1, 2]], **options)


def test_invalid_synthetic_size(tmp_path):
    with pytest.raises(SystemExit):
        main(["--n-items", "0", "--output-dir", str(tmp_path / "unused")])
    assert not (tmp_path / "unused").exists()


def test_reject_invalid_score_matrix_without_output(tmp_path):
    source = tmp_path / "bad.npy"
    np.save(source, [[0, 1], [2, 0]])
    with pytest.raises(ValueError, match="symmetric"):
        main(["--scores", str(source), "--output-dir", str(tmp_path / "unused")])
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("objective", ["within", "within-minus-across"])
def test_objective_cli_selector_removed(tmp_path, objective):
    output = tmp_path / "unused"
    with pytest.raises(SystemExit) as error:
        main(["--objective", objective, "--output-dir", str(output)])
    assert error.value.code == 2
    assert not output.exists()
