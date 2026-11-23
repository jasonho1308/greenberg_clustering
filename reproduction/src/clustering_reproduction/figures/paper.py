"""Single-figure renderers for selected published-score paper figures.

Only vector-precision published scores enter exact inference. Figure 2 vector
ordinates and rounded Figure 5 annotations are independent verification targets.
2 redraws digitized published Figure 3 coordinates; it never runs a simulation.
No renderer calls the retired multi-figure reproduction producer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import yaml


DEFAULT_OUTPUTS = {
    "1": "results/paper/figure_1.png",
    "2": "results/paper/figure_2.png",
    "3": "results/paper/figure_3.png",
    "4": "results/paper/figure_4.png",
}


def upper_matrix(rows):
    """Expand source upper-triangle rows without rounding their values."""
    n = len(rows)
    result = np.zeros((n, n))
    for i, values in enumerate(rows):
        if len(values) != n - i - 1:
            raise ValueError("malformed upper-triangle source rows")
        result[i, i + 1:] = result[i + 1:, i] = values
    return result


def load_scores(source_path, scores_path):
    """Load the original vector-precision CSV and validate pair identities."""
    source = json.loads(Path(source_path).read_text())
    labels = source["labels"]
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate source labels")
    frame = pd.read_csv(scores_path)
    n = len(labels)
    expected = {(i, j) for i in range(n) for j in range(i + 1, n)}
    if len(frame) != len(expected) or set(zip(frame.i, frame.j)) != expected:
        raise ValueError("missing/duplicate source pairs")
    matrix = np.zeros((n, n))
    for row in frame.itertuples(index=False):
        if row.patient_i != labels[row.i] or row.patient_j != labels[row.j]:
            raise ValueError("pair identity disagrees with source label order")
        matrix[row.i, row.j] = matrix[row.j, row.i] = row.score
    if (not np.isfinite(matrix).all() or
            np.max(np.abs(matrix - upper_matrix(source["score_upper_rows"]))) > .051):
        raise ValueError("vector scores disagree with the independently transcribed Figure 4")
    return source, frame, matrix


def heatmap(ax, matrix, labels, title, *, log=False):
    """Preserve the selected heatmaps' original appearance and annotations."""
    n = len(labels)
    cmap = plt.get_cmap("viridis").with_extremes(bad="white")
    values = np.ma.array(matrix, mask=np.eye(n, dtype=bool))
    low = float(np.min(matrix))
    high = 0. if log else float(np.max(matrix))
    image = ax.imshow(values, cmap=cmap, vmin=low, vmax=high)
    ax.set_xticks(range(n), labels, rotation=-35, ha="right", fontfamily="serif")
    ax.set_yticks(range(n), labels, fontfamily="serif")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(n + 1) - .5, minor=True)
    ax.set_yticks(np.arange(n + 1) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            value = matrix[i, j]
            text = "0.0" if log and abs(value) < .05 else f"{value:.1f}"
            color = "black" if value > low + .4 * (high - low) else "white"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8)
    for a, b in [("62da", "74ca"), ("d6fa", "62da"), ("d6fa", "74ca")]:
        i, j = labels.index(a), labels.index(b)
        ax.add_patch(Rectangle((j - .49, i - .49), .98, .98, fill=False,
                               edgecolor="#d98073", linewidth=2))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=28, fontsize=12)
    return image


def _context(project_root, keys):
    root = Path(project_root).resolve()
    cfg = yaml.safe_load((root / "config/paper.yaml").read_text())
    if cfg["objective"] != "within":
        raise ValueError("published-figure profile requires the within score convention")
    paths = {key: root / Path(cfg[key]) for key in keys}
    provenance = json.loads((root / cfg["extraction_provenance"]).read_text())
    metadata = {
        "schema_version": 1,
        "configuration": cfg,
        "source_files": {
            str(path.relative_to(root)) if path.is_relative_to(root) else str(path):
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [root / "config/paper.yaml", *paths.values()]
        },
        "extraction_provenance": provenance,
        "original_expression_reproduced": False,
    }
    return root, cfg, paths, metadata


def _score_context(project_root, *, inference=False):
    root, cfg, paths, metadata = _context(project_root, (
        "source", "scores", "extraction_provenance", "specification"))
    source, frame, scores = load_scores(paths["source"], paths["scores"])
    metadata.update({
        "data_kind": "vector-precision published scores, NOT original RNA-seq expression",
        "labels": source["labels"], "n_items": len(scores), "n_pairs": len(frame),
        "objective": "sum of within-cluster pairwise scores; Gibbs cluster energies",
        "temperature": cfg["temperature"],
        "specification_audit": json.loads(paths["specification"].read_text()),
        "source_limitations": source["limits"],
        "score_matrix": scores.tolist(),
        "max_score_error_vs_rounded_figure4": float(np.max(np.abs(
            scores - upper_matrix(source["score_upper_rows"])))),
    })
    logs = None
    if inference:
        # Reference ordinates/annotations do not enter fit_paper or its inputs.
        from greenberg_clustering.paper_model import fit_paper
        model = fit_paper(scores, temperature=cfg["temperature"])
        logs = model.pairwise_log_marginals()
        computed = logs[frame.i, frame.j]
        vector_reference = np.asarray(frame.published_log_pair_reference)
        error = computed - vector_reference
        rounded_reference = upper_matrix(source["reference_log_pair_upper_rows"])
        rounded_values = rounded_reference[frame.i, frame.j]
        maximum = float(np.max(np.abs(error)))
        if maximum > cfg["verification"]["maximum_pdf_log_marginal_error"]:
            raise AssertionError(f"computed marginals disagree with published Figure 2: {maximum}")
        rounded_equal = bool(np.array_equal(np.round(computed, 1), rounded_values))
        if not rounded_equal:
            raise AssertionError("computed marginals disagree with rounded Figure 5 annotations")
        if not np.isfinite(logs).all():
            raise AssertionError("nonfinite exact log marginals")
        metadata.update({
            "inference": "exact ClusterTrellis, computed from scores only",
            "log_partition": model.log_partition,
            "log_marginal_matrix": logs.tolist(),
            "verification": {
                "figure2_vector_reference": {
                    "max_absolute_error": maximum,
                    "rmse": float(np.sqrt(np.mean(error ** 2))),
                    "tolerance": cfg["verification"]["maximum_pdf_log_marginal_error"],
                    "passed": True,
                },
                "figure5_rounded_reference": {
                    "max_absolute_error": float(np.max(np.abs(computed - rounded_values))),
                    "rounded_to_one_decimal_equal": rounded_equal,
                    "passed": rounded_equal,
                },
            },
            "pairs": [
                {"i": int(row.i), "j": int(row.j),
                 "patient_i": row.patient_i, "patient_j": row.patient_j,
                 "score": float(scores[row.i, row.j]),
                 "computed_log_marginal": float(logs[row.i, row.j]),
                 "figure2_vector_y_reference": float(row.published_log_pair_reference),
                 "figure5_rounded_reference": float(rounded_reference[row.i, row.j])}
                for row in frame.itertuples(index=False)
            ],
        })
    return root, source, scores, logs, metadata


def _save(fig, root, output, figure_id, metadata):
    output = Path(output) if output is not None else Path(DEFAULT_OUTPUTS[figure_id])
    output = output if output.is_absolute() else root / output
    if output.suffix.lower() != ".png":
        plt.close(fig)
        raise ValueError("--output must name a PNG file")
    output.parent.mkdir(parents=True, exist_ok=True)
    svg = output.with_suffix(".svg")
    try:
        fig.savefig(output, dpi=180, bbox_inches="tight")
        fig.savefig(svg, bbox_inches="tight")
    finally:
        plt.close(fig)
    image = mpimg.imread(output)
    svg_text = svg.read_text()
    if "<svg" not in svg_text:
        raise AssertionError("missing SVG document")
    metadata.update({
        "figure_id": figure_id,
        "outputs": {"png": str(output), "svg": str(svg)},
        "render_verification": {
            "png_size_pixels": [int(image.shape[1]), int(image.shape[0])],
            "png_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "svg_sha256": hashlib.sha256(svg.read_bytes()).hexdigest(),
            "svg_document_present": True,
            "plot_values_equal_source_arrays": True,
        },
    })
    verification = output.with_suffix(".verification.json")
    verification.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def figure_1(project_root: str | Path = ".", output: str | Path | None = None):
    """Figure 2: energies versus freshly computed exact log marginals."""
    root, source, scores, logs, metadata = _score_context(project_root, inference=True)
    assert logs is not None
    labels = source["labels"]
    ix = np.triu_indices(len(labels), 1)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    highlighted = [("74ca", "62da", "#66c2a5"), ("74ca", "d6fa", "#d53e4f"),
                   ("62da", "d6fa", "#fdae61")]
    excluded = {tuple(sorted((labels.index(a), labels.index(b)))) for a, b, _ in highlighted}
    regular = [(i, j) for i, j in zip(*ix) if (i, j) not in excluded]
    series = [(regular, ax.scatter([scores[i, j] for i, j in regular],
                                  [logs[i, j] for i, j in regular], s=25, color="#3288bd"))]
    for a, b, color in highlighted:
        i, j = labels.index(a), labels.index(b)
        artist = ax.scatter(scores[i, j], logs[i, j], marker="*", s=140, color=color,
                            label=f"{a} & {b}", zorder=4)
        series.append(([(i, j)], artist))
    for pairs, artist in series:
        np.testing.assert_array_equal(artist.get_offsets(),
                                      [[scores[i, j], logs[i, j]] for i, j in pairs])
    metadata["figure_status"] = "exact marginals recomputed from published vector-precision scores"
    ax.set(xlabel="Pairwise Log Energies", ylabel="Pairwise Log Marginals",
           title="Figure 2: energies versus library-computed exact log marginals")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, root, output, "1", metadata)


def figure_2(project_root: str | Path = ".", output: str | Path | None = None):
    """Figure 3: digitized published reference, explicitly NOT a simulation."""
    root, cfg, paths, metadata = _context(project_root, (
        "figure3_reference", "extraction_provenance"))
    reference = pd.read_csv(paths["figure3_reference"])
    values = reference[["x", "y"]].to_numpy()
    expected = metadata["extraction_provenance"]["figure3_reference_point_count"]
    if len(values) != expected or not np.isfinite(values).all():
        raise ValueError("invalid digitized Figure 3 reference coordinates")
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    artist = ax.scatter(reference.x, reference.y, s=27, color="#1f77b4")
    np.testing.assert_array_equal(artist.get_offsets(), values)
    ax.set(xlabel="Published exact pairwise log marginal",
           ylabel="Published approximate pairwise log marginal",
           xlim=(-4.75, .15), ylim=(-2.55, -.2),
           title="Figure 3 — digitized published reference, NOT a new simulation")
    metadata.update({
        "data_kind": "digitized published Figure 3 reference coordinates",
        "figure_status": "digitized published reference, NOT a new simulation",
        "new_simulation": False, "inference_executed": False,
        "original_figure3_settings_confirmed": False,
        "n_points": len(reference), "reference_coordinates": values.tolist(),
        "verification": {"plotted_coordinates_equal_digitized_reference": True,
                         "point_count_matches_extraction_provenance": True},
    })
    return _save(fig, root, output, "2", metadata)


def figure_3(project_root: str | Path = ".", output: str | Path | None = None):
    """Figure 4: published vector-precision energies, no new preprocessing."""
    root, source, scores, _, metadata = _score_context(project_root)
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    im = heatmap(ax, scores, source["labels"], "Figure 4: pairwise energies", log=False)
    np.testing.assert_array_equal(im.get_array().data, scores)
    fig.colorbar(im, ax=ax, shrink=.9, label="Pairwise log energy")
    metadata["figure_status"] = "published vector-precision pairwise scores redrawn"
    metadata["verification"] = {"plotted_matrix_equal_input_scores": True,
                                "rounded_figure4_score_tolerance": .051,
                                "passed": True}
    return _save(fig, root, output, "3", metadata)


def figure_4(project_root: str | Path = ".", output: str | Path | None = None):
    """Figure 5: log marginals recomputed, not copied from printed annotations."""
    root, source, _, logs, metadata = _score_context(project_root, inference=True)
    assert logs is not None
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    im = heatmap(ax, logs, source["labels"],
                 "Figure 5: library-computed pairwise log marginals", log=True)
    np.testing.assert_array_equal(im.get_array().data, logs)
    fig.colorbar(im, ax=ax, shrink=.9, label="Log marginal probability")
    metadata["figure_status"] = "exact log marginals recomputed from published scores, not reference annotations"
    return _save(fig, root, output, "4", metadata)


def main(figure_id, argv=None):
    """Shared CLI parser; each adapter invokes exactly its own renderer."""
    if figure_id not in DEFAULT_OUTPUTS:
        raise ValueError(f"unknown selected paper figure: {figure_id}")
    parser = argparse.ArgumentParser(description=globals()[f"figure_{figure_id}"].__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        help=f"PNG path relative to project root (default: {DEFAULT_OUTPUTS[figure_id]})")
    args = parser.parse_args(argv)
    metadata = globals()[f"figure_{figure_id}"](args.project_root, args.output)
    print(json.dumps({"figure_id": figure_id, "outputs": metadata["outputs"],
                      "verification": metadata["verification"],
                      "render_verification": metadata["render_verification"]},
                     indent=2, allow_nan=False))
    return metadata
