"""Render selected figures from the original BRCA-11 expression files.

Repository Figures 1, 3 and 4 use expression-derived affinities; published
scores and marginals are verification targets only. Repository Figure 2 is a
redraw of digitized published coordinates, not a simulation.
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
from matplotlib.colors import LinearSegmentedColormap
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


# Styling measured from page 8 of the proceedings PDF; not numerical inputs.
PAPER_SIZE = (6.4, 4.8)
PAPER_FONT = "STIXGeneral"
HEATMAP_PALETTE = (
    "#3c0153", "#411e68", "#433178", "#434283", "#445388", "#47638a",
    "#4a718c", "#50818c", "#568f8b", "#5d9f88", "#67ad81", "#75bb76",
    "#87c76a", "#9dd258", "#b9db47", "#dae13c", "#f7e642",
)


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
    """Load the PDF-derived reference scores and validate their pair identities."""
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


def heatmap(matrix, labels, *, log=False):
    """Recreate the paper's heatmap layout using recomputed values."""
    fig = plt.figure(figsize=PAPER_SIZE)
    ax = fig.add_axes((.1208, .0294, .6699, .8932))
    cax = fig.add_axes((.8383, .0294, .0335, .8932))
    n = len(labels)
    cmap = LinearSegmentedColormap.from_list("paper-heatmap", HEATMAP_PALETTE).with_extremes(bad="white")
    values = np.ma.array(matrix, mask=np.eye(n, dtype=bool))
    low, high = float(np.min(matrix)), float(np.max(matrix))
    image = ax.imshow(values, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
    np.testing.assert_array_equal(image.get_array().data, matrix)
    ax.set_xticks(range(n), labels, rotation=-30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), labels)
    ax.xaxis.tick_top()
    ax.tick_params(length=3.5, width=.8, labelsize=8, labelfontfamily=PAPER_FONT)
    ax.set_xticks(np.arange(n + 1) - .5, minor=True)
    ax.set_yticks(np.arange(n + 1) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", top=False, bottom=False, left=False)
    for i, j in zip(*np.where(~np.eye(n, dtype=bool))):
        value = matrix[i, j]
        color = "black" if value > (low + high) / 2 else "white"
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", color=color,
                fontsize=8, fontfamily=PAPER_FONT)
    for a, b in [("62da", "74ca"), ("d6fa", "62da"), ("d6fa", "74ca")]:
        i, j = labels.index(a), labels.index(b)
        ax.add_patch(Rectangle((j - .512, i - .512), 1.024, 1.024, fill=False,
                               edgecolor="#e07f72", linewidth=1.6, clip_on=False, zorder=4))
    ax.spines[:].set_visible(False)
    ticks = np.arange(-600, 1, 100) if log else np.arange(-100, 101, 50)
    bar = fig.colorbar(image, cax=cax, ticks=ticks)
    bar.ax.tick_params(labelsize=8, labelfontfamily=PAPER_FONT)
    bar.set_label("Log Marginal Prob" if log else "Similarity", rotation=270,
                  labelpad=12, fontsize=8, fontfamily=PAPER_FONT)
    return fig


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
    from clustering_reproduction.original_brca import load_original, load_settings, SOURCE_DIR
    from greenberg_clustering.paper_model import fit_paper, preprocess_expression

    original = root / SOURCE_DIR
    settings_path = root / "config/original_brca.yaml"
    settings = load_settings(settings_path)
    loaded = load_original(original)
    labels = loaded["labels"].tolist()
    prepared = preprocess_expression(loaded["expression"], top_genes=settings["top_genes"],
                                     epsilon=settings["epsilon"], log_base=settings["log_base"])
    scores = prepared.scores
    model = fit_paper(scores, temperature=cfg["temperature"]) if inference else None
    logs = model.pairwise_log_marginals() if model is not None else None

    # Everything numerical above is derived from the historical expression.
    # Never fit, reorder, or replace values using the PDF-derived reference.
    source, frame, reference_scores = load_scores(paths["source"], paths["scores"])
    if labels != source["labels"]:
        raise ValueError("published reference label order differs from original expression")
    score_errors = (scores - reference_scores)[frame.i, frame.j]
    max_score_error = float(np.max(np.abs(score_errors)))
    score_tolerance = cfg["verification"]["maximum_pdf_score_error"]
    if max_score_error > score_tolerance:
        raise AssertionError(f"expression-derived scores disagree with published Figure 2: {max_score_error}")
    rounded_scores = upper_matrix(source["score_upper_rows"])
    rounded_score_error = float(np.max(np.abs(scores - rounded_scores)))
    if not np.array_equal(np.round(scores, 1), rounded_scores):
        raise AssertionError("expression-derived scores disagree with rounded Figure 4 annotations")
    transforms = metadata["extraction_provenance"]["transforms"]
    verification = {
        "figure2_vector_scores": {
            "max_absolute_error": max_score_error,
            "max_absolute_error_pdf_points": max_score_error / abs(transforms["figure2_x"][0]),
            "rmse": float(np.sqrt(np.mean(score_errors ** 2))),
            "tolerance": score_tolerance,
            "passed": True,
        },
        "figure4_rounded_scores": {
            "max_absolute_error": rounded_score_error,
            "rounded_to_one_decimal_equal": True,
            "passed": True,
        },
    }
    for path in (settings_path, original / "official_retirement_manifest.tsv",
                 original / "sample_mapping.json"):
        metadata["source_files"][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata.update({
        "data_kind": "original historical TCGA-BRCA HTSeq-FPKM-UQ expression (not raw sequencing reads)",
        "original_expression_reproduced": True,
        "original_files_verified": loaded["file_checks"],
        "preprocessing": prepared.metadata,
        "published_values_used_only_for_validation": True,
        "labels": labels, "n_items": len(scores), "n_pairs": len(frame),
        "objective": "sum of within-cluster pairwise scores; Gibbs cluster energies",
        "temperature": cfg["temperature"],
        "specification_audit": json.loads(paths["specification"].read_text()),
        "score_matrix": scores.tolist(),
        "max_score_error_vs_rounded_figure4": rounded_score_error,
        "verification": verification,
    })
    if model is not None:
        computed = logs[frame.i, frame.j]
        vector_reference = np.asarray(frame.published_log_pair_reference)
        error = computed - vector_reference
        rounded_reference = upper_matrix(source["reference_log_pair_upper_rows"])
        rounded_values = rounded_reference[frame.i, frame.j]
        maximum = float(np.max(np.abs(error)))
        if maximum > cfg["verification"]["maximum_pdf_log_marginal_error"]:
            raise AssertionError(f"computed marginals disagree with published Figure 2: {maximum}")
        rounded_computed = np.round(computed, 1)
        if not np.array_equal(rounded_computed, rounded_values):
            raise AssertionError("computed marginals disagree with rounded Figure 5 annotations")
        # The numeric transcription does not distinguish signed zeros. Only
        # 6a88/0232 (and its mirror) are printed as -0.0 in the paper.
        negative_zero = (rounded_computed == 0) & np.signbit(rounded_computed)
        signed_pairs = set(zip(frame.patient_i[negative_zero], frame.patient_j[negative_zero]))
        if signed_pairs != {("6a88", "0232")}:
            raise AssertionError("computed marginals disagree with signed zero labels in Figure 5")
        if not np.isfinite(logs).all():
            raise AssertionError("nonfinite exact log marginals")
        verification.update({
            "figure2_vector_reference": {
                "max_absolute_error": maximum,
                "max_absolute_error_pdf_points": maximum / abs(transforms["figure2_y"][0]),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "tolerance": cfg["verification"]["maximum_pdf_log_marginal_error"],
                "passed": True,
            },
            "figure5_rounded_reference": {
                "max_absolute_error": float(np.max(np.abs(computed - rounded_values))),
                "rounded_to_one_decimal_equal": True,
                "signed_zeros_equal": True,
                "passed": True,
            },
        })
        metadata.update({
            "inference": "exact ClusterTrellis, computed from expression-derived scores",
            "log_partition": model.log_partition,
            "log_marginal_matrix": logs.tolist(),
            "pairs": [
                {"i": int(row.i), "j": int(row.j),
                 "patient_i": row.patient_i, "patient_j": row.patient_j,
                 "score": float(scores[row.i, row.j]),
                 "figure2_vector_x_reference": float(row.score),
                 "computed_log_marginal": float(logs[row.i, row.j]),
                 "figure2_vector_y_reference": float(row.published_log_pair_reference),
                 "figure5_rounded_reference": float(rounded_reference[row.i, row.j])}
                for row in frame.itertuples(index=False)
            ],
        })
    return root, labels, scores, logs, metadata


def _save(fig, root, output, figure_id, metadata, *, bbox_inches=None):
    output = Path(output) if output is not None else Path(DEFAULT_OUTPUTS[figure_id])
    output = output if output.is_absolute() else root / output
    if output.suffix.lower() != ".png":
        plt.close(fig)
        raise ValueError("--output must name a PNG file")
    output.parent.mkdir(parents=True, exist_ok=True)
    svg = output.with_suffix(".svg")
    try:
        fig.savefig(output, dpi=180, bbox_inches=bbox_inches)
        fig.savefig(svg, bbox_inches=bbox_inches)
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
    """Paper Figure 2: expression-derived energies versus exact log marginals."""
    root, labels, scores, logs, metadata = _score_context(project_root, inference=True)
    assert logs is not None
    ix = np.triu_indices(len(labels), 1)
    fig = plt.figure(figsize=PAPER_SIZE)
    ax = fig.add_axes((.125, .11, .775, .77))
    highlighted = [("74ca", "62da", "#66c2a5"), ("74ca", "d6fa", "#d53e4f"),
                   ("62da", "d6fa", "#fdae61")]
    excluded = {tuple(sorted((labels.index(a), labels.index(b)))) for a, b, _ in highlighted}
    regular = [(i, j) for i, j in zip(*ix) if (i, j) not in excluded]
    series = [(regular, ax.scatter([scores[i, j] for i, j in regular],
                                  [logs[i, j] for i, j in regular], s=36, color="#3288bd", linewidths=1))]
    for a, b, color in highlighted:
        i, j = labels.index(a), labels.index(b)
        artist = ax.scatter(scores[i, j], logs[i, j], marker="*", s=36, color=color,
                            linewidths=1.5, label=f"{a} & {b}", zorder=4)
        series.append(([(i, j)], artist))
    for pairs, artist in series:
        np.testing.assert_array_equal(artist.get_offsets(),
                                      [[scores[i, j], logs[i, j]] for i, j in pairs])
    metadata["figure_status"] = "energies and exact log marginals recomputed from original BRCA-11 expression"
    # Read the axis bounds from the PDF's spine locations; don't fit them.
    ax.set(xticks=np.arange(-100, 101, 50), yticks=np.arange(-600, 1, 100),
           xlim=(-119.251, 142.300), ylim=(-695.732, 39.381))
    ax.tick_params(labelsize=10, labelfontfamily=PAPER_FONT)
    ax.set_xlabel("Pairwise Log Energies", fontsize=10, fontfamily=PAPER_FONT)
    ax.set_ylabel("Pairwise Log Marginals", fontsize=10, fontfamily=PAPER_FONT)
    ax.set_title("Pairwise Energies and Marginals", fontsize=12, fontfamily=PAPER_FONT)
    ax.legend(loc="lower right", prop={"family": PAPER_FONT, "size": 10})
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
    return _save(fig, root, output, "2", metadata, bbox_inches="tight")


def figure_3(project_root: str | Path = ".", output: str | Path | None = None):
    """Paper Figure 4: pairwise energies recomputed from original expression."""
    root, labels, scores, _, metadata = _score_context(project_root)
    fig = heatmap(scores, labels)
    metadata["figure_status"] = "pairwise energies recomputed from original BRCA-11 expression"
    metadata["verification"]["plotted_matrix_equal_expression_scores"] = True
    return _save(fig, root, output, "3", metadata)


def figure_4(project_root: str | Path = ".", output: str | Path | None = None):
    """Paper Figure 5: exact log marginals recomputed from original expression."""
    root, labels, _, logs, metadata = _score_context(project_root, inference=True)
    assert logs is not None
    fig = heatmap(logs, labels, log=True)
    metadata["figure_status"] = "exact log marginals recomputed from original BRCA-11 expression"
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
