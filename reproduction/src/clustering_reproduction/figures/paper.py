"""Render the BRCA-11 heatmaps and the two scatterplots from Greenberg et al."""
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
import yaml

from clustering_reproduction.original_brca import SOURCE_DIR, load_original, load_settings
from greenberg_clustering.paper_model import fit_paper, perturb_and_map_details, preprocess_expression
from greenberg_clustering.partition_utils import empirical_pairs


DEFAULT_OUTPUTS = {
    "2": "results/paper/figure_2.png",
    "3": "results/paper/figure_3.png",
    "4": "results/paper/figure_4.png",
    "5": "results/paper/figure_5.png",
}


# Styling measured from page 8 of the proceedings PDF; not numerical inputs.
PAPER_SIZE = (6.4, 4.8)
PAPER_FONT = "STIXGeneral"
HEATMAP_PALETTE = (
    "#3c0153", "#411e68", "#433178", "#434283", "#445388", "#47638a",
    "#4a718c", "#50818c", "#568f8b", "#5d9f88", "#67ad81", "#75bb76",
    "#87c76a", "#9dd258", "#b9db47", "#dae13c", "#f7e642",
)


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


def _score_context(project_root, *, inference=False, unit_rms=False):
    root = Path(project_root).resolve()
    config = root / "config/paper.yaml"
    cfg = yaml.safe_load(config.read_text())
    original = root / SOURCE_DIR
    settings_path = root / "config/original_brca.yaml"
    settings = load_settings(settings_path)
    loaded = load_original(original)
    labels = loaded["labels"].tolist()
    prepared = preprocess_expression(loaded["expression"], top_genes=settings["top_genes"],
                                     epsilon=settings["epsilon"], log_base=settings["log_base"])
    scores = prepared.scores
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite BRCA scores")
    temperature = cfg["temperature"]
    if unit_rms:
        upper = scores[np.triu_indices(len(labels), 1)]
        # Put the affinities and the unit-scale perturbations on comparable scales.
        temperature = float(np.sqrt(np.mean(upper**2)))
    model = fit_paper(scores, temperature=temperature) if inference else None
    logs = model.pairwise_log_marginals() if model is not None else None
    if logs is not None and not np.isfinite(logs).all():
        raise ValueError("nonfinite BRCA log marginals")
    inputs = (config, settings_path, original / "official_retirement_manifest.tsv",
              original / "sample_mapping.json")
    metadata = {
        "schema_version": 2,
        "configuration": cfg,
        "source_files": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in inputs},
        "data_kind": "original historical TCGA-BRCA HTSeq-FPKM-UQ expression (not raw sequencing reads)",
        "original_expression_reproduced": True,
        "original_files_verified": loaded["file_checks"],
        "preprocessing": prepared.metadata,
        "labels": labels, "n_items": len(labels), "n_pairs": len(labels) * (len(labels) - 1) // 2,
        "objective": "sum of within-cluster pairwise scores; Gibbs cluster energies",
        "temperature": temperature,
        "score_matrix": scores.tolist(),
    }
    if model is not None:
        metadata.update({
            "inference": "exact ClusterTrellis, computed from expression-derived scores",
            "log_partition": model.log_partition,
            "log_marginal_matrix": logs.tolist(),
        })
    return root, labels, scores, logs, metadata


def _save(fig, root, output, figure_id, metadata):
    output = Path(output) if output is not None else Path(DEFAULT_OUTPUTS[figure_id])
    output = output if output.is_absolute() else root / output
    if output.suffix.lower() != ".png":
        plt.close(fig)
        raise ValueError("--output must name a PNG file")
    output.parent.mkdir(parents=True, exist_ok=True)
    svg = output.with_suffix(".svg")
    try:
        fig.savefig(output, dpi=180)
        fig.savefig(svg)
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


def figure_2(project_root: str | Path = ".", output: str | Path | None = None):
    """Paper Figure 4: pairwise energies recomputed from original expression."""
    root, labels, scores, _, metadata = _score_context(project_root)
    fig = heatmap(scores, labels)
    metadata["figure_status"] = "pairwise energies recomputed from original BRCA-11 expression"
    return _save(fig, root, output, "2", metadata)


def figure_3(project_root: str | Path = ".", output: str | Path | None = None):
    """Paper Figure 5: exact log marginals recomputed from original expression."""
    root, labels, _, logs, metadata = _score_context(project_root, inference=True)
    assert logs is not None
    fig = heatmap(logs, labels, log=True)
    metadata["figure_status"] = "exact log marginals recomputed from original BRCA-11 expression"
    return _save(fig, root, output, "3", metadata)


def figure_4(project_root: str | Path = ".", output: str | Path | None = None):
    """Greenberg et al. Figure 2: recomputed energies vs. exact log marginals."""
    root, labels, scores, logs, metadata = _score_context(project_root, inference=True)
    assert logs is not None
    i, j = np.triu_indices(len(labels), 1)
    highlighted = [("74ca", "62da", "#66c2a5"), ("74ca", "d6fa", "#d53e4f"),
                   ("62da", "d6fa", "#fdae61")]
    highlight_indices = [tuple(sorted((labels.index(a), labels.index(b)))) for a, b, _ in highlighted]
    regular = np.array([pair not in highlight_indices for pair in zip(i, j)])
    points = np.column_stack((scores[i, j], logs[i, j]))
    fig = plt.figure(figsize=PAPER_SIZE)
    ax = fig.add_axes((.125, .11, .775, .77))
    regular_points = points[regular]
    dots = ax.scatter(*regular_points.T, s=36, color="#3288bd", linewidths=1)
    np.testing.assert_array_equal(dots.get_offsets(), regular_points)
    for (a, b, color), (row, col) in zip(highlighted, highlight_indices):
        point = [[scores[row, col], logs[row, col]]]
        star = ax.scatter(*point[0], marker="*", s=36, color=color, linewidths=1.5,
                          label=f"{a} & {b}", zorder=4)
        np.testing.assert_array_equal(star.get_offsets(), point)
    ax.set(xticks=np.arange(-100, 101, 50), yticks=np.arange(-600, 1, 100),
           xlim=(-119.251, 142.300), ylim=(-695.732, 39.381))
    ax.tick_params(labelsize=10, labelfontfamily=PAPER_FONT)
    ax.set_xlabel("Pairwise Log Energies", fontsize=10, fontfamily=PAPER_FONT)
    ax.set_ylabel("Pairwise Log Marginals", fontsize=10, fontfamily=PAPER_FONT)
    ax.set_title("Pairwise Energies and Marginals", fontsize=12, fontfamily=PAPER_FONT)
    ax.legend(loc="lower right", prop={"family": PAPER_FONT, "size": 10})
    ax.spines[["top", "right"]].set_visible(False)
    metadata.update(published_figure=2, figure_status="Recomputed from original BRCA-11 expression")
    return _save(fig, root, output, "4", metadata)


def figure_5(project_root: str | Path = ".", output: str | Path | None = None):
    """Greenberg et al. Figure 3 experiment: fresh Perturb-and-MAP vs. exact inference."""
    root, labels, scores, logs, metadata = _score_context(project_root, inference=True, unit_rms=True)
    assert logs is not None
    settings = metadata["configuration"]["figure_5"]
    simulation = perturb_and_map_details(scores, temperature=metadata["temperature"],
                                         n_samples=settings["n_samples"], seed=settings["seed"])
    n_samples = len(simulation.samples)
    i, j = np.triu_indices(len(labels), 1)
    empirical = empirical_pairs(simulation.samples, len(labels))[i, j]
    counts = np.rint(empirical * n_samples).astype(int)
    exact = logs[i, j]
    seen = counts > 0
    approximate = np.log(empirical[seen])

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    low = min(float(exact.min()), -np.log(n_samples))
    ax.plot([low, 0], [low, 0], "--", color="0.55", linewidth=1, label="Equal marginals")
    if seen.any():
        dots = ax.scatter(exact[seen], approximate, s=27, color="#1f77b4", label="Observed in MAP draws")
        np.testing.assert_array_equal(dots.get_offsets(), np.column_stack((exact[seen], approximate)))
    if not seen.all():
        # Display-only markers below the smallest positive empirical probability.
        # The underlying estimate is exactly zero (log probability -infinity).
        ax.scatter(exact[~seen], np.full((~seen).sum(), -np.log(n_samples) - 0.5), marker="v",
                   s=35, color="#d95f02", label="Zero observations (log = −∞)")
    ax.set(xlabel="Exact pairwise log marginal",
           ylabel="Perturb-and-MAP pairwise log marginal",
           title=f"Approximate vs. Exact Log Marginals\nFresh simulation ({n_samples} MAP draws)")
    ax.set_ylim(bottom=-2.5)
    ax.legend()
    metadata.update({
        "published_figure": 3,
        "figure_status": "Fresh simulation from original BRCA-11 expression; original settings not confirmed",
        "new_simulation": True,
        "inference_executed": True,
        "temperature_rule": "RMS of unperturbed off-diagonal pairwise affinities",
        "perturb_and_map": simulation.metadata,
        "n_points": len(exact),
        "n_zero_estimates": int((~seen).sum()),
        "pairs": [
            {"pair": [labels[row], labels[col]], "exact_log_marginal": float(log_p),
             "co_cluster_count": int(count), "approximate_probability": float(prob),
             "approximate_log_marginal": float(np.log(prob)) if count else None}
            for row, col, log_p, count, prob in zip(i, j, exact, counts, empirical)
        ],
    })
    return _save(fig, root, output, "5", metadata)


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
                      "render_verification": metadata["render_verification"]},
                     indent=2, allow_nan=False))
    return metadata
