"""Run full, complement-closed sparse, and hierarchical clustering inference."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform

from greenberg_clustering import ClusterTrellis, TreeTrellis, correlation_log_energies
from greenberg_clustering.supports import hierarchical_tree, paired_atom_sparse


def expression_affinities(expression: np.ndarray, top_genes: int = 3000,
                          epsilon: float = 1e-8) -> np.ndarray:
    """Section 5.2-style preprocessing, samples x genes, not an exact replication.

    Select raw-expression high-variance features, log(x+epsilon), then centered
    exp(-Euclidean distance). Epsilon and score scaling are explicit choices;
    original patient identifiers, input values, and all original settings are
    not provided by the attached paper.
    """
    x = np.asarray(expression, dtype=float)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("expression must be a nonempty, finite, nonnegative samples x genes matrix")
    if top_genes < 1 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("top_genes and epsilon must be positive")
    chosen = np.argsort(-x.var(axis=0), kind="stable")[:top_genes]
    x = np.log(x[:, chosen] + epsilon)
    similarities = np.exp(-pdist(x, metric="euclidean"))
    if len(similarities):
        similarities -= similarities.mean()
    return squareform(similarities) if len(x) > 1 else np.zeros((1, 1))


def synthetic_scores(n: int, seed: int) -> np.ndarray:
    """Synthetic planted affinities, not TCGA observations."""
    rng = np.random.default_rng(seed)
    group = np.arange(n) // 3
    scores = np.where(group[:, None] == group[None, :], 1.5, -0.65)
    noise = rng.normal(0, 0.55, (n, n))
    scores = scores + (noise + noise.T) / 2
    np.fill_diagonal(scores, 0)
    return scores


def load_matrix(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    return np.loadtxt(path, delimiter=",", ndmin=2)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--scores", type=Path, help="symmetric zero-diagonal signed affinities, CSV or NPY")
    source.add_argument("--expression", type=Path, help="nonnegative samples x genes, CSV or NPY")
    parser.add_argument("--n-items", type=int, default=11, help="synthetic dataset size (default: 11)")
    parser.add_argument("--seed", type=int, default=3353)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--objective", choices=["within", "within-minus-across"], default="within-minus-across")
    parser.add_argument("--top-genes", type=int, default=3000)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--score-scale", type=float, default=1.0)
    parser.add_argument("--max-items", type=int, default=18, help="allocation guard; does not make large runs fast")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if not args.scores and not args.expression and (args.n_items < 1 or args.n_items > args.max_items):
        parser.error("n-items must lie between 1 and max-items")
    if not np.isfinite(args.score_scale) or args.score_scale <= 0:
        parser.error("score-scale must be finite and positive")
    if args.scores:
        scores, data_source = load_matrix(args.scores), str(args.scores.resolve())
    elif args.expression:
        expression = load_matrix(args.expression)
        if expression.ndim == 2 and len(expression) > args.max_items:
            parser.error("expression sample count exceeds max-items")
        scores = expression_affinities(expression, args.top_genes, args.epsilon)
        data_source = str(args.expression.resolve())
    else:
        scores, data_source = synthetic_scores(args.n_items, args.seed), "synthetic planted signed affinities; not TCGA"
    scores = scores * args.score_scale
    start = time.perf_counter()
    energies = correlation_log_energies(scores, temperature=args.temperature,
                                       objective=args.objective, max_items=args.max_items)
    full = ClusterTrellis(energies, max_items=args.max_items).fit()
    exact_pairs = full.pairwise_marginals()
    elapsed = time.perf_counter() - start
    sparse = paired_atom_sparse(len(scores), energies).fit()
    tree = hierarchical_tree(scores, energies)
    sparse_pairs, tree_pairs = sparse.pairwise_marginals(), tree.pairwise_marginals()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, matrix in {"scores": scores, "pairwise_exact": exact_pairs,
                         "pairwise_sparse": sparse_pairs, "pairwise_tree": tree_pairs}.items():
        np.savetxt(out / f"{name}.csv", matrix, delimiter=",", fmt="%.12g")
    report = {
        "source": data_source, "n_items": len(scores), "seed": args.seed,
        "temperature": args.temperature, "objective": args.objective,
        "score_scale": args.score_scale,
        "expression_preprocessing": ({"top_genes": args.top_genes, "epsilon": args.epsilon}
                                      if args.expression else None),
        "exact": {"vertices": full.n_vertices, "log_partition": full.log_partition,
                  "map": asdict(full.map_clustering()), "seconds_including_energies_and_marginals": elapsed,
                  "expected_clusters": sum(full.cluster_marginals().values())},
        "paired_atom_sparse": {"vertices": sparse.n_vertices, "log_partition": sparse.log_partition,
                               "map": asdict(sparse.map_clustering()),
                               "retained_probability_mass": float(np.exp(sparse.log_partition - full.log_partition))},
        "hierarchical_tree": {"vertices": len(tree.energies), "log_partition": tree.log_partition,
                              "map": asdict(tree.map_clustering()),
                              "retained_probability_mass": float(np.exp(tree.log_partition - full.log_partition))},
    }
    # Restricted-support distributions are exact on their support, approximate
    # relative to the full model. Their Z cannot exceed the full model's Z.
    assert sparse.log_partition <= full.log_partition + 1e-10
    assert tree.log_partition <= full.log_partition + 1e-10
    assert np.allclose(exact_pairs, exact_pairs.T)
    assert np.allclose(np.diag(exact_pairs), 1)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    for ax, matrix, title in zip(axes, [scores, exact_pairs, sparse_pairs, tree_pairs],
                                 ["Signed affinities", "Exact P(same cluster)",
                                  "Paired-atom sparse", "Hierarchy cuts"]):
        limits = {"vmin": 0, "vmax": 1} if ax is not axes[0] else {}
        image = ax.imshow(matrix, cmap="viridis" if limits else "coolwarm", **limits)
        ax.set_title(title)
        ax.set_xlabel("Observation")
        ax.set_ylabel("Observation")
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.suptitle(f"Clustering uncertainty: {len(scores)} observations ({'synthetic' if not args.scores and not args.expression else 'user data'})")
    fig.savefig(out / "uncertainty.png", dpi=170)
    plt.close(fig)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Artifacts: {out.resolve()}")
    return report


if __name__ == "__main__":
    main()
