"""Aggregate measured TCGA results; no model selection or inference occurs here."""

import argparse
from contextlib import redirect_stdout, redirect_stderr
import html
import json
from pathlib import Path
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def table_markdown(frame: pd.DataFrame) -> str:
    """Small dependency-free Markdown table with explicit missing values."""
    columns = list(frame.columns)
    def value(x):
        if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.5g}"
        return str(x).replace("|", "\\|")
    lines = ["| " + " | ".join(map(str, columns)) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    lines += ["| " + " | ".join(value(x) for x in row) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def generate_report(config_path: Path, manifest: Path, output_dir: Path, sources_path: Path):
    config = yaml.safe_load(config_path.read_text())
    provenance = json.loads(manifest.read_text())
    datasets, settings = list(config["cohorts"]), list(config["settings"])
    rows, reports, diagnostics = [], {}, {}
    for dataset in datasets:
        for setting in settings:
            report = json.loads((output_dir / dataset / setting / "metrics.json").read_text())
            if report["dataset"] != dataset or report["setting"] != setting:
                raise ValueError("evaluation identity mismatch")
            if report["n_items"] != len(provenance["cohorts"][dataset]["samples"]):
                raise ValueError("evaluation versus manifest sample-count mismatch")
            reports[dataset, setting] = report
            diagnostics[dataset, setting] = json.loads((output_dir / "prepared" / dataset / f"{setting}.json").read_text())
            for method, metrics in report["methods"].items():
                row = {"dataset": dataset, "setting": setting, "kernel": report["kernel"],
                       "temperature": report["temperature"], "n_items": report["n_items"],
                       "n_features": report["n_features"], "method": method,
                       **{key: value for key, value in metrics.items() if not isinstance(value, (list, dict))}}
                rows.append(row)
    expected_runs = len(datasets) * len(settings)
    if len(reports) != expected_runs or len(rows) != expected_runs * 8:
        raise ValueError("missing evaluation runs/methods")
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "evaluation.csv", index=False)
    sample_rows = []
    for dataset in datasets:
        cohort = provenance["cohorts"][dataset]
        sample_rows.append({"dataset": dataset, "patients": len(cohort["samples"]),
                            "labels": cohort["label_type"],
                            "projects": ", ".join(sorted({s["project"] for s in cohort["samples"]}))})
    cohort_frame = pd.DataFrame(sample_rows)
    exact = frame[frame.method == "exact"][["dataset", "setting", "n_clusters", "expected_clusters", "ari", "brier", "seconds"]]
    approximations = frame[frame.method.isin(["tree", "paired_atom", "perturb_map", "exact_mc"])][[
        "dataset", "setting", "method", "pairwise_rmse_vs_exact", "retained_mass", "map_energy_regret", "seconds"]]
    reference = "median_t1" if "median_t1" in settings else settings[0]
    baseline = frame[(frame.setting == reference) & frame.method.isin(["exact", "kmeans", "ward", "average"])][[
        "dataset", "method", "n_clusters", "ari", "nmi", "brier", "silhouette"]]
    diagnostic_rows = [{"dataset": dataset, "setting": setting,
                        "distance_median": d["distance_median"], "score_sd": d["score_sd"],
                        "bandwidth": d["bandwidth"], "underflow_pairs": d["similarity_zero_count"]}
                       for (dataset, setting), d in diagnostics.items()]
    diagnostic_frame = pd.DataFrame(diagnostic_rows)
    literal_flags = [dataset for dataset in datasets
                     if (dataset, "paper_literal") in diagnostics and diagnostics[dataset, "paper_literal"]["warnings"]]
    measured_warnings = []
    for dataset in datasets:
        for setting in settings:
            for warning in diagnostics[dataset, setting]["warnings"]:
                measured_warnings.append(f"- **{dataset}/{setting}:** {warning}")
    mass_flags = frame[(frame.method == "paired_atom") & (frame.retained_mass < 0.01)]
    paper = provenance["cohorts"].get("paper_brca")
    eligibility = (f"Current clinical criteria identify {paper['selection_audit'][0]['clinical_eligible_cases']} eligible cases; "
                   f"{len(paper['samples'])} were selected with open primary-tumor expression files." if paper else "No paper-eligible cohort configured.")
    source_block = sources_path.read_text().strip()
    lines = ["# Real TCGA clustering-uncertainty evaluation", "",
        "## Scope and reproduction status", "",
        f"- **Data release:** {provenance['gdc_status']['data_release']}; metadata retrieved {provenance['retrieved_utc']}. The API release response is saved with the raw requests.[4]",
        f"- **Downloaded resources:** {provenance['n_unique_files']} open expression files, {provenance['expected_download_bytes']} bytes; each accepted file matches its GDC size and MD5. Additional SHA-256 receipts and exact case/sample/aliquot joins are retained locally.",
        f"- **Paper eligibility:** {eligibility} The paper specifies African American women with Stage I breast cancer and reports 11 samples.[5]",
        "- **Not an exact 2018 experimental reproduction:** original file identities and historical quantification were not confirmed. These are modern STAR-Counts FPKM-UQ summaries; GDC replaced its historical HTSeq pipeline and documents the current augmented expression transformations.[6]",
        "- Stage matching is **exact `Stage I`**, primary-disease diagnosis only. `Stage IA`/`Stage IB` are not silently included. Sex/race use repository metadata; race is not inferred genomic ancestry.",
        "- Comparison cohorts are small, seeded convenience samples, with distinct patients within and across cohorts. No survival analysis, treatment prediction, or held-out clinical validation is claimed.",
        "", "## Cohorts", "", table_markdown(cohort_frame), "",
        "## Protocol and label-untuned sensitivity settings", "",
        "- Select 3,000 protein-coding genes by variance of unlogged FPKM-UQ; apply natural log with epsilon `1e-8`. Selecting variable features then logging follows the outline in the paper; the epsilon is an explicit implementation choice.[5]",
        "- `paper_literal`: `exp(-Euclidean distance)` and off-diagonal centering, temperature 1. No hidden rescaling is applied.",
        "- `median_t05`, `median_t1`, `median_t2`: a **declared extension**, using `exp(-distance/median_distance)`, off-diagonal centering and unit standard deviation; temperatures 0.5, 1 and 2. These are a prespecified sensitivity grid, not settings selected by ARI or labels.",
        "- Exact inference uses `greenberg_clustering`: flat unlabeled partitions, within-minus-across correlation log energy, full fixed-dataset constants, stable log-space partition functions/MAP/marginals.[5]",
        "- Tree cuts and paired-atom supports are evaluated as restricted-support posterior approximations. Their retained mass is `exp(logZ_support - logZ_full)`; pairwise probabilities are renormalized on the restricted support. Paired atoms use a fixed seeded random permutation independent of labels, rather than adjacent group-ordered rows, to avoid leaking label information through input ordering.",
        f"- Perturb-and-MAP uses {config['evaluation']['gumbel_samples']} independent pairwise mean-centered Gumbel perturbations in temperature-normalized affinity units. This is a heuristic, **not exact posterior sampling**, and not a claim to recover every unpublished detail of the paper's experimental configuration.",
        f"- Exact posterior Monte Carlo uses {config['evaluation']['posterior_samples']} conditional-DP samples as a numerical sanity check. Its finite-sample RMSE is not evidence of model misspecification.",
        "- KMeans, Ward and average linkage receive the same selected log-expression features. K is chosen from 2–6 by maximum silhouette (smaller K breaks ties); no external labels enter K selection. These hard-clustering baselines do not estimate the model posterior.",
        "- ARI/NMI measure agreement of representative partitions with available labels. Brier measures squared pairwise error versus those labels; it is **descriptive**, not proof of biological probability calibration. Project/tissue labels are not breast-cancer subtype truth. Paper-cohort external scores are intentionally missing.",
        "- Approximation RMSE/MAE/max error use only unique off-diagonal pairs. Exact posterior probabilities are an inference reference, **not biological ground truth**. Baseline energy regret is relative to the specified correlation model, not a universal clustering-quality criterion.",
        "- Timing components differ: exact includes energy construction, supports reuse energies, exact Monte Carlo reuses the fitted DP, and perturb-and-MAP includes accelerator construction. Timings are measured locally and not a fair standalone scalability benchmark.",
        "", "## Measured preprocessing diagnostics", "", table_markdown(diagnostic_frame), "",
        "### Observed warnings", "", *(measured_warnings or ["No preprocessing warnings were triggered."]), "",
        "When literal affinities are near zero, partition weights are effectively equal: an uninformative posterior is a property of that specified score construction, not an inference failure. Do not interpret a nearly tied MAP partition as a confident subtype prediction.",
        f"The illustrative paired-atom support retained under 1% of full posterior mass in {len(mass_flags)} of {expected_runs} runs. This order-dependent support is deliberately not presented as a recommended sparsification method.",
        "", "## Exact inference, all prespecified settings", "", table_markdown(exact), "",
        "## Approximation error relative to exact inference", "", table_markdown(approximations), "",
        f"## Baselines at fixed reference setting `{reference}`", "",
        "This reference was specified by name, not selected for favourable label scores. All methods/settings are available in `evaluation.csv`.", "", table_markdown(baseline), "",
        "## Figures", "", "![Fixed-reference overview](evaluation_summary.png)", ""]
    for dataset in datasets:
        lines += [f"### {dataset} / {reference}", "",
                  f"![Posterior and hard co-clustering matrices]({dataset}/{reference}/uncertainty.png)", "",
                  f"![Approximate versus exact pair marginals]({dataset}/{reference}/approximation_scatter.png)", ""]
    lines += ["## Reproducibility and source layout", "",
        "The independent library lives under `src/greenberg_clustering/` and can be imported without Snakemake. `workflow/Snakefile` includes modular `.smk` rules; `workflow/scripts/evaluate.py` only adapts paths and calls the installed library. The layout follows Snakemake's documented workflow/config separation.[7]",
        "The workflow uses checkpoint-based file discovery, explicit inputs/outputs, checksum verification, retries, logs and benchmarks.[1][2] Effective configuration (including supported CLI overrides) is frozen before discovery.[3]",
        "```bash", "pixi install --locked", "pixi run tcga-dry-run", "pixi run tcga", "pixi run test", "```", "",
        "Metadata/manifest/raw resources: `resources/tcga/`. Derived expression/prepared arrays, all metrics and figures: `results/tcga/`. Execution logs: `logs/tcga/`. The Snakemake DAG can be rendered with `pixi run snakemake --dag`.", "",
        "### Main limitations", "",
        "- Small convenience subsets and one seed do not establish population-level or patient-level generalization.",
        "- The current RNA-seq processing/annotation and unspecified original scaling prevent a claim of reproducing the original paper's numeric figures.",
        "- Gene selection and silhouette are computed on the evaluation subset, appropriate for exploratory clustering but not an independent predictive benchmark.",
        "- No external breast-subtype labels were supplied; zero/blank ARI values are never invented for this cohort.",
        "- The paired-atom support is order-dependent, and the hierarchy can exclude useful partitions. A high retained mass can be reassuring about this posterior but not establish biological validity.",
        "- Exact inference remains exponential; defaults cap cohorts at 12. The evaluation-only MAP accelerator trades `O(3^n)` transition memory for speed and is tested against the storage-efficient core.", "", source_block, ""]
    markdown = "\n".join(lines)
    (output_dir / "report.md").write_text(markdown)
    # Static HTML intentionally escapes values; no remote scripts or CDNs.
    sections = [f"<h1>Real TCGA clustering-uncertainty evaluation</h1><p>{html.escape(provenance['gdc_status']['data_release'])}</p>",
                "<p><strong>Independent Greenberg library + Snakemake orchestration. Exploratory research only; not clinical validation.</strong></p>",
                f"<p>{html.escape(eligibility)} Original 2018 patient identities/quantification are not confirmed.</p>",
                "<p>The literal paper-described kernel is kept separate from the declared median-bandwidth/unit-SD extension. The reference below is fixed median_t1, not selected by label agreement. Read <a href='report.md'>the full Markdown report</a> for protocol, warnings, sources and limitations; <a href='evaluation.csv'>download every method/setting</a>.</p>",
                "<h2>Cohorts</h2>", cohort_frame.to_html(index=False, escape=True),
                "<h2>Measured preprocessing warnings</h2><ul>" + "".join(f"<li>{html.escape(w)}</li>" for w in measured_warnings) + "</ul>",
                "<h2>Exact inference: all settings</h2>", exact.to_html(index=False, float_format=lambda v: f"{v:.5g}", na_rep="—", escape=True),
                "<h2>Fixed-reference overview</h2><img src='evaluation_summary.png' alt='Measured approximation RMSE and label agreement'>",
                "<h2>Approximation errors</h2>", approximations.to_html(index=False, float_format=lambda v: f"{v:.5g}", na_rep="—", escape=True),
                "<h2>Baseline comparison at fixed median_t1</h2>", baseline.to_html(index=False, float_format=lambda v: f"{v:.5g}", na_rep="—", escape=True)]
    for dataset in datasets:
        sections += [f"<h2>{html.escape(dataset)} / {html.escape(reference)}</h2>",
                     f"<img src='{dataset}/{reference}/uncertainty.png' alt='Pairwise matrices'>",
                     f"<img src='{dataset}/{reference}/approximation_scatter.png' alt='Approximation scatter'>"]
    document = "<!doctype html><html><head><meta charset='utf-8'><title>TCGA clustering evaluation</title><style>body{font-family:system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 24px;line-height:1.55}table{border-collapse:collapse;font-size:13px;display:block;overflow:auto}th,td{padding:6px 10px;border:1px solid #ddd;text-align:right}th{background:#eee}img{max-width:100%;height:auto}h2{margin-top:36px}</style></head><body>" + "\n".join(sections) + "</body></html>"
    (output_dir / "report.html").write_text(document)
    fig, axes = plt.subplots(2, len(datasets), figsize=(6 * len(datasets), 8), squeeze=False, constrained_layout=True)
    approximate_methods = ["tree", "paired_atom", "perturb_map", "exact_mc"]
    baseline_methods = ["exact", "kmeans", "ward", "average"]
    for column, dataset in enumerate(datasets):
        methods = reports[dataset, reference]["methods"]
        ax = axes[0, column]
        ax.bar(range(4), [methods[m]["pairwise_rmse_vs_exact"] for m in approximate_methods])
        ax.set_xticks(range(4), approximate_methods, rotation=20)
        ax.set_title(dataset)
        ax.set_ylabel("Pairwise RMSE vs exact")
        ax = axes[1, column]
        if reports[dataset, reference]["external_labels_available"]:
            ax.bar(range(4), [methods[m]["ari"] for m in baseline_methods], color="#358f80")
            ax.set_xticks(range(4), baseline_methods, rotation=20)
            ax.set_ylim(-1, 1.05)
            ax.set_ylabel("Adjusted Rand index")
        else:
            ax.text(0.5, 0.5, "No external breast-subtype labels\nARI intentionally not reported", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.suptitle(f"Real TCGA subsets — fixed reference {reference}; exploratory, not clinical validation")
    fig.savefig(output_dir / "evaluation_summary.png", dpi=150)
    plt.close(fig)
    verification = {"datasets": datasets, "settings": settings, "evaluation_runs": expected_runs,
                    "method_rows": len(frame), "unique_downloaded_files": provenance["n_unique_files"],
                    "expected_download_bytes": provenance["expected_download_bytes"],
                    "reference_setting": reference, "report_paths": ["report.md", "report.html", "evaluation.csv", "evaluation_summary.png"]}
    (output_dir / "report_checks.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(json.dumps(verification, indent=2))
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--sources", type=Path, default=Path("workflow/report/sources.md"))
    args = parser.parse_args(argv)
    return generate_report(args.config, args.manifest, args.output_dir, args.sources)


if __name__ == "__main__":
    if "snakemake" in globals():
        with Path(snakemake.log[0]).open("w") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                generate_report(Path(snakemake.input.config), Path(snakemake.input.manifest),
                                Path(snakemake.output.markdown).parent, Path(snakemake.input.source_block))
            except Exception:
                traceback.print_exc()
                raise
    else:
        main()
