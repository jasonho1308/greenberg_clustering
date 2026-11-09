"""Read back actual local TCGA/wheel artifacts; no network or inference rerun.

Run from the project root with `pixi run python scripts/verify_results.py`.
The audit asserts provenance, exact identities, checksums, every run/method,
probability matrices/images, and an isolated wheel import outside the project.
"""
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import UUID
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import yaml
from greenberg_clustering.evaluation import validate_artifacts


ROOT = Path(__file__).resolve().parents[1]


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def verify():
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    base = ROOT / "results/tcga"
    meta_dir = ROOT / "resources/tcga/metadata"
    manifest = read_json(meta_dir / "cohorts.json")
    resolved = ROOT / "results/tcga/config.resolved.json"
    assert manifest["config_sha256"] == digest(resolved)
    assert json.loads(resolved.read_text()) == config
    assert set(manifest["cohorts"]) == set(config["cohorts"])
    all_samples = list(itertools.chain.from_iterable(c["samples"] for c in manifest["cohorts"].values()))
    assert len({s["case_id"] for s in all_samples}) == len(all_samples)
    assert len({s["file_id"] for s in all_samples}) == manifest["n_unique_files"] == len(manifest["files"])
    raw_records, clinical_records, request_count = {}, {}, 0
    for receipt_file in sorted((meta_dir / "api").glob("*.request.json")):
        receipt = read_json(receipt_file)
        response_file = receipt_file.with_name(receipt_file.name.replace(".request.json", ".response.json"))
        assert receipt["status_code"] == 200
        assert receipt["sha256"] == digest(response_file)
        response = read_json(response_file)
        assert not response.get("warnings")
        for hit in response.get("data", {}).get("hits", []):
            if "file_id" in hit:
                raw_records[hit["file_id"]] = hit
            elif "case_id" in hit:
                clinical_records[hit["case_id"]] = hit
        request_count += 1
    observed_bytes = 0
    for file_id, expected in manifest["files"].items():
        raw = ROOT / f"resources/tcga/raw/{file_id}.tsv"
        receipt = read_json(ROOT / f"resources/tcga/receipts/{file_id}.json")
        assert raw.stat().st_size == expected["file_size"] == receipt["bytes"]
        assert digest(raw, "md5") == expected["md5sum"] == receipt["expected_md5"] == receipt["observed_md5"]
        assert digest(raw) == receipt["sha256"]
        assert receipt["file_id"] == file_id
        assert expected["access"] == raw_records[file_id]["access"] == "open"
        source = raw_records[file_id]
        assert source["analysis"]["workflow_type"] == "STAR - Counts"
        assert len(source["cases"]) == 1
        case = source["cases"][0]
        assert case["case_id"] == expected["case_id"] and len(case["samples"]) == 1
        sample = case["samples"][0]
        assert sample["sample_id"] == expected["sample_id"]
        aliquots = [a for p in sample["portions"] for an in p["analytes"] for a in an["aliquots"]]
        assert len(aliquots) == 1 and aliquots[0]["aliquot_id"] == expected["aliquot_id"]
        assert aliquots[0]["submitter_id"] == expected["aliquot_submitter_id"]
        for key in ("file_id", "case_id", "sample_id", "aliquot_id"):
            assert str(UUID(expected[key])) == expected[key]
        observed_bytes += raw.stat().st_size
    assert observed_bytes == manifest["expected_download_bytes"]
    methods = {"exact", "tree", "paired_atom", "exact_mc", "perturb_map", "kmeans", "ward", "average"}
    expected_rows = set(itertools.product(config["cohorts"], config["settings"], methods))
    table = pd.read_csv(base / "evaluation.csv")
    actual_rows = list(table[["dataset", "setting", "method"]].itertuples(index=False, name=None))
    assert len(actual_rows) == len(set(actual_rows)) == len(expected_rows)
    assert set(actual_rows) == expected_rows
    run_count = 0
    for name, cohort in manifest["cohorts"].items():
        samples, spec = cohort["samples"], config["cohorts"][name]
        n = spec["n"] if spec["kind"] == "paper_eligibility" else sum(g["n"] for g in spec["groups"])
        assert len(samples) == n
        if spec["kind"] == "paper_eligibility":
            for sample in samples:
                clinical = clinical_records[sample["case_id"]]
                assert clinical["demographic"]["race"].lower() == spec["race"]
                assert clinical["demographic"][manifest["sex_field_used"]].lower() == spec["sex"]
                stages = {d.get("ajcc_pathologic_stage") for d in clinical["diagnoses"] if d.get("diagnosis_is_primary_disease") is True}
                assert stages.intersection(spec["stages"])
                assert sample["sample_type"] == spec["sample_type"] and sample["label"] == ""
        else:
            for group in spec["groups"]:
                assert sum(s["label"] == group["label"] and s["sample_type"] == group["sample_type"] and s["project"] == group["project"] for s in samples) == group["n"]
        for setting in config["settings"]:
            run_dir = base / name / setting
            report = validate_artifacts(run_dir, n)
            assert report["dataset"] == name and report["setting"] == setting
            assert report["kernel_metadata_verified"]
            assert report["paired_atom_order"] == np.random.default_rng(config["seed"] + 2).permutation(n).tolist()
            assert sorted(report["paired_atom_order"]) == list(range(n))
            with np.load(base / f"prepared/{name}/{setting}.npz", allow_pickle=False) as arrays:
                assert arrays["scores"].shape == (n, n) and np.isfinite(arrays["scores"]).all()
                assert arrays["sample_ids"].tolist() == [s["sample_submitter_id"] for s in samples]
                assert arrays["case_ids"].tolist() == [s["case_id"] for s in samples]
                assert arrays["log_expression"].shape == (n, config["preprocessing"]["top_genes"])
            for method, metric in report["methods"].items():
                row = table[(table.dataset == name) & (table.setting == setting) & (table.method == method)].iloc[0]
                for key in ("ari", "retained_mass", "pairwise_rmse_vs_exact"):
                    assert pd.isna(row[key]) if metric[key] is None else np.isclose(row[key], metric[key], atol=1e-14)
            run_count += 1
    wheel = ROOT / "dist/greenberg_clustering-0.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert not any(x.startswith("workflow/") for x in archive.namelist())
        for module in (ROOT / "src/greenberg_clustering").glob("*.py"):
            assert archive.read(f"greenberg_clustering/{module.name}") == module.read_bytes()
    code = "import sys,json,numpy as np; import greenberg_clustering as g; from greenberg_clustering import ClusterTrellis; assert '.whl/' in g.__file__; assert not any(x in sys.modules for x in ['snakemake','requests','pandas','sklearn','matplotlib']); x=ClusterTrellis.from_pairwise(np.array([[0.,1.],[1.,0.]])); print(json.dumps({'file':g.__file__,'version':g.__version__,'clusters':x.map_clustering().clusters,'pair':float(x.pairwise_marginals()[0,1])}))"
    with TemporaryDirectory(prefix="greenberg-wheel-", dir=os.environ.get("TMPDIR")) as scratch:
        env = {**os.environ, "PYTHONPATH": str(wheel), "PYTHONNOUSERSITE": "1"}
        completed = subprocess.run([sys.executable, "-c", code], cwd=scratch, env=env, check=True, capture_output=True, text=True)
    smoke = json.loads(completed.stdout)
    assert np.isclose(smoke["pair"], 1 / (1 + np.exp(-2)))
    tests = ET.parse(ROOT / "results/verification/pytest.xml").getroot()
    cases = tests.findall(".//testcase")
    assert cases and not tests.findall(".//failure") and not tests.findall(".//error") and not tests.findall(".//skipped")
    result = {"verified": True, "raw_files": len(manifest["files"]), "raw_bytes": observed_bytes,
              "unique_patients": len(all_samples), "api_snapshots_verified": request_count,
              "evaluation_runs": run_count, "method_rows": len(table), "pairwise_matrices": run_count * len(methods),
              "test_count": len(cases), "wheel_smoke": smoke, "wheel_sha256": digest(wheel),
              "sources_and_report_checked_separately": True,
              "snakemake_lint_note": "Only environment/container advisory remains: project intentionally uses locked Pixi, not per-rule Conda."}
    output = ROOT / "results/verification/final_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify()
