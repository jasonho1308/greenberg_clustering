"""Workflow/data contracts. All tiny input fixtures here are synthetic tests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml
from jsonschema import validate

from greenberg_clustering import ClusterTrellis
from greenberg_clustering.supports import paired_atom_sparse
from workflow.scripts.tcga_data import (
    assemble, checksum, download, flatten_file, paper_eligible, preprocess,
    primary_stages, select_cases, stable_seed, valid_uuid,
)


ROOT = Path(__file__).resolve().parents[1]


def config_fixture(path):
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    config["preprocessing"]["top_genes"] = 2
    path.write_text(yaml.safe_dump(config))
    return config


def case_fixture():
    return {"project": {"project_id": "TCGA-BRCA"},
            "demographic": {"race": "black or african american", "sex_at_birth": "female"},
            "diagnoses": [{"diagnosis_is_primary_disease": True, "ajcc_pathologic_stage": "Stage I"},
                          {"diagnosis_is_primary_disease": False, "ajcc_pathologic_stage": "Stage IIA"}]}


def test_exact_stage_and_primary_diagnosis_not_secondary_cancer():
    case = case_fixture()
    spec = yaml.safe_load((ROOT / "config/config.yaml").read_text())["cohorts"]["paper_brca"]
    assert primary_stages(case) == ["Stage I"]
    assert paper_eligible(case, spec, "sex_at_birth")
    case["diagnoses"][0]["ajcc_pathologic_stage"] = "Stage IA"
    assert not paper_eligible(case, spec, "sex_at_birth")
    case["diagnoses"] = [{"diagnosis_is_primary_disease": False, "ajcc_pathologic_stage": "Stage I"}]
    assert not paper_eligible(case, spec, "sex_at_birth")
    assert not primary_stages(case)


@pytest.mark.parametrize("field,value", [("race", "white"), ("sex_at_birth", "male")])
def test_paper_demographic_metadata_is_not_guessed(field, value):
    case = case_fixture()
    case["demographic"][field] = value
    spec = yaml.safe_load((ROOT / "config/config.yaml").read_text())["cohorts"]["paper_brca"]
    assert not paper_eligible(case, spec, "sex_at_birth")


def file_fixture():
    return {"file_id": "00000000-0000-4000-8000-000000000001", "file_name": "synthetic-fixture.tsv",
            "file_size": 12, "md5sum": "0" * 32, "access": "open", "analysis": {"workflow_type": "STAR - Counts"},
            "cases": [{"case_id": "00000000-0000-4000-8000-000000000002", "submitter_id": "SYNTHETIC_CASE",
                       "project": {"project_id": "TCGA-TEST"}, "samples": [
                           {"sample_id": "00000000-0000-4000-8000-000000000003", "submitter_id": "SYNTHETIC_SAMPLE",
                            "sample_type": "Primary Tumor", "portions": [{"analytes": [{"aliquots": [
                                {"aliquot_id": "00000000-0000-4000-8000-000000000004", "submitter_id": "SYNTHETIC_ALIQUOT"}]}]}]}]}]}


def test_exact_uuid_join_retains_all_distinct_identifiers():
    record = flatten_file(file_fixture())
    assert len({record[k] for k in ["file_id", "case_id", "sample_id", "aliquot_id"]}) == 4
    assert record["sample_submitter_id"] == "SYNTHETIC_SAMPLE"
    assert record["aliquot_submitter_id"] == "SYNTHETIC_ALIQUOT"


@pytest.mark.parametrize("mutation", ["case", "sample", "aliquot", "controlled"])
def test_ambiguous_or_nonpublic_file_rejected(mutation):
    file = file_fixture()
    if mutation == "case":
        file["cases"].append(deepcopy(file["cases"][0]))
    elif mutation == "sample":
        file["cases"][0]["samples"].append(deepcopy(file["cases"][0]["samples"][0]))
    elif mutation == "aliquot":
        file["cases"][0]["samples"][0]["portions"][0]["analytes"][0]["aliquots"] = []
    else:
        file["access"] = "controlled"
    with pytest.raises(ValueError):
        flatten_file(file)


@pytest.mark.parametrize("token", ["1ab", "00000000000040008000000000000001", "00000000-0000-4000-8000-00000000000A"])
def test_uuid_format_not_silently_repaired(token):
    with pytest.raises(ValueError):
        valid_uuid(token)


def test_case_selection_deduplicates_and_excludes_without_order_dependence():
    records = [{"case_id": f"case{i}", "case_submitter_id": f"case{i}",
                "sample_submitter_id": f"sample{i}", "file_id": f"file{i}"} for i in range(5)]
    records.append({**records[0], "file_id": "zzz_duplicate"})
    selected, count = select_cases(records, n=3, seed=stable_seed(3353, "test"), excluded={"case4"})
    reverse, reverse_count = select_cases(list(reversed(records)), n=3, seed=stable_seed(3353, "test"), excluded={"case4"})
    assert selected == reverse and count == reverse_count == 4
    assert len({r["case_id"] for r in selected}) == 3
    assert all(r["case_id"] != "case4" for r in selected)
    with pytest.raises(ValueError, match="only 4 eligible"):
        select_cases(records, n=5, seed=1, excluded={"case4"})


def assembled_fixture(path):
    x = np.array([[1, 1, 3], [9, 2, 3], [1, 5, 3]], dtype=float)
    np.savez_compressed(path, expression=x, feature_ids=np.array(["g1", "g2", "g3"]),
                        gene_symbols=np.array(["GENE1", "GENE2", "GENE3"]),
                        sample_ids=np.array(["SYNTHETIC_1", "SYNTHETIC_2", "SYNTHETIC_3"]),
                        case_ids=np.array(["CASE_1", "CASE_2", "CASE_3"]), labels=np.array(["A", "B", "A"]))
    return x


@pytest.mark.parametrize("setting", ["paper_literal", "median_t1"])
def test_preprocessing_explicit_scaling_raw_variance_and_label_independence(tmp_path, setting):
    config_path = tmp_path / "config.yaml"
    config_fixture(config_path)
    source = tmp_path / "expression.npz"
    assembled_fixture(source)
    output, diagnostics = tmp_path / "prepared.npz", tmp_path / "prepared.json"
    preprocess(source, config_path, "synthetic_fixture", setting, output, diagnostics)
    with np.load(output) as a:
        scores, features = a["scores"], a["feature_ids"]
    assert features.tolist() == ["g1", "g2"]
    values = scores[np.triu_indices(3, 1)]
    assert abs(values.mean()) < 1e-14
    d = json.loads(diagnostics.read_text())
    if setting == "paper_literal":
        assert d["bandwidth"] == d["scale_multiplier"] == 1
    else:
        assert values.std() == pytest.approx(1)
        assert d["bandwidth"] == d["distance_median"]
    with np.load(source) as a:
        original = {k: a[k] for k in a.files}
    original["labels"] = np.array(["C", "C", "D"])
    np.savez_compressed(source, **original)
    preprocess(source, config_path, "synthetic_fixture", setting, tmp_path / "different_labels.npz", tmp_path / "different_labels.json")
    with np.load(tmp_path / "different_labels.npz") as b:
        np.testing.assert_array_equal(scores, b["scores"])


def test_near_uniform_literal_affinity_warning_is_not_hidden(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_fixture(config_path)
    source = tmp_path / "expression.npz"
    assembled_fixture(source)
    with np.load(source) as a:
        data = {k: a[k] for k in a.files}
    data["expression"] = np.array([[1e-6, 1e-6, 3], [1e12, 1e-6, 3], [1e-6, 1e12, 3]])
    np.savez(source, **data)
    preprocess(source, config_path, "synthetic_fixture", "paper_literal", tmp_path / "p.npz", tmp_path / "p.json")
    report = json.loads((tmp_path / "p.json").read_text())
    assert any("effectively uniform" in w for w in report["warnings"])
    assert report["scale_multiplier"] == 1  # no silent repair of paper construction


def test_cached_download_verifies_checksum_and_never_uses_http(tmp_path, monkeypatch):
    from workflow.scripts import tcga_data
    raw = tmp_path / "toy.tsv"
    raw.write_bytes(b"synthetic checksum fixture\n")
    file_id = "00000000-0000-4000-8000-000000000001"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"api_base": "https://example.invalid", "files": {
        file_id: {"file_size": raw.stat().st_size, "md5sum": checksum(raw, "md5")}}}))
    def forbidden_session():
        raise AssertionError("a valid cached table must not be downloaded again")
    monkeypatch.setattr(tcga_data, "session", forbidden_session)
    download(manifest, file_id, raw, tmp_path / "receipt.json")
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert receipt["cached"]
    assert receipt["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert receipt["expected_md5"] == receipt["observed_md5"]


def test_config_schema_and_safety_size_limit():
    config = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    schema = yaml.safe_load((ROOT / "workflow/schemas/config.schema.yaml").read_text())
    validate(config, schema)
    config["max_exact_items"] = 20
    with pytest.raises(Exception):
        validate(config, schema)


def test_seeded_atom_order_is_explicit_not_group_order_leakage():
    energies = np.zeros(16)
    model = paired_atom_sparse(4, energies, order=[0, 2, 1, 3])
    assert model.n_vertices == 3
    assert model.cluster_marginal(5) == pytest.approx(0.5)
    assert model.cluster_marginal(3) == 0
    np.testing.assert_allclose(model.pairwise_marginals()[[0, 1], [2, 3]], 1)
    for order in ([0, 1, 1, 3], [0, 1, 2], [0, 1, 2, 4]):
        with pytest.raises(ValueError):
            paired_atom_sparse(4, energies, order=order)


def test_library_import_independent_of_workflow_from_another_directory(tmp_path):
    code = "import greenberg_clustering,sys,json; from greenberg_clustering import ClusterTrellis; assert not any(x in sys.modules for x in ['snakemake','requests','pandas','sklearn','matplotlib']); print(json.dumps({'logZ':ClusterTrellis([0,0,0,0]).log_partition,'file':greenberg_clustering.__file__}))"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, text=True, capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report["logZ"] == pytest.approx(np.log(2))
    assert "greenberg_clustering" in report["file"]
