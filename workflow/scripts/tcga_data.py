"""Auditable public TCGA discovery/download/preprocessing for the Snakefile.

Every selected expression file is joined through its exact GDC file, case,
sample and aliquot UUIDs. No identities are inferred from barcode prefixes.
Only open STAR-Counts gene-expression summaries are accepted, never raw reads.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml
from scipy.spatial.distance import pdist, squareform


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: str | Path) -> dict:
    with Path(path).open() as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or not config.get("cohorts") or not config.get("settings"):
        raise ValueError("config needs nonempty cohorts and settings mappings")
    return config


def write_json(path: str | Path, value: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + f".{os.getpid()}.part")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def checksum(path: str | Path, algorithm: str = "sha256") -> str:
    hasher = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def valid_uuid(token: str) -> str:
    if not isinstance(token, str) or str(UUID(token)) != token:
        raise ValueError(f"expected canonical UUID, received {token!r}")
    return token


def stable_seed(seed: int, namespace: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{namespace}".encode()).digest()[:8], "big")


def session() -> requests.Session:
    result = requests.Session()
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    result.mount("https://", HTTPAdapter(max_retries=retry))
    result.headers.update({"User-Agent": "COMP3353-clustering-research/1.0"})
    return result


class GDC:
    def __init__(self, base: str, evidence_dir: Path):
        if not base.startswith("https://"):
            raise ValueError("API base must use HTTPS")
        self.base, self.evidence_dir, self.http = base.rstrip("/"), evidence_dir, session()
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.receipts = []

    def get(self, endpoint: str, params: dict | None, stem: str) -> dict:
        response = self.http.get(f"{self.base}/{endpoint.lstrip('/')}", params=params,
                                 timeout=(20, 120))
        response.raise_for_status()
        raw = response.content
        self.evidence_dir.joinpath(f"{stem}.response.json").write_bytes(raw)
        receipt = {"url": response.url, "parameters": params, "retrieved_utc": utc_now(),
                   "status_code": response.status_code, "headers": dict(response.headers),
                   "sha256": hashlib.sha256(raw).hexdigest()}
        write_json(self.evidence_dir / f"{stem}.request.json", receipt)
        self.receipts.append(receipt)
        data = response.json()
        if data.get("warnings"):
            raise ValueError(f"GDC returned query warnings: {data['warnings']}")
        return data

    def paginated(self, endpoint: str, filters: dict, fields: list[str], stem: str) -> list[dict]:
        hits, offset, total = [], 0, None
        while total is None or offset < total:
            params = {"filters": json.dumps(filters, separators=(",", ":")),
                      "fields": ",".join(fields), "size": 500, "from": offset,
                      "sort": "case_id:asc" if endpoint == "cases" else "file_id:asc"}
            data = self.get(endpoint, params, f"{stem}_{offset:05d}")["data"]
            pagination = data["pagination"]
            if total is not None and total != pagination["total"]:
                raise RuntimeError("GDC result total changed during pagination")
            total = int(pagination["total"])
            batch = data["hits"]
            if not batch and offset < total:
                raise RuntimeError("prematurely empty API page")
            hits.extend(batch)
            offset += len(batch)
        if len(hits) != total:
            raise RuntimeError("GDC pagination count mismatch")
        key = "case_id" if endpoint == "cases" else "file_id"
        if len({h[key] for h in hits}) != len(hits):
            raise RuntimeError("duplicate API identities across pages")
        return hits


def in_filter(field: str, values: list) -> dict:
    return {"op": "in", "content": {"field": field, "value": values}}


def primary_stages(case: dict) -> list[str]:
    """Only primary-disease diagnoses; never match a secondary cancer's stage."""
    diagnoses = case.get("diagnoses", [])
    primary = [d for d in diagnoses if d.get("diagnosis_is_primary_disease") is True]
    # A missing primary flag is not silently replaced with a secondary diagnosis.
    return sorted({d["ajcc_pathologic_stage"] for d in primary if d.get("ajcc_pathologic_stage")})


def paper_eligible(case: dict, spec: dict, sex_field: str) -> bool:
    demographic = case.get("demographic") or {}
    return (case.get("project", {}).get("project_id") == spec["project"]
            and demographic.get("race", "").lower() == spec["race"].lower()
            and demographic.get(sex_field, "").lower() == spec["sex"].lower()
            and bool(set(primary_stages(case)) & set(spec["stages"])))


def flatten_file(file: dict) -> dict:
    """Require an unambiguous exact file-to-case/sample/aliquot association."""
    if file.get("access") != "open" or file.get("analysis", {}).get("workflow_type") != "STAR - Counts":
        raise ValueError("not an open STAR-Counts file")
    cases = file.get("cases", [])
    if len(cases) != 1 or len(cases[0].get("samples", [])) != 1:
        raise ValueError("file has ambiguous case/sample association")
    case, sample = cases[0], cases[0]["samples"][0]
    aliquots = [a for p in sample.get("portions", []) for an in p.get("analytes", [])
                for a in an.get("aliquots", [])]
    if len(aliquots) != 1:
        raise ValueError("file has ambiguous or missing aliquot association")
    aliquot = aliquots[0]
    record = {"file_id": valid_uuid(file["file_id"]), "file_name": file["file_name"],
              "file_size": int(file["file_size"]), "md5sum": file["md5sum"],
              "access": file["access"], "workflow_type": file["analysis"]["workflow_type"],
              "project": case["project"]["project_id"],
              "case_id": valid_uuid(case["case_id"]), "case_submitter_id": case["submitter_id"],
              "sample_id": valid_uuid(sample["sample_id"]), "sample_submitter_id": sample["submitter_id"],
              "sample_type": sample["sample_type"],
              "aliquot_id": valid_uuid(aliquot["aliquot_id"]), "aliquot_submitter_id": aliquot["submitter_id"]}
    if len(record["md5sum"]) != 32 or any(c not in "0123456789abcdef" for c in record["md5sum"]):
        raise ValueError("GDC supplied malformed MD5 checksum")
    return record


def select_cases(records: list[dict], *, n: int, seed: int, excluded: set[str]) -> tuple[list[dict], int]:
    by_case = {}
    for record in sorted(records, key=lambda r: (r["sample_submitter_id"], r["file_id"])):
        if record["case_id"] not in excluded:
            by_case.setdefault(record["case_id"], record)
    available = sorted(by_case.values(), key=lambda r: r["case_submitter_id"])
    if len(available) < n:
        raise ValueError(f"requested {n} distinct cases but only {len(available)} eligible")
    if len(available) == n:
        selected = available
    else:
        order = np.random.default_rng(seed).permutation(len(available))[:n]
        selected = [available[i] for i in order]
    return sorted(selected, key=lambda r: r["case_submitter_id"]), len(available)


def discover(config_path: Path, out_dir: Path) -> dict:
    config = load_config(config_path)
    api = GDC(config["api_base"], out_dir / "api")
    status = api.get("status", None, "status_before")
    mapping = api.get("cases/_mapping", None, "cases_mapping")
    if "demographic.sex_at_birth" in mapping["fields"]:
        sex_field = "sex_at_birth"
    elif "demographic.gender" in mapping["fields"]:
        sex_field = "gender"
    else:
        raise ValueError("GDC schema contains neither sex_at_birth nor gender")
    paper_specs = [s for s in config["cohorts"].values() if s["kind"] == "paper_eligibility"]
    clinical_by_id = {}
    for spec in paper_specs:
        filters = {"op": "and", "content": [in_filter("project.project_id", [spec["project"]]),
                   in_filter("demographic.race", [spec["race"]]),
                   in_filter(f"demographic.{sex_field}", [spec["sex"]])]}
        fields = ["case_id", "submitter_id", "project.project_id", "demographic.race",
                  f"demographic.{sex_field}", "diagnoses.ajcc_pathologic_stage",
                  "diagnoses.diagnosis_is_primary_disease", "diagnoses.primary_diagnosis"]
        clinical = api.paginated("cases", filters, fields, f"clinical_{spec['project']}")
        clinical_by_id.update({c["case_id"]: c for c in clinical})
    projects = sorted({spec["project"] for spec in paper_specs} |
                      {group["project"] for spec in config["cohorts"].values()
                       for group in spec.get("groups", [])})
    fields = ["file_id", "file_name", "file_size", "md5sum", "access", "analysis.workflow_type",
              "cases.case_id", "cases.submitter_id", "cases.project.project_id",
              "cases.samples.sample_id", "cases.samples.submitter_id", "cases.samples.sample_type",
              "cases.samples.portions.analytes.aliquots.aliquot_id",
              "cases.samples.portions.analytes.aliquots.submitter_id"]
    records, rejected, project_totals = [], [], {}
    for project in projects:
        filters = {"op": "and", "content": [in_filter("cases.project.project_id", [project]),
                   in_filter("data_type", ["Gene Expression Quantification"]),
                   in_filter("analysis.workflow_type", ["STAR - Counts"]),
                   in_filter("access", ["open"])]}
        files = api.paginated("files", filters, fields, f"files_{project}")
        project_totals[project] = len(files)
        for file in files:
            try:
                records.append(flatten_file(file))
            except (KeyError, ValueError) as error:
                rejected.append({"file_id": file.get("file_id"), "reason": str(error)})
    cohorts, used_cases = {}, set()
    for name, spec in config["cohorts"].items():
        selected, audit = [], []
        if spec["kind"] == "paper_eligibility":
            clinical_eligible = {key for key, case in clinical_by_id.items()
                                 if paper_eligible(case, spec, sex_field)}
            candidates = [r for r in records if r["case_id"] in clinical_eligible
                          and r["project"] == spec["project"] and r["sample_type"] == spec["sample_type"]]
            selected, count = select_cases(candidates, n=spec["n"],
                                           seed=stable_seed(config["seed"], name), excluded=used_cases)
            audit.append({"clinical_eligible_cases": len(clinical_eligible),
                          "eligible_cases_with_open_expression_after_exclusion": count,
                          "selected_cases": len(selected), "stage_matching": "exact stage strings; primary diagnosis only"})
            for index, record in enumerate(selected):
                record = record.copy()
                case = clinical_by_id[record["case_id"]]
                record.update({"label": "", "race": case["demographic"]["race"],
                               "sex": case["demographic"][sex_field], "primary_stages": primary_stages(case)})
                selected[index] = record
            used_cases.update(r["case_id"] for r in selected)
        elif spec["kind"] == "balanced_groups":
            for index, group in enumerate(spec["groups"]):
                candidates = [r for r in records if r["project"] == group["project"]
                              and r["sample_type"] == group["sample_type"]]
                group_rows, count = select_cases(candidates, n=group["n"],
                                                 seed=stable_seed(config["seed"], f"{name}:{index}"),
                                                 excluded=used_cases)
                group_rows = [{**r, "label": group["label"]} for r in group_rows]
                selected.extend(group_rows)
                used_cases.update(r["case_id"] for r in group_rows)
                audit.append({**group, "eligible_cases_after_exclusion": count})
        else:
            raise ValueError(f"unknown cohort kind: {spec['kind']}")
        if not 3 <= len(selected) <= int(config["max_exact_items"]):
            raise ValueError(f"cohort {name} is outside configured exact-inference size limit")
        if len({r["case_id"] for r in selected}) != len(selected):
            raise ValueError("duplicate patient within cohort")
        cohorts[name] = {"description": spec["description"], "criteria": spec,
                         "label_type": spec["label_type"], "selection_audit": audit,
                         "samples": [{**r, "dataset_index": i} for i, r in enumerate(selected)]}
    files = {r["file_id"]: r for c in cohorts.values() for r in c["samples"]}
    total_bytes = sum(r["file_size"] for r in files.values())
    if total_bytes > config["max_download_bytes"]:
        raise ValueError("selected files exceed configured download-size budget")
    status_after = api.get("status", None, "status_after")
    if status.get("data_release") != status_after.get("data_release"):
        raise RuntimeError("GDC data release changed during metadata discovery")
    result = {"schema_version": 1, "retrieved_utc": utc_now(), "api_base": api.base,
              "gdc_status": status, "config_sha256": checksum(config_path),
              "sex_field_used": sex_field, "project_expression_file_totals": project_totals,
              "rejected_ambiguous_file_associations": rejected,
              "n_unique_files": len(files), "expected_download_bytes": total_bytes,
              "cohorts": cohorts, "files": files,
              "reproduction_limits": ["Current-GDC clinical eligibility reapplication, not confirmed original 2018 patient identities.",
                  "Modern STAR-Counts FPKM-UQ, not original historical HTSeq quantification.",
                  "Stage I is matched exactly; Stage IA/IB are not silently pooled.",
                  "One unambiguously linked sample/aliquot per distinct case; comparison cohorts exclude previously selected cases.",
                  "Race and sex are repository metadata, not genomic ancestry or inferred gender.",
                  "No external breast-subtype truth is supplied for the paper-eligible cohort."]}
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_fields = ["dataset", "dataset_index", "project", "case_id", "case_submitter_id", "sample_id",
                       "sample_submitter_id", "aliquot_id", "aliquot_submitter_id", "sample_type", "label",
                       "file_id", "file_name", "md5sum", "file_size"]
    with (out_dir / "manifest.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for name, cohort in cohorts.items():
            writer.writerows({"dataset": name, **r} for r in cohort["samples"])
    write_json(out_dir / "cohorts.json", result)
    print(json.dumps({"cohorts": {k: len(v["samples"]) for k, v in cohorts.items()},
                      "unique_files": len(files), "expected_bytes": total_bytes,
                      "paper_selection": cohorts.get("paper_brca", {}).get("selection_audit")}, indent=2))
    return result


def download(manifest: Path, file_id: str, output: Path, receipt: Path):
    file_id = valid_uuid(file_id)
    metadata = json.loads(manifest.read_text())
    expected = metadata["files"][file_id]
    output.parent.mkdir(parents=True, exist_ok=True)
    url = f"{metadata['api_base']}/data/{file_id}"
    cached = (output.exists() and output.stat().st_size == expected["file_size"]
              and checksum(output, "md5") == expected["md5sum"])
    headers = {}
    if not cached:
        partial = output.with_name(output.name + f".{os.getpid()}.part")
        try:
            with session().get(url, stream=True, timeout=(20, 180)) as response:
                response.raise_for_status()
                headers = dict(response.headers)
                with partial.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
            if partial.stat().st_size != expected["file_size"] or checksum(partial, "md5") != expected["md5sum"]:
                raise ValueError(f"GDC download size/MD5 mismatch for {file_id}")
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)
    record = {"file_id": file_id, "url": url, "verified_utc": utc_now(), "cached": cached,
              "bytes": output.stat().st_size, "expected_md5": expected["md5sum"],
              "observed_md5": checksum(output, "md5"), "sha256": checksum(output), "headers": headers}
    write_json(receipt, record)
    print(json.dumps(record, indent=2))


def assemble(manifest: Path, dataset: str, raw_dir: Path, config_path: Path,
             output: Path, diagnostics: Path):
    config = load_config(config_path)
    metadata = json.loads(manifest.read_text())
    samples = metadata["cohorts"][dataset]["samples"]
    spec = config["preprocessing"]
    arrays, gene_ids, gene_symbols = [], None, None
    models, per_file = [], []
    for sample in samples:
        path = raw_dir / f"{sample['file_id']}.tsv"
        if checksum(path, "md5") != sample["md5sum"]:
            raise ValueError("raw expression checksum mismatch during assembly")
        with path.open() as handle:
            models.append(handle.readline().strip())
        frame = pd.read_csv(path, sep="\t", comment="#", dtype={"gene_id": str, "gene_name": str, "gene_type": str})
        required = {"gene_id", "gene_name", "gene_type", spec["expression_column"]}
        if not required <= set(frame.columns):
            raise ValueError(f"STAR table missing required columns: {required - set(frame.columns)}")
        frame = frame[frame.gene_id.str.startswith("ENSG")]
        if spec["protein_coding_only"]:
            frame = frame[frame.gene_type == "protein_coding"]
        frame = frame.sort_values("gene_id", kind="stable")
        if frame.gene_id.duplicated().any() or frame.empty:
            raise ValueError("gene identifiers must be nonempty and unique")
        values = frame[spec["expression_column"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or not values.any():
            raise ValueError("invalid or all-zero FPKM-UQ expression")
        if gene_ids is None:
            gene_ids = frame.gene_id.to_numpy(dtype=str)
            gene_symbols = frame.gene_name.fillna("").to_numpy(dtype=str)
        elif not np.array_equal(gene_ids, frame.gene_id.to_numpy(dtype=str)):
            raise ValueError("gene identifiers differ across samples; refuse silent intersection/imputation")
        arrays.append(values)
        per_file.append({"file_id": sample["file_id"], "n_retained_genes": len(frame),
                         "expression_sum": float(values.sum()), "zero_genes": int(np.count_nonzero(values == 0))})
    if len(set(models)) != 1:
        raise ValueError("mixed gene-model annotations across selected expression files")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, expression=np.vstack(arrays), feature_ids=gene_ids, gene_symbols=gene_symbols,
                        sample_ids=np.array([s["sample_submitter_id"] for s in samples], dtype=str),
                        case_ids=np.array([s["case_id"] for s in samples], dtype=str),
                        labels=np.array([s["label"] for s in samples], dtype=str))
    report = {"dataset": dataset, "n_samples": len(samples), "n_genes": len(gene_ids),
              "expression_column": spec["expression_column"], "protein_coding_only": spec["protein_coding_only"],
              "gene_model": models[0], "per_file": per_file, "npz_sha256": checksum(output),
              "source": "open GDC STAR-Counts FPKM-UQ summaries", "gdc_release": metadata["gdc_status"]["data_release"]}
    write_json(diagnostics, report)
    print(json.dumps(report, indent=2))


def preprocess(expression_file: Path, config_path: Path, dataset: str, setting: str,
               output: Path, diagnostics: Path):
    config = load_config(config_path)
    spec, setting_spec = config["preprocessing"], config["settings"][setting]
    with np.load(expression_file, allow_pickle=False) as source:
        source = {key: source[key] for key in source.files}
    expression = source["expression"]
    if expression.ndim != 2 or not np.isfinite(expression).all() or (expression < 0).any():
        raise ValueError("expected finite nonnegative samples x genes expression")
    n, genes = expression.shape
    if not 3 <= n <= config["max_exact_items"] or len(set(source["case_ids"])) != n:
        raise ValueError("invalid cohort size or duplicate case identities")
    epsilon, top = float(spec["epsilon"]), int(spec["top_genes"])
    if epsilon <= 0 or not np.isfinite(epsilon) or top < 1:
        raise ValueError("invalid epsilon/top_genes")
    selected = np.argsort(-expression.var(axis=0), kind="stable")[:top]
    log_expression = np.log(expression[:, selected] + epsilon)
    condensed = pdist(log_expression, "euclidean")
    kernel = setting_spec["kernel"]
    if kernel == "literal":
        bandwidth = 1.0
    elif kernel == "median_sd":
        positive = condensed[condensed > 0]
        if not len(positive):
            raise ValueError("no nonzero distances for median bandwidth")
        bandwidth = float(np.median(positive))
    else:
        raise ValueError(f"unknown kernel: {kernel}")
    similarities = np.exp(-condensed / bandwidth)
    centered = similarities - similarities.mean()
    std = float(centered.std())
    if kernel == "median_sd":
        if std <= 0:
            raise ValueError("degenerate centered similarities")
        centered = centered / std
    scores = squareform(centered)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, scores=scores, log_expression=log_expression,
                        distances=squareform(condensed), feature_ids=source["feature_ids"][selected],
                        gene_symbols=source["gene_symbols"][selected], sample_ids=source["sample_ids"],
                        case_ids=source["case_ids"], labels=source["labels"])
    warnings = []
    if np.max(np.abs(centered)) < 1e-8:
        warnings.append("Near-zero log affinities: literal described model is effectively uniform over partitions at this temperature.")
    if np.count_nonzero(similarities == 0):
        warnings.append("Some exponentiated distances underflowed to zero; no hidden rescaling was applied.")
    report = {"dataset": dataset, "setting": setting, "kernel": kernel,
              "temperature": float(setting_spec["temperature"]), "epsilon": epsilon,
              "n_samples": n, "input_genes": genes, "selected_genes": len(selected),
              "feature_selection": "descending variance of unlogged FPKM-UQ; stable gene-ID tie order",
              "bandwidth": bandwidth, "centered_similarity_sd_before_scaling": std,
              "scale_multiplier": 1.0 / std if kernel == "median_sd" else 1.0,
              "distance_min": float(condensed.min()), "distance_median": float(np.median(condensed)),
              "distance_max": float(condensed.max()), "similarity_zero_count": int(np.count_nonzero(similarities == 0)),
              "n_offdiagonal_pairs": len(condensed), "score_min": float(centered.min()), "score_max": float(centered.max()),
              "score_sd": float(centered.std()), "source_expression_sha256": checksum(expression_file),
              "prepared_sha256": checksum(output), "warnings": warnings,
              "is_paper_literal_kernel": kernel == "literal",
              "extension_note": "median_sd is a declared label-free bandwidth/scale extension, not a paper replication" if kernel == "median_sd" else None}
    write_json(diagnostics, report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("discover")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p = commands.add_parser("download")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--file-id", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p = commands.add_parser("assemble")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diagnostics", type=Path, required=True)
    p = commands.add_parser("preprocess")
    p.add_argument("--expression", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--setting", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--diagnostics", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "discover":
        discover(args.config, args.output_dir)
    elif args.command == "download":
        download(args.manifest, args.file_id, args.output, args.receipt)
    elif args.command == "assemble":
        assemble(args.manifest, args.dataset, args.raw_dir, args.config, args.output, args.diagnostics)
    elif args.command == "preprocess":
        preprocess(args.expression, args.config, args.dataset, args.setting, args.output, args.diagnostics)


def run_from_snakemake(sm):
    """Snakemake adapter for data stages only; no clustering algorithms here."""
    from contextlib import redirect_stdout, redirect_stderr
    import traceback
    with Path(sm.log[0]).open("w") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            stage = sm.params.stage
            if stage == "discover":
                discover(Path(sm.input.config), Path(sm.params.out_dir))
            elif stage == "download":
                download(Path(sm.input.manifest), str(sm.wildcards.file_id),
                         Path(sm.output.table), Path(sm.output.receipt))
            elif stage == "assemble":
                assemble(Path(sm.input.manifest), str(sm.wildcards.dataset), Path(sm.params.raw_dir),
                         Path(sm.input.config), Path(sm.output.expression), Path(sm.output.diagnostics))
            elif stage == "preprocess":
                preprocess(Path(sm.input.expression), Path(sm.input.config), str(sm.wildcards.dataset),
                           str(sm.wildcards.setting), Path(sm.output.prepared), Path(sm.output.diagnostics))
            else:
                raise ValueError(f"unknown data stage {stage}")
        except Exception:
            traceback.print_exc()
            raise


if __name__ == "__main__":
    if "snakemake" in globals():
        run_from_snakemake(snakemake)
    else:
        main()
