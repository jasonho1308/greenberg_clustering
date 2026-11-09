def metadata_path(wildcards):
    return checkpoints.discover.get().output.cohorts


def selected_raw_files(wildcards):
    manifest = json.loads(Path(checkpoints.discover.get().output.cohorts).read_text())
    return [f"resources/tcga/raw/{sample['file_id']}.tsv"
            for sample in manifest["cohorts"][wildcards.dataset]["samples"]]


def selected_receipts(wildcards):
    manifest = json.loads(Path(checkpoints.discover.get().output.cohorts).read_text())
    return [f"resources/tcga/receipts/{sample['file_id']}.json"
            for sample in manifest["cohorts"][wildcards.dataset]["samples"]]
