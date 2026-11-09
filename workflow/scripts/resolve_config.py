"""Freeze the effective Snakemake configuration, including CLI overrides."""
import json
from pathlib import Path

output = Path(snakemake.output[0])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(json.loads(snakemake.params.resolved), indent=2) + "\n")
Path(snakemake.log[0]).write_text(f"Effective configuration: {output}\n")
