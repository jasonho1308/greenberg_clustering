"""Run the explicitly selected figure rules from an installed library CLI."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

FIGURE_IDS = ('1a', '1b', '2', '3')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figures', nargs='*', type=str.lower, metavar='FIGURE',
                        help='Figure IDs (1a, 1b, 2, 3); omit to reproduce all four.')
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--cores', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--force', action='store_true', help='Recompute all required inputs and figures.')
    args = parser.parse_args(argv)
    for identifier in args.figures:
        if identifier not in FIGURE_IDS:
            parser.error(f'unknown figure {identifier!r}; choose from {", ".join(FIGURE_IDS)}')
    project = args.project_root.resolve()
    snakefile = project / 'workflow/Snakefile'
    if not snakefile.is_file():
        parser.error('project-root must contain workflow/Snakefile and the source resources')
    if args.cores < 1:
        parser.error('cores must be positive')
    command = [sys.executable, '-m', 'snakemake', '--snakefile', str(snakefile),
               '--directory', str(project), '--cores', str(args.cores),
               '--scheduler', 'greedy', '--rerun-incomplete']
    if args.dry_run:
        command.append('--dry-run')
    if args.force:
        command.append('--forceall')
    command.extend('figure_' + identifier for identifier in args.figures)
    return subprocess.run(command, check=True).returncode


if __name__ == '__main__':
    raise SystemExit(main())
