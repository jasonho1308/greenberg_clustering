"""Prepare the frozen matched design or execute fresh numerical inference."""
import argparse
import json
from pathlib import Path

from clustering_reproduction.experiments.matched18 import prepare, infer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'inference'), required=True)
    args = parser.parse_args(argv)
    result = (prepare if args.stage == 'prepare' else infer)(args.project_root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
