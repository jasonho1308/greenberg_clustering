"""Render only selected 8 and its SVG/PDF companions (no inference)."""
import argparse
import json
from pathlib import Path

from clustering_reproduction.figures.matched18 import render


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(render(args.project_root, args.output), indent=2))


if __name__ == '__main__':
    main()
