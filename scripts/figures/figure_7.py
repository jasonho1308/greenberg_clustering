"""Standalone selected figure 7; run inside the project Pixi environment."""
import argparse
from clustering_reproduction.figures.etv6 import render_7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    render_7(args.project_root, args.output)


if __name__ == '__main__':
    main()
