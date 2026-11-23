"""Prepare source data or average-tree numerical inference, without rendering."""
import argparse
import json
from clustering_reproduction.experiments.etv6 import prepare_data, prepare_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--stage', choices=('data', 'inference'), required=True)
    args = parser.parse_args()
    result = (prepare_data if args.stage == 'data' else prepare_inference)(args.project_root)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
