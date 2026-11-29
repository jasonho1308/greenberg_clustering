"""Verify the four manuscript figures and check protected source files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image
import yaml

EXPECTED_IDS = {'1a', '1b', '2', '3'}
PDF_IDS = {'1a', '1b'}


def verify(project):
    project = Path(project).resolve()
    selected = yaml.safe_load((project / 'config/figures.yaml').read_text())['figures']
    if set(selected) != EXPECTED_IDS:
        raise AssertionError('Selected IDs differ from the frozen keep-list')
    paths = [item['output'] for item in selected.values()]
    if len(paths) != len(set(paths)):
        raise AssertionError('Duplicate selected output')
    expected_plots = set(paths) | {f'results/paper/figure_{identifier}.png' for identifier in EXPECTED_IDS}
    expected_plots |= {f'results/paper/figure_{identifier}.pdf' for identifier in PDF_IDS}
    actual_plots = {str(path.relative_to(project)) for path in (project / 'results/paper').iterdir()
                    if path.is_file() and path.suffix.lower() in {'.png', '.svg', '.pdf'}}
    if actual_plots != expected_plots:
        raise AssertionError({'missing_figures': sorted(expected_plots - actual_plots),
                              'unexpected_figures': sorted(actual_plots - expected_plots)})
    rows = []
    for identifier, item in selected.items():
        script = project / item['script']
        if not script.is_file() or 'results' in script.relative_to(project).parts:
            raise AssertionError(f'{identifier}: missing source script or script hidden in outputs')
        if item['rule'] != 'figure_' + identifier:
            raise AssertionError(f'{identifier}: rule identity mismatch')
        svg = project / item['output']
        if svg != project / 'results/paper' / f'figure_{identifier}.svg':
            raise AssertionError(f'{identifier}: plot must be in results/paper with numbered name')
        output = svg.with_suffix('.png')
        with Image.open(output) as image:
            image.load()
            width, height = image.size
            if width < 100 or height < 100:
                raise AssertionError(f'{identifier}: invalid rendered dimensions')
        tree = ET.parse(svg)
        if tree.getroot().tag != '{http://www.w3.org/2000/svg}svg':
            raise AssertionError(f'{identifier}: malformed SVG')
        pdf = output.with_suffix('.pdf')
        if pdf.exists() and not pdf.read_bytes().startswith(b'%PDF'):
            raise AssertionError(f'{identifier}: malformed PDF')
        rows.append({'id': identifier, 'output': item['output'], 'script': item['script'],
                     'rule': item['rule'], 'width': width, 'height': height,
                     'png_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                     'svg_exists': True, 'pdf_exists': pdf.exists()})
    if list((project / 'results').rglob('*.py')):
        raise AssertionError('Source recipes must not remain in ignored results/')
    baseline = json.loads((project / 'config/preservation_sha256.json').read_text())['files']
    mismatches = [name for name, digest in baseline.items()
                  if not (project / name).is_file()
                  or hashlib.sha256((project / name).read_bytes()).hexdigest() != digest]
    if mismatches:
        raise AssertionError({'protected_source_changes': mismatches})
    return {'status': 'PASS', 'figure_count': len(rows), 'figures': rows,
            'protected_files_verified': len(baseline),
            'shared_paper_algorithm_files_unchanged': True,
            'source_recipes_in_ignored_results': 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    report = verify(project)
    destination = args.output or project / 'results/verification/selected_figures.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    main()
