"""Recover published numerical plotting coordinates, never expression values.

Figure 2 x coordinates recover scores to PDF-vector precision. Pair identities
come from the independently transcribed rounded Figure 4 values. Figure 2 y
and all Figure 3 coordinates are reference checks only, never inference inputs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pymupdf
from scipy.optimize import linear_sum_assignment


def extract(pdf_path, rounded_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads(Path(rounded_path).read_text())
    document = pymupdf.open(pdf_path)
    page = document[7]
    drawings = page.get_drawings()
    # Identify black tick marks geometrically, excluding spines and text.
    black_ticks = [(i, x['rect']) for i, x in enumerate(drawings)
                   if x['fill'] is not None and max(x['fill']) < 0.001 and len(x['items']) == 1]
    left_x = sorted(r.x0 for _, r in black_ticks if 170 < r.x0 < 280 and abs(r.y0 - 177.73199) < .002 and r.width < .002)
    left_y = sorted(r.y0 for _, r in black_ticks if abs(r.x1 - 167.402) < .002 and r.height < .002)
    right_x = sorted(r.x0 for _, r in black_ticks if 330 < r.x0 < 450 and abs(r.y0 - 177.73199) < .002 and r.width < .002)
    right_y = sorted(r.y0 for _, r in black_ticks if abs(r.x1 - 325.8) < .002 and r.height < .002)
    assert [len(left_x), len(left_y), len(right_x), len(right_y)] == [5, 7, 5, 5], 'PDF geometry differs; inspect rather than guessing'
    transforms = {
        'figure2_x': np.polyfit(left_x, [-100, -50, 0, 50, 100], 1),
        'figure2_y': np.polyfit(left_y, [0, -100, -200, -300, -400, -500, -600], 1),
        'figure3_x': np.polyfit(right_x, [-4, -3, -2, -1, 0], 1),
        'figure3_y': np.polyfit(right_y, [-.5, -1, -1.5, -2, -2.5], 1),
    }
    left, right = [], []
    for index, draw in enumerate(drawings):
        rect, fill, items = draw['rect'], draw['fill'], draw['items']
        if fill is None:
            continue
        is_left_blue = len(items) == 8 and np.allclose(fill, [.19606318, .5333181, .7411765], atol=1e-5)
        is_right_blue = len(items) == 8 and np.allclose(fill, [.12155337, .46666667, .70588237], atol=1e-5)
        is_left_star = len(items) == 10 and 90 < rect.y0 < 91 and 200 < rect.x0 < 280
        if not (is_left_blue or is_right_blue or is_left_star):
            continue
        if is_left_star:
            # Polygon start vertices are symmetric about the marker's center.
            points = np.array([[item[1].x, item[1].y] for item in items if item[0] == 'l'])
            assert len(points) == 10
            x, y = points.mean(axis=0)
        else:
            x, y = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
        figure = 3 if is_right_blue else 2
        row = {'drawing_index': index, 'pdf_x': float(x), 'pdf_y': float(y),
               'x': float(np.polyval(transforms[f'figure{figure}_x'], x)),
               'y': float(np.polyval(transforms[f'figure{figure}_y'], y))}
        (right if is_right_blue else left).append(row)
    assert len(left) == len(right) == 55
    labels = source['labels']
    known = [(i, j, value) for i, row in enumerate(source['score_upper_rows']) for j, value in enumerate(row, i + 1)]
    assert len({v for _, _, v in known}) == 55, 'pair association is not unique'
    costs = np.abs(np.array([x['x'] for x in left])[:, None] - np.array([v for _, _, v in known])[None, :])
    rows, columns = linear_sum_assignment(costs)
    assert costs[rows, columns].max() < .051
    pairs = []
    for a, b in zip(rows, columns):
        i, j, rounded = known[b]
        row = left[a]
        pairs.append({'i': i, 'j': j, 'patient_i': labels[i], 'patient_j': labels[j],
                      'score': row['x'], 'published_log_pair_reference': row['y'], 'rounded_score': rounded,
                      'drawing_index': row['drawing_index'], 'pdf_x': row['pdf_x'], 'pdf_y': row['pdf_y']})
    pairs.sort(key=lambda r: (r['i'], r['j']))
    for filename, records in [('figure2_scores.csv', pairs), ('figure3_reference.csv', right)]:
        with (output_dir / filename).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    provenance = {'paper_sha256': hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest(),
                  'paper_source': source['source']['paper_url'], 'page': 8,
                  'extraction': 'PDF vector marker centers, axis calibration from vector tick marks; pair identities uniquely matched to Figure 4 rounded labels, not fitted to marginal probabilities',
                  'tick_values': {'figure2_x': [-100,-50,0,50,100], 'figure2_y': [0,-100,-200,-300,-400,-500,-600],
                                  'figure3_x': [-4,-3,-2,-1,0], 'figure3_y': [-.5,-1,-1.5,-2,-2.5]},
                  'transforms': {k: v.tolist() for k,v in transforms.items()},
                  'figure2_pair_count': len(pairs), 'figure3_reference_point_count': len(right),
                  'maximum_difference_from_rounded_Figure4_score': float(costs[rows,columns].max()),
                  'reference_warning': 'Figure 3 coordinates are digitized published results, not new simulation outputs. Original expression is not reconstructed or invented.'}
    (output_dir / 'extraction_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', required=True, type=Path)
    parser.add_argument('--rounded', default=Path('resources/paper/published_figures.json'), type=Path)
    parser.add_argument('--output-dir', default=Path('resources/paper'), type=Path)
    args = parser.parse_args()
    extract(args.pdf, args.rounded, args.output_dir)
