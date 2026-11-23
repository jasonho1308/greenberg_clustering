"""Strict published-score input parsing retained for numerical API compatibility.

The selected figures have separate scripts/rules; importing this module never
starts inference or renders historical multi-figure experiments.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def upper_matrix(rows):
    n = len(rows)
    result = np.zeros((n,n))
    for i, values in enumerate(rows):
        if len(values) != n-i-1:
            raise ValueError('malformed upper-triangle source rows')
        result[i,i+1:] = result[i+1:,i] = values
    return result


def load_scores(source_path, scores_path):
    source = json.loads(Path(source_path).read_text())
    labels = source['labels']
    if len(set(labels)) != len(labels):
        raise ValueError('duplicate source labels')
    frame = pd.read_csv(scores_path)
    n = len(labels)
    expected = {(i,j) for i in range(n) for j in range(i+1,n)}
    if len(frame) != len(expected) or set(zip(frame.i,frame.j)) != expected:
        raise ValueError('missing/duplicate source pairs')
    matrix = np.zeros((n,n))
    for row in frame.itertuples(index=False):
        if row.patient_i != labels[row.i] or row.patient_j != labels[row.j]:
            raise ValueError('pair identity disagrees with source label order')
        matrix[row.i,row.j] = matrix[row.j,row.i] = row.score
    if not np.isfinite(matrix).all() or np.max(np.abs(matrix-upper_matrix(source['score_upper_rows']))) > .051:
        raise ValueError('vector scores disagree with the independently transcribed Figure 4')
    return source, frame, matrix
