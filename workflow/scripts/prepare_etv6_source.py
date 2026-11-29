"""Download and extract the published ETV6::RUNX1 inputs for Figure 1B."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

WORKBOOK_NAME = '41467_2025_56229_MOESM6_ESM.xlsx'
WORKBOOK_URL = ('https://static-content.springer.com/esm/art%3A10.1038%2F'
                f's41467-025-56229-7/MediaObjects/{WORKBOOK_NAME}')
WORKBOOK_SHA256 = 'f476e2a92198426592da7529544679e150d07b90e8f84db0a2ba1555236c4b4e'
WORKBOOK_SIZE = 2_505_150
NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL_ID = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'


def check_workbook(payload):
    if hashlib.sha256(payload).hexdigest() != WORKBOOK_SHA256:
        raise ValueError('ETV6 workbook SHA-256 does not match the published source used for Figure 1B')


def download(output):
    with urlopen(WORKBOOK_URL, timeout=60) as response:
        payload = response.read(WORKBOOK_SIZE + 1)
    check_workbook(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)


def read_sheets(payload, names):
    """Read cached values from the two sheets of the pinned OOXML workbook."""
    sheets = {}
    with ZipFile(BytesIO(payload)) as book:
        strings = [''.join(entry.itertext()) for entry in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        links = ET.fromstring(book.read('xl/_rels/workbook.xml.rels'))
        targets = {link.attrib['Id']: link.attrib['Target'] for link in links}
        workbook = ET.fromstring(book.read('xl/workbook.xml'))
        for sheet in workbook.findall('s:sheets/s:sheet', NS):
            name = sheet.attrib['name']
            if name not in names:
                continue
            target = targets[sheet.attrib[REL_ID]]
            path = target.lstrip('/') if target.startswith('/') else f'xl/{target}'
            rows = {}
            xml = ET.fromstring(book.read(path))
            for row in xml.findall('s:sheetData/s:row', NS):
                values = {}
                for cell in row:
                    value = cell.findtext('s:v', namespaces=NS)
                    if value is not None:
                        column = cell.attrib['r'].rstrip('0123456789')
                        values[column] = strings[int(value)] if cell.get('t') == 's' else value
                rows[int(row.attrib['r'])] = values
            sheets[name] = rows
    return sheets


def extract(workbook, expression, metadata, response):
    import numpy as np
    import pandas as pd

    payload = workbook.read_bytes()
    check_workbook(payload)
    sheets = read_sheets(payload, {'Supp Figure 1', 'Figure 3'})
    heatmap = sheets['Supp Figure 1']
    if [heatmap[i]['A'] for i in range(2, 7)] != ['id', 'Subtype', 'Age', 'Sex', 'WBC']:
        raise ValueError('unexpected ETV6 expression-sheet headers')
    columns = [column for column in heatmap[2] if column != 'A']
    ids = np.array([heatmap[2][column] for column in columns], dtype=str)
    labels = np.array([heatmap[3][column] for column in columns], dtype=str)
    gene_rows = [heatmap[i] for i in sorted(heatmap) if i >= 7]
    genes = np.array([row['A'] for row in gene_rows], dtype=str)
    x = np.array([[float(row[column]) for row in gene_rows] for column in columns])
    if (x.shape != (194, 252) or len(set(ids)) != 194 or len(set(genes)) != 252
            or Counter(labels) != {'C1': 118, 'C2': 76} or not np.isfinite(x).all()):
        raise ValueError('unexpected ETV6 expression matrix or cohort')
    meta = pd.DataFrame({
        'sample_id': ids, 'published_subgroup': labels,
        'age': [heatmap[4].get(column) for column in columns],
        'sex': [heatmap[5].get(column) for column in columns],
        'source_WBC': [heatmap[6].get(column) for column in columns],
    })

    # Figure 3 columns J/K/N: case ID, normalized LC50, and published group.
    groups = dict(zip(ids, labels))
    drug = []
    for number, row in sheets['Figure 3'].items():
        case, value, group = row.get('J'), row.get('K'), row.get('N')
        if number < 4 or not case or group not in ('C1', 'C2') or value in (None, 'NA', 'N/A', ''):
            continue
        if groups.get(case) != group or not np.isfinite(float(value)):
            raise ValueError('unexpected ETV6 mercaptopurine record')
        drug.append((case, group, float(value)))
    if len(drug) != 172 or len({row[0] for row in drug}) != len(drug):
        raise ValueError('unexpected number of ETV6 mercaptopurine records')

    for path in (expression, metadata, response):
        path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(expression, expression=x, sample_ids=ids, feature_ids=genes, labels=labels)
    meta.to_csv(metadata, index=False)
    with response.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('id', 'published_group', 'mercaptopurine_normalized_LC50'))
        writer.writerows(drug)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fetch = commands.add_parser('download')
    fetch.add_argument('output', type=Path)
    prepare = commands.add_parser('extract')
    for name in ('workbook', 'expression', 'metadata', 'response'):
        prepare.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == 'download':
        download(args.output)
    else:
        extract(args.workbook, args.expression, args.metadata, args.response)


if __name__ == '__main__':
    main()
