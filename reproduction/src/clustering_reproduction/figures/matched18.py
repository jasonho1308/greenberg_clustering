"""8 only: matched-18 unrestricted MAP versus average-tree comparison.

Importing this module creates no figure. Numerical inference is an independent
workflow stage; rendering reads its arrays and writes only PNG/SVG/PDF.
"""
from __future__ import annotations

import json
from pathlib import Path


def render(project_root, output):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from scipy.cluster.hierarchy import dendrogram
    from clustering_reproduction.full_inference_comparison import aligned_display_labels, _palette
    from greenberg_clustering.large import fit_hierarchy
    from clustering_reproduction.tree_visualization import hierarchy_geometry
    from greenberg_clustering.partition_utils import partition_labels

    root = Path(project_root).resolve()
    output = Path(output)
    if not output.is_absolute():
        output = root / output
    if output.suffix.lower() != '.png':
        raise ValueError('--output must name a PNG; SVG/PDF use the same stem')
    output.parent.mkdir(parents=True, exist_ok=True)
    data = root / 'results/selected/matched18'
    summary = json.loads((data / 'metrics.json').read_text())
    verification = json.loads((data / 'inference_verification.json').read_text())
    assert verification['status'] == 'PASS' and summary['full_exact_executed']
    a = pd.read_csv(data / 'assignments_with_metadata_and_response.csv', dtype={'sample_id': str})
    ids = a.sample_id.to_numpy(); truth = a.published_subgroup.to_numpy(); full = a.full_exact_MAP.to_numpy(); n = len(a)
    assert n == 18 and a.sample_id.is_unique and a.mercaptopurine_normalized_LC50.notna().all()
    with np.load(data / 'inference_arrays.npz', allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['sample_ids'], ids)
        scores = arrays['scores']; z = arrays['average_linkage']
    np.testing.assert_array_equal(z, hierarchy_geometry(scores, 'average'))
    index = {sid: i for i, sid in enumerate(ids)}
    full_cut = [sum(1 << index[sid] for sid in block) for block in summary['full']['clusters']]
    np.testing.assert_array_equal(partition_labels(full_cut, n), full)
    metrics = {r['method']: r for r in summary['methods']}
    hierarchy = 'average'
    source_colors = ['#BB5945', '#247E9A']
    with plt.rc_context({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': 11}):
        keys = ['full_exact_MAP', hierarchy + '_restricted_MAP', hierarchy + '_ordinary_HCA', 'kmeans', 'knn_graph_spectral']
        names = ['Full exact MAP', 'Tree-restricted MAP', 'Ordinary HCA', 'K-means', 'kNN-graph spectral']
        display = [full] + [aligned_display_labels(a[key].to_numpy(), full) for key in keys[1:]]
        colors = _palette(max(int(v.max()) for v in display) + 1)
        model = fit_hierarchy(scores, temperature=1., method=hierarchy)
        np.testing.assert_array_equal(partition_labels(model.map_clustering().masks, n), a.average_restricted_MAP)
        np.testing.assert_allclose(model.log_partition, summary['tree_comparisons']['average']['restricted_log_partition'], atol=1e-12, rtol=0)
        leaves = np.array(dendrogram(z, no_plot=True)['leaves'])
        assert sorted(leaves.tolist()) == list(range(18))
        assert leaves.tolist() == verification['leaf_source_indices']
        leaf = pd.read_csv(data / 'average_leaf_annotations.csv', dtype={'sample_id': str})
        np.testing.assert_array_equal(leaf.sample_id, ids[leaves])
        fig = plt.figure(figsize=(17.2, 12.4), facecolor='white')
        grid = fig.add_gridspec(9, 1, height_ratios=[8] + [.55] * 5 + [.65, .65, .4], hspace=.10)
        ax = fig.add_subplot(grid[0]); assert dendrogram(z, ax=ax, no_labels=True, color_threshold=0, above_threshold_color='#8B939A', count_sort=False, distance_sort=False)['leaves'] == leaves.tolist()
        masks = [1 << i for i in range(n)]; pos = {int(leaf): float(5 + 10 * j) for j, leaf in enumerate(leaves)}; heights = {i: 0. for i in range(n)}
        for row_id, row in enumerate(z):
            left, right = int(row[0]), int(row[1]); node = n + row_id; mask = masks[left] | masks[right]; masks.append(mask)
            assert model.children[mask] == (masks[left], masks[right])
            pos[node] = (pos[left] + pos[right]) / 2; heights[node] = float(row[2])
        tree_cut = set(model.map_clustering().masks)
        assert set(masks) == set(model.energies)
        for node, mask in enumerate(masks):
            if mask in tree_cut:
                ax.scatter(pos[node], heights[node], s=110, facecolors='none', edgecolors='black', marker='o', linewidths=1.1, zorder=5)
            if mask in full_cut:
                ax.scatter(pos[node], heights[node], s=45, c=[colors[full_cut.index(mask)]], edgecolors='black', marker='D', linewidths=.7, zorder=6)
        ax.set_ylabel('Hierarchy dissimilarity: max(W) − W\n(shifted Euclidean distance)', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False); ax.tick_params(axis='x', bottom=False, labelbottom=False)
        ax.margins(y=.14); ax.set_ylim(bottom=-max(1, float(z[-1, 2]) * .04))
        for j, (key, name, labels) in enumerate(zip(keys, names, display)):
            band = fig.add_subplot(grid[j + 1], sharex=ax)
            band.imshow(labels[leaves][None, :], aspect='auto', interpolation='nearest', extent=(0, 10 * n, 0, 1), cmap=ListedColormap(colors), vmin=-.5, vmax=len(colors) - .5)
            metric = metrics[key]; band.set_ylabel(f'{name}\nK={metric["K"]}; ARI={metric["ARI_vs_published_C1_C2"]:.3f}', rotation=0, ha='right', va='center', fontsize=10.5)
            band.set_yticks([]); band.tick_params(axis='x', bottom=False, labelbottom=False); band.spines[:].set_visible(False)
        band = fig.add_subplot(grid[6], sharex=ax)
        band.imshow((truth[leaves] == 'C2').astype(int)[None, :], aspect='auto', interpolation='nearest', extent=(0, 10 * n, 0, 1), cmap=ListedColormap(source_colors), vmin=-.5, vmax=1.5)
        for j, idx in enumerate(leaves):
            band.text(5 + 10 * j, .5, truth[idx], ha='center', va='center', fontsize=10, weight='bold', color='white')
        band.set_ylabel('Published group', rotation=0, ha='right', va='center', fontsize=11, weight='bold'); band.set_yticks([]); band.tick_params(axis='x', bottom=False, labelbottom=False); band.spines[:].set_visible(False)
        band = fig.add_subplot(grid[7], sharex=ax)
        values = a.mercaptopurine_normalized_LC50.to_numpy()[leaves]
        image = band.imshow(values[None, :], aspect='auto', interpolation='nearest', extent=(0, 10 * n, 0, 1), cmap='viridis', vmin=0, vmax=1)
        for j, val in enumerate(values):
            band.text(5 + 10 * j, .5, f'{val:.2f}', ha='center', va='center', fontsize=9, color='white' if val < .5 else '#17283C')
        band.set_ylabel('Mercaptopurine\nnormalized LC50', rotation=0, ha='right', va='center', fontsize=10.5); band.set_yticks([]); band.tick_params(axis='x', bottom=False, labelbottom=False); band.spines[:].set_visible(False)
        bottom = fig.add_subplot(grid[8], sharex=ax)
        bottom.set(xlim=(0, 180), ylim=(0, 1)); bottom.set_yticks([]); bottom.spines[:].set_visible(False)
        for j, idx in enumerate(leaves):
            bottom.text(5 + 10 * j, .5, f'P{int(a.iloc[idx].matched_pair)}', ha='center', va='center', fontsize=9)
        bottom.set_ylabel('Matched pair', rotation=0, ha='right', va='center', fontsize=10.5)
        bottom.set_xticks(5 + 10 * np.arange(n), ids[leaves], rotation=50, ha='right', fontsize=9)
        bottom.tick_params(axis='x', length=0, pad=7)
        handles = [Patch(facecolor=colors[j], label=f'Full MAP F{j} (n={len(block)})') for j, block in enumerate(summary['full']['clusters'])]
        handles += [plt.Line2D([0], [0], marker='D', color='none', markerfacecolor='white', markeredgecolor='black', label='Full MAP block, only when a clade'), plt.Line2D([0], [0], marker='o', color='none', markerfacecolor='none', markeredgecolor='black', label='Restricted MAP block')]
        fig.suptitle(f'ETV6::RUNX1 B-ALL: unrestricted full-exact inference on 18 clinically matched patients\nFull MAP vs {hierarchy}-tree restriction; fixed 9 C1 / 9 C2 pairs; temperature 1', fontsize=17, y=.987)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.57, .929), ncol=min(4, len(handles)), frameon=False, fontsize=10.5)
        c = summary['tree_comparisons'][hierarchy]
        fig.text(.19, .867, f'Full MAP is a valid cut of this tree: {c["unrestricted_MAP_is_valid_tree_cut"]}   |   Tree vs full MAP ARI: {c["restricted_MAP_vs_full_ARI"]:.3f}   |   Retained full posterior mass: {c["retained_full_posterior_mass"]:.3g}', fontsize=11, color='#34495E')
        fig.subplots_adjust(left=.19, right=.985, top=.83, bottom=.32)
        fig.text(.19, .145, 'Selection: exact sex / presenting WBC-category matching; minimum total age gap. No expression or response-value selection.', fontsize=10, color='#526173')
        fig.text(.19, .118, 'C1/C2 labels define the matched sample design and evaluation, not local clustering or K selection. Colours aligned for display only.', fontsize=10, color='#526173')
        fig.text(.19, .091, 'The 252 source genes were selected for C1/C2 differential expression: this is label-conditioned reclustering, not new-subtype validation.', fontsize=10, color='#526173')
        fig.text(.19, .064, 'Dendrogram is display scaffolding for full exact inference; unrestricted MAP does not use it. Source: Li et al., Nat Commun 16:1153 (2025).', fontsize=10, color='#526173')
        fig.text(.19, .037, 'LC50 is an ex vivo assay annotation, not clinical treatment outcome; lower normalized LC50 means greater sensitivity.', fontsize=10, color='#526173')
        cax = fig.add_axes([.70, .205, .28, .013]); fig.colorbar(image, cax=cax, orientation='horizontal', label='Normalized mercaptopurine LC50')
        try:
            for ext in ['png', 'svg', 'pdf']:
                fig.savefig(output.with_suffix('.' + ext), dpi=220, facecolor='white')
        finally:
            plt.close(fig)
    return {'n_patients': n, 'n_nodes': len(masks), 'tree_support_checked': True,
            'all_IDs_once': True, 'leaf_source_indices': leaves.tolist(),
            'outputs': [str(output.with_suffix('.' + ext)) for ext in ('png', 'svg', 'pdf')]}
