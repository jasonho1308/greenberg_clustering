"""Render only the selected ETV6 source panel and average-tree comparison."""
from __future__ import annotations

from pathlib import Path
import csv
import json
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import adjusted_rand_score
from greenberg_clustering.large import fit_hierarchy
from greenberg_clustering.partition_utils import partition_labels
from clustering_reproduction.full_inference_comparison import aligned_display_labels, _palette


def _output(path, project_root):
    path = Path(path)
    if not path.is_absolute():
        path = Path(project_root).resolve() / path
    if path.suffix.lower() != '.png':
        raise ValueError('selected figure output must be PNG')
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def render_6(project_root, output):
    """Redraw authors' coordinates/labels/drug values; no Greenberg inference."""
    data = Path(project_root) / 'results/selected/etv6/data'
    output = _output(output, project_root)
    with (data / 'published_UMAP_all194.csv').open(newline='') as handle:
        coords = list(csv.DictReader(handle))
    with (data / 'mercaptopurine_all_available.csv').open(newline='') as handle:
        drug = list(csv.DictReader(handle))
    for row in coords:
        row['UMAP_1'] = float(row['UMAP_1']); row['UMAP_2'] = float(row['UMAP_2'])
    for row in drug:
        row['mercaptopurine_normalized_LC50'] = float(row['mercaptopurine_normalized_LC50'])
    assert len(coords) == len({row['id'] for row in coords}) == 194
    assert len(drug) == len({row['id'] for row in drug}) == 172
    counts = Counter(row['published_group'] for row in drug)
    medians = {group: float(np.median([row['mercaptopurine_normalized_LC50']
               for row in drug if row['published_group'] == group])) for group in ('C1', 'C2')}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(15,8.5),facecolor='white')
    ink='#17283C';muted='#526173';colors={'C1':'#BB5945','C2':'#247E9A'}
    fig.text(.055,.936,'One established subtype, two response-associated groups',fontsize=25,weight='bold',color=ink)
    fig.text(.055,.884,'ETV6::RUNX1 B-ALL: published transcriptomic groups C1 and C2',fontsize=16,color=muted)
    ax=fig.add_axes([.085,.275,.40,.49])
    for g in ['C1','C2']:
        selected=[r for r in coords if r['published_group']==g]
        ax.scatter([r['UMAP_1'] for r in selected],[r['UMAP_2'] for r in selected],s=36,c=colors[g],alpha=.83,edgecolors='white',linewidths=.35,label=f'{g} (n={len(selected)})')
    ax.set(xlabel='Published UMAP 1',ylabel='Published UMAP 2')
    ax.set_title('A   Transcriptomic structure: all 194 cases',loc='left',fontsize=14,weight='bold',pad=15)
    ax.legend(frameon=False,loc='upper left',fontsize=11)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=0)

    bx=fig.add_axes([.64,.275,.29,.49])
    for xpos,g in enumerate(['C1','C2']):
        selected=sorted([r for r in drug if r['published_group']==g],key=lambda r:(r['mercaptopurine_normalized_LC50'],r['id']))
        values=np.array([r['mercaptopurine_normalized_LC50'] for r in selected])
        # Deterministic horizontal offsets for readability; no outcome values altered.
        offsets=np.array([((i*7)%17-8)/58 for i in range(len(values))])
        bx.scatter(xpos+offsets,values,s=28,c=colors[g],alpha=.63,edgecolors='white',linewidths=.3)
        bx.plot([xpos-.23,xpos+.23],[medians[g]]*2,color=ink,lw=2.4)
    bx.set_xticks([0,1],[f'C1\nn={counts["C1"]}',f'C2\nn={counts["C2"]}'])
    bx.set(xlim=(-.5,1.5),ylim=(-.035,1.09),ylabel='Normalized mercaptopurine LC50')
    bx.set_title('B   Ex vivo drug sensitivity',loc='left',fontsize=14,weight='bold',pad=15)
    bx.text(.5,.99,'Reported P = 1.3 × 10⁻⁷',transform=bx.transAxes,ha='center',fontsize=12,color=ink)
    bx.text(.5,.93,'Two-sided Mann–Whitney U; bars = medians',transform=bx.transAxes,ha='center',fontsize=9,color=muted)
    bx.spines[['top','right']].set_visible(False)
    bx.tick_params(length=0)
    bx.grid(axis='y',color='#E6EBF0',zorder=0)
    fig.text(.055,.182,'C1 has higher mercaptopurine LC50 overall: lower ex vivo sensitivity.',fontsize=15,weight='bold',color=ink)
    fig.text(.055,.134,'No random subsampling: all discovery-cohort UMAP records and all available published mercaptopurine measurements are shown.',fontsize=10.5,color=muted)
    fig.text(.055,.101,'LC50: log-transformed, scaled 0–1; quantile-normalized across assays where applicable. Black bars: group medians.',fontsize=10,color=muted)
    fig.text(.055,.069,'Li et al., Nature Communications 16:1153 (2025), Fig. 1a/3d Source Data. Published coordinates/labels/P; not Greenberg inference.',fontsize=10,color=muted)
    fig.text(.055,.038,'Ex vivo sensitivity is not a clinical treatment recommendation. Clinical MRD differences were also reported separately in the paper.',fontsize=10,color=muted)
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output.with_suffix('.' + extension), dpi=240, facecolor='white')
    plt.close(fig)


def render_7(project_root, output):
    """Render one average hierarchy, asserting cached cut/probability alignment."""
    data = Path(project_root) / 'results/selected/etv6/inference'
    output = _output(output, project_root)
    frame = pd.read_csv(data / 'assignments.csv', dtype={'sample_id': str})
    outcomes = pd.read_csv(data / 'assignments_with_mercaptopurine.csv', dtype={'sample_id': str})
    assignments = {key: frame[key].to_numpy() for key in
                   ('average_restricted_MAP', 'average_ordinary_HCA', 'kmeans', 'knn_graph_spectral')}
    truth = frame.published_subgroup.to_numpy()
    with np.load(data / 'inference_arrays.npz', allow_pickle=False) as arrays:
        ids = arrays['sample_ids']; scores = arrays['scores']; z = arrays['average_linkage']
        expected_pairs = arrays['average_restricted_MAP']
    np.testing.assert_array_equal(ids, frame.sample_id)
    np.testing.assert_array_equal(ids, outcomes.sample_id)
    hierarchy = 'average'
    model = fit_hierarchy(scores, temperature=1., method=hierarchy)
    np.testing.assert_array_equal(partition_labels(model.map_clustering().masks, 194),
                                  assignments['average_restricted_MAP'])
    np.testing.assert_allclose(model.pairwise_marginals(), expected_pairs, rtol=1e-12, atol=1e-12)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','pdf.fonttype':42})
    source_colors=['#BB5945','#247E9A']
    reference_labels=assignments[hierarchy+'_restricted_MAP']
    keys=[hierarchy+'_restricted_MAP',hierarchy+'_ordinary_HCA','kmeans','knn_graph_spectral']
    names=['Tree-restricted MAP','Ordinary HCA','K-means','kNN-graph spectral']
    displays=[reference_labels]+[aligned_display_labels(assignments[key],reference_labels) for key in keys[1:]]
    palette=_palette(max(int(a.max()) for a in displays)+1)
    fig=plt.figure(figsize=(21,11))
    grid=fig.add_gridspec(7,1,height_ratios=[8,.45,.45,.45,.45,.5,.5],hspace=.09)
    ax=fig.add_subplot(grid[0]);leaves=np.array(dendrogram(z,ax=ax,no_labels=True,color_threshold=0,above_threshold_color='#7C8790',count_sort=False,distance_sort=False)['leaves'])
    assert sorted(leaves.tolist())==list(range(194))
    masks=[1<<i for i in range(194)];positions={int(leaf):5+10*i for i,leaf in enumerate(leaves)};heights={i:0. for i in range(194)}
    for row_id,row in enumerate(z):
        a,b=int(row[0]),int(row[1]);node=194+row_id
        mask=masks[a]|masks[b];masks.append(mask)
        assert model.children[mask]==(masks[a],masks[b])
        positions[node]=(positions[a]+positions[b])/2;heights[node]=float(row[2])
    assert set(masks)==set(model.energies)
    for cluster,mask in enumerate(model.map_clustering().masks):
        node=masks.index(mask)
        ax.scatter(positions[node],heights[node],marker='D',s=45,c=[palette[cluster]],edgecolors='black',linewidths=.6,zorder=5)
        if mask.bit_count()>=5:ax.annotate(f'M{cluster} (n={mask.bit_count()})',(positions[node],heights[node]),xytext=(0,8),textcoords='offset points',ha='center',fontsize=10)
    ax.set_ylabel('Hierarchy dissimilarity: max(W) − W\n(shifted Euclidean distance)',fontsize=11)
    ax.tick_params(axis='x',bottom=False,labelbottom=False);ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(bottom=-.8);ax.margins(y=.12)
    for i,(values,key,name) in enumerate(zip(displays,keys,names)):
        band=fig.add_subplot(grid[i+1],sharex=ax)
        band.imshow(values[leaves][None,:],aspect='auto',interpolation='nearest',extent=(0,1940,0,1),cmap=ListedColormap(palette),vmin=-.5,vmax=len(palette)-.5)
        k=len(np.unique(assignments[key]));ari=adjusted_rand_score(truth,assignments[key])
        band.set_ylabel(f'{name}\nK={k}; ARI={ari:.3f}',rotation=0,ha='right',va='center',fontsize=10)
        band.set_yticks([]);band.tick_params(axis='x',bottom=False,labelbottom=False)
        band.spines[:].set_visible(False)
    band=fig.add_subplot(grid[5],sharex=ax)
    band.imshow((truth[leaves]=='C2')[None,:].astype(int),aspect='auto',interpolation='nearest',extent=(0,1940,0,1),cmap=ListedColormap(source_colors),vmin=-.5,vmax=1.5)
    band.set_ylabel('Published C1/C2\n(evaluation only)',rotation=0,ha='right',va='center',fontsize=10)
    band.set_yticks([]);band.tick_params(axis='x',bottom=False,labelbottom=False);band.spines[:].set_visible(False)
    bottom=fig.add_subplot(grid[6],sharex=ax)
    drug_values=outcomes.mercaptopurine_normalized_LC50.to_numpy()[leaves]
    image=bottom.imshow(drug_values[None,:],aspect='auto',interpolation='nearest',extent=(0,1940,0,1),cmap=plt.get_cmap('viridis').with_extremes(bad='#D7DBDF'),vmin=0,vmax=1)
    bottom.set_ylabel('Mercaptopurine\nnormalized LC50',rotation=0,ha='right',va='center',fontsize=10)
    bottom.set_yticks([]);bottom.spines[:].set_visible(False)
    bottom.set_xticks(5+10*np.arange(194),ids[leaves],rotation=90,fontsize=3.8)
    bottom.tick_params(axis='x',length=0)
    bottom.set_xlabel('All 194 patients in fitted-tree leaf order; full IDs are preserved in SVG/PDF and the leaf-order CSV',fontsize=11,labelpad=8)
    handles=[Patch(facecolor=source_colors[0],label='Published C1 (n=118)'),Patch(facecolor=source_colors[1],label='Published C2 (n=76)'),Patch(facecolor='#D7DBDF',label='No drug measurement (n=22)'),plt.Line2D([0],[0],marker='D',color='none',markerfacecolor='white',markeredgecolor='black',label='Selected tree-MAP block root')]
    fig.suptitle(f'ETV6::RUNX1 B-ALL: clustering all 194 cases on the released 252-gene heatmap\n{hierarchy.capitalize()}-tree restriction; T=1. No random subsampling. Unrestricted full exact NOT run.',fontsize=19,y=.985)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,.905),ncol=4,frameon=False,fontsize=11)
    fig.subplots_adjust(left=.15,right=.985,top=.82,bottom=.235)
    fig.text(.15,.08,'Model/baseline colours are aligned for display only; published labels use a separate palette. Baseline K: silhouette over 2..193, never C1/C2 labels.',fontsize=10.5,color='#526173')
    fig.text(.15,.052,'Genes were selected for C1/C2 differential expression: this is label-conditioned reclustering, not independent discovery.',fontsize=10.5,color='#526173')
    fig.text(.15,.025,'Data: Li et al., Nature Communications 16:1153 (2025), Source Data / Supp Figure 1. Drug outcomes are post-fit annotations, not clustering inputs.',fontsize=10.5,color='#526173')
    cax=fig.add_axes([.82,.118,.16,.012]);fig.colorbar(image,cax=cax,orientation='horizontal',label='LC50: lower = more sensitive; grey = missing')
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output.with_suffix('.' + extension), dpi=200, facecolor='white')
    plt.close(fig)
    expected_leaves = pd.read_csv(data / 'average_leaf_annotations.csv', dtype={'sample_id': str})
    np.testing.assert_array_equal(ids[leaves], expected_leaves.sample_id)
