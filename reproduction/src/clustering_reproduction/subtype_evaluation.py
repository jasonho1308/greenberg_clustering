"""Label-blind molecular-subtype clustering benchmark, not a classifier.

Large cohorts use exact inference within a declared hierarchy ONLY. Full flat
exact inference is exercised on label-independent small random subsets. Already
log-normalized provider expression is never logged again. Linear intensities
are explicitly logged after raw-variance feature selection. Probe-level inputs
are a declared adaptation, not recovery of raw RNA-seq preprocessing. Labels
enter evaluation and displays only.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
import yaml

from greenberg_clustering.core import ClusterTrellis
from greenberg_clustering.partition_utils import partition_labels
from greenberg_clustering.large import fit_hierarchy
from clustering_reproduction.large_evaluation import select_baseline


BASELINES = ("kmeans", "ward", "average")


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        required={"expression","sample_ids","feature_ids","labels"}
        if not required.issubset(data.files):
            raise ValueError("missing required expression/identity/label arrays")
        result={key:data[key] for key in required}
        if "patient_ids" in data.files:
            result["patient_ids"]=data["patient_ids"]
    x=np.asarray(result["expression"],dtype=float)
    if x.ndim!=2 or len(x)<3 or x.shape[1]<1 or not np.isfinite(x).all():
        raise ValueError("finite samples x features matrix with at least 3 rows required")
    for key in ("sample_ids","labels"):
        value=result[key]
        if value.shape!=(len(x),) or value.dtype.kind!="U" or np.any(np.char.strip(value)==""):
            raise ValueError(f"invalid {key}")
    if len(set(result["sample_ids"]))!=len(x):
        raise ValueError("duplicate source sample identifiers")
    if result["feature_ids"].shape!=(x.shape[1],) or result["feature_ids"].dtype.kind!="U":
        raise ValueError("invalid feature identifiers")
    if len(set(result["feature_ids"]))!=x.shape[1]:
        raise ValueError("duplicate feature identifiers")
    if "patient_ids" in result:
        patients=result["patient_ids"]
        if patients.shape!=(len(x),) or patients.dtype.kind!="U" or np.any(np.char.strip(patients)=="") or len(set(patients))!=len(x):
            raise ValueError("provided patient identifiers must be nonempty and unique")
    if len(np.unique(result["labels"]))<2:
        raise ValueError("at least two annotated molecular groups are required")
    result["expression"]=x
    return result


def prepare_scores(expression,top_features=3000,input_scale="provider_log",epsilon=1e-8):
    """Select source-scale variance, log linear intensities only, center -distance."""
    x=np.asarray(expression,dtype=float)
    if x.ndim!=2 or len(x)<2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("finite samples x features required")
    if isinstance(top_features,(bool,np.bool_)) or not isinstance(top_features,(int,np.integer)) or top_features<1:
        raise ValueError("top_features must be a positive integer")
    if input_scale not in ("provider_log","linear_intensity"):
        raise ValueError("input_scale must be explicitly provider_log or linear_intensity")
    if not np.isfinite(epsilon) or epsilon<=0:
        raise ValueError("epsilon must be finite and positive")
    if input_scale=="linear_intensity" and np.any(x<0):
        raise ValueError("linear intensities must be nonnegative")
    variance=x.var(axis=0)
    if not np.isfinite(variance).all():
        raise ValueError("feature variance overflow")
    selected=np.argsort(-variance,kind="stable")[:min(top_features,x.shape[1])]
    features=x[:,selected]
    if input_scale=="linear_intensity":
        with np.errstate(over="ignore",invalid="ignore"):
            features=np.log(features+epsilon)
        if not np.isfinite(features).all():
            raise ValueError("log intensity overflow")
    distances=pdist(features,metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("distance overflow")
    scores=squareform(-distances+distances.mean())
    return features,scores,squareform(distances),selected


def label_metrics(truth,assignments,pairs=None):
    truth=np.asarray(truth)
    if len(np.unique(truth))<2:
        return {"ari":None,"nmi":None,"pairwise_brier":None}
    upper=np.triu_indices(len(truth),1)
    target=(truth[:,None]==truth[None,:])[upper].astype(float)
    predicted=(assignments[:,None]==assignments[None,:])[upper] if pairs is None else pairs[upper]
    return {"ari":float(adjusted_rand_score(truth,assignments)),
            "nmi":float(normalized_mutual_info_score(truth,assignments)),
            "pairwise_brier":float(np.mean((predicted-target)**2))}


def _fit_tree(scores,temperature,method):
    model=fit_hierarchy(scores,temperature=temperature,method=method)
    labels=partition_labels(model.map_clustering().masks,len(scores))
    return model,labels,model.pairwise_marginals()


def _baselines(features,distances,settings,seed):
    fitted={}
    for method in BASELINES:
        start=time.perf_counter()
        labels,silhouette,candidates=select_baseline(features,distances,method,
            k_min=2,k_max=settings["k_max"],n_init=settings["n_init"],seed=seed)
        fitted[method]=(labels,silhouette,candidates,time.perf_counter()-start)
    return fitted




def evaluate_dataset(prepared,settings,output_dir,metadata=None,input_scale="provider_log",epsilon=1e-8):
    """Fit every declared method before comparing assignments with source labels."""
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    data=load_data(prepared); x=data["expression"]; truth=data["labels"]; n=len(x)
    features,scores,distances,selected=prepare_scores(x,settings["top_features"],input_scale,epsilon)
    rows=[]; assignments={}; matrices={}; baseline_candidates={}
    for method in settings["hierarchies"]:
        for temperature in settings["temperatures"]:
            name=f"trellis_{method}_T{temperature:g}"
            start=time.perf_counter()
            model,labels,pairs=_fit_tree(scores,temperature,method)
            seconds=time.perf_counter()-start
            assignments[name]=labels; matrices[name]=pairs
            rows.append({"method":name,"scope":"exact within hierarchy, NOT full flat posterior",
                         "clusters":int(len(np.unique(labels))),"seconds":seconds,
                         "log_partition":model.log_partition,"expected_clusters":model.expected_clusters,
                         "silhouette":None,**label_metrics(truth,labels,pairs)})
    for method,(labels,silhouette,candidates,seconds) in _baselines(features,distances,settings,settings["seed"]).items():
        name="baseline_"+method; assignments[name]=labels; baseline_candidates[name]=candidates
        rows.append({"method":name,"scope":"hard clustering; K chosen by silhouette, not labels",
                     "clusters":int(len(np.unique(labels))),"seconds":seconds,
                     "log_partition":None,"expected_clusters":None,"silhouette":silhouette,
                     **label_metrics(truth,labels)})
    reference=f'trellis_{settings["reference_hierarchy"]}_T{settings["reference_temperature"]:g}'
    if reference not in assignments:
        raise ValueError("reference hierarchy/temperature must be in the declared grid")
    rng=np.random.default_rng(settings["seed"])
    subset_rows=[]; subset_indices=[]; exact_pairs=[]; exact_labels=[]
    size=min(settings["exact_subset_size"],n)
    for repeat in range(settings["exact_subset_repeats"]):
        indices=np.sort(rng.choice(n,size=size,replace=False))
        subset_indices.append(indices)
        # Feature selection and score centering are re-fit on each actual subset.
        subfeatures,subscores,subdistances,_=prepare_scores(x[indices],settings["top_features"],input_scale,epsilon)
        start=time.perf_counter()
        exact=ClusterTrellis.from_pairwise(subscores,temperature=settings["reference_temperature"]).fit()
        labels=partition_labels(exact.map_clustering().masks,size)
        pairs=exact.pairwise_marginals()
        exact_pairs.append(pairs); exact_labels.append(labels)
        subset_rows.append({"repeat":repeat,"n":size,"method":"full_exact",
            "clusters":int(len(np.unique(labels))),"seconds":time.perf_counter()-start,
            "pair_rmse_vs_exact":0.,"retained_mass":1.,**label_metrics(truth[indices],labels,pairs)})
        for hierarchy in settings["hierarchies"]:
            start=time.perf_counter(); model,labels,approx=_fit_tree(subscores,settings["reference_temperature"],hierarchy)
            upper=np.triu_indices(size,1)
            if model.log_partition-exact.log_partition>1e-8:
                raise AssertionError('restricted support mass exceeds full exact partition function')
            subset_rows.append({"repeat":repeat,"n":size,"method":"trellis_"+hierarchy,
                "clusters":int(len(np.unique(labels))),"seconds":time.perf_counter()-start,
                "pair_rmse_vs_exact":float(np.sqrt(np.mean((approx[upper]-pairs[upper])**2))),
                "retained_mass":float(np.exp(min(0.,model.log_partition-exact.log_partition))),
                **label_metrics(truth[indices],labels,approx)})
        for method,(labels,_,_,seconds) in _baselines(subfeatures,subdistances,settings,settings["seed"]+repeat).items():
            subset_rows.append({"repeat":repeat,"n":size,"method":"baseline_"+method,
                "clusters":int(len(np.unique(labels))),"seconds":seconds,
                "pair_rmse_vs_exact":None,"retained_mass":None,**label_metrics(truth[indices],labels)})
    stable=[]
    retain=max(3,int(n*settings["stability_fraction"]))
    for repeat in range(settings["stability_repeats"]):
        indices=np.sort(rng.choice(n,size=retain,replace=False))
        _,subscores,_,_=prepare_scores(x[indices],settings["top_features"],input_scale,epsilon)
        _,labels,_=_fit_tree(subscores,settings["reference_temperature"],settings["reference_hierarchy"])
        stable.append({"repeat":repeat,"n":retain,"ari_vs_full_fit_on_overlap":float(adjusted_rand_score(assignments[reference][indices],labels))})
    table=pd.DataFrame(rows); subsets=pd.DataFrame(subset_rows)
    stability=pd.DataFrame(stable,columns=["repeat","n","ari_vs_full_fit_on_overlap"])
    table.to_csv(output/"methods.csv",index=False); subsets.to_csv(output/"exact_subsets.csv",index=False)
    stability.to_csv(output/"stability.csv",index=False)
    pd.DataFrame({"sample_id":data["sample_ids"],"source_subtype":truth,**assignments}).to_csv(output/"assignments.csv",index=False)
    np.savez_compressed(output/"model_arrays.npz",scores=scores,distances=distances,selected_indices=selected,
        sample_ids=data["sample_ids"],**{name:value for name,value in matrices.items()})
    np.savez_compressed(output/"exact_subset_arrays.npz",indices=np.asarray(subset_indices),
        sample_ids=data["sample_ids"][np.asarray(subset_indices,dtype=int)],exact_pairs=np.asarray(exact_pairs),exact_labels=np.asarray(exact_labels))
    summary={"n_samples":n,"n_features_available":x.shape[1],"n_features_selected":len(selected),
        "subtype_counts":{str(k):int(v) for k,v in zip(*np.unique(truth,return_counts=True))},
        "patient_ids_available": "patient_ids" in data,"prepared_sha256":hashlib.sha256(Path(prepared).read_bytes()).hexdigest(),
        "metadata":metadata,"settings":settings,"reference_method":reference,"baseline_candidates":baseline_candidates,
        "objective":"within-only; sum of unordered within-cluster scores / temperature",
        "input_scale":input_scale,"local_log_offset":epsilon if input_scale=="linear_intensity" else None,
        "score_construction":"source-scale variance selection, natural log only for linear intensities, centered negative Euclidean; NO kernel or SD scaling",
        "full_cohort_probability_scope":"exact WITHIN each selected hierarchy; full flat posterior not computed",
        "label_use":"evaluation/display only; no label-selected features, sample subsets, K, hierarchy or temperature",
        "exact_subset_draws":settings["exact_subset_repeats"],"exact_subset_size":size,
        "exact_subset_limit":"overlapping random small subsets; not independent clinical validation or a full-cohort exact-error bound",
        "stability_mean_ari":float(stability.ari_vs_full_fit_on_overlap.mean()) if len(stability) else None,
        "stability_limit":"sample-subsampling stability, not prediction or biological calibration"}
    (output/"metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary,table,subsets


def validate_settings(raw):
    result={"seed":3353,"top_features":3000,"hierarchies":["average","complete"],"temperatures":[.5,1.,2.],
        "reference_hierarchy":"average","reference_temperature":1.,"k_max":15,"n_init":10,
        "exact_subset_repeats":20,"exact_subset_size":12,"stability_repeats":5,"stability_fraction":.8}
    result.update(raw)
    for key in ("seed","top_features","k_max","n_init","exact_subset_repeats","exact_subset_size","stability_repeats"):
        v=result[key]
        if isinstance(v,bool) or not isinstance(v,int) or v<(0 if key in ("seed","stability_repeats") else 1):
            raise ValueError(f"invalid {key}")
    if not 3<=result["exact_subset_size"]<=12 or not 2<=result["k_max"] or not 0<result["stability_fraction"]<=1:
        raise ValueError("invalid subset size, K range or stability fraction")
    if not result["hierarchies"] or len(set(result["hierarchies"]))!=len(result["hierarchies"]) or not set(result["hierarchies"])<={"average","complete"}:
        raise ValueError("invalid hierarchies")
    temperatures=result["temperatures"]
    if not temperatures or len(set(temperatures))!=len(temperatures) or any(isinstance(t,bool) or not np.isfinite(t) or t<=0 for t in temperatures):
        raise ValueError("invalid temperatures")
    if result["reference_hierarchy"] not in result["hierarchies"] or result["reference_temperature"] not in temperatures:
        raise ValueError("reference must occur in prespecified grid")
    return result


def run(config_path,output_dir):
    config_path=Path(config_path).resolve(); root=config_path.parent.parent
    cfg=yaml.safe_load(config_path.read_text()); settings=validate_settings(cfg.get("settings",{}))
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    summaries={}; tables=[]; subsets=[]
    with threadpool_limits(limits=1):
        for name,spec in cfg["datasets"].items():
            meta=json.loads((root/spec["metadata"]).read_text())
            summary,table,small=evaluate_dataset(root/spec["prepared"],settings,output/name,metadata=meta,
                input_scale=spec["input_scale"],epsilon=spec.get("epsilon",1e-8))
            summary["source_citation"]=spec.get("citation")
            summaries[name]=summary; table.insert(0,"dataset",name); small.insert(0,"dataset",name)
            tables.append(table); subsets.append(small)
    table=pd.concat(tables,ignore_index=True); small=pd.concat(subsets,ignore_index=True)
    table.to_csv(output/"evaluation.csv",index=False); small.to_csv(output/"exact_subsets.csv",index=False)
    lines=["# Molecular-subtype clustering benchmark","",
        "**Unsupervised clustering, not a trained classifier or held-out patient prediction.** Labels are used only after fitting.","",
        "Full-cohort trellis results are exact **within a chosen hierarchy**, not full flat-partition inference. Exact flat inference is separately evaluated on random small subsets. No removed energy model has been reintroduced.","",
        "## Input and settings","",
        "Select 3,000 probes/features by variance on the source scale. B-ALL linear MAS5 intensities are then transformed with natural log(x+1e-8); already-log medulloblastoma expression is NOT logged again. Scores are centered negative Euclidean distances, with no median kernel or unit-SD rescaling. Probe-level inputs are an explicit adaptation to these microarrays, not the original RNA-seq experiment. Temperatures 0.5, 1, 2 and average/complete hierarchies are prespecified; all are reported without choosing the best by label agreement. Baseline K is selected by silhouette, never known subtype count.","",
        "## Full-cohort performance","",table[["dataset","method","clusters","ari","nmi","pairwise_brier"]].to_markdown(index=False),"",
        "ARI: 1 is perfect partition agreement; 0 is chance-adjusted agreement. NMI: higher is greater information agreement. Brier here is descriptive pairwise agreement with source labels, not clinical probability calibration.","",
        "For fixed scores and support, positive temperature rescales all partition log weights without changing the MAP partition. Identical MAP ARI across temperatures is therefore expected; it is not independent validation. Temperatures affect posterior uncertainty.","",
        "## Full-exact random subsets","",
        "Each subset re-fits feature selection and score centering. Subsets overlap, so their dispersion is not an independent-test confidence interval.","",
        small.groupby(["dataset","method"])[["ari","nmi","clusters","pair_rmse_vs_exact","retained_mass"]].mean().round(4).to_markdown(),"",
        "## Cohort details and figures",""]
    for name,summary in summaries.items():
        meta=summary['metadata'] or {}
        accession=meta.get('accession',meta.get('dataset','source cohort'))
        source_total=meta.get('source_n_samples',meta.get('source_sample_count'))
        excluded=meta.get('n_excluded',meta.get('excluded_count'))
        citation=f"[{summary['source_citation']}]" if summary['source_citation'] else ''
        lines += [f"### {name}","",f"- Source cohort: {accession}.{citation}",
                  f"- Source samples: `{source_total}`; exclusions under predefined eligibility: `{excluded}`.",
                  f"- {summary['n_samples']} included source samples; subtype counts: `{summary['subtype_counts']}`.",
                  f"- Input scale: `{summary['input_scale']}`; local log offset: `{summary['local_log_offset']}`.",
                  f"- Verified patient IDs supplied: `{summary['patient_ids_available']}`. Sample identity must not be silently equated with patient identity.",
                  f"- Reference subsampling stability ARI: `{summary['stability_mean_ari']}`; this is not predictive accuracy.",
                  f"- Full source/label/transformation limitations are preserved in `{name}/metrics.json`.","",
                  ""]
    lines += ["## Interpretation limits","",
        "Molecular annotations may themselves be expression-derived, and external agreement is not independent clinical validation. Cohort-specific batches and probe annotations may limit transfer. A well-normalized posterior can still fit source subtypes poorly. Full-cohort restricted results do not establish the accuracy of the unavailable full posterior.",""]
    if "sources" in cfg:
        lines += [(root/cfg["sources"]).read_text()]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    body="<h1>Molecular-subtype clustering benchmark</h1><pre style='white-space:pre-wrap'>"+html.escape("\n".join(line for line in lines if not line.startswith("![")))+"</pre>"
    (output/"report.html").write_text("<!doctype html><meta charset='utf-8'><title>Subtype benchmark</title><body style='font-family:system-ui;max-width:1200px;margin:24px auto'>"+body+"</body>")
    (output/"summary.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n")
    return summaries


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("config/subtypes.yaml"))
    parser.add_argument("--output-dir",type=Path,default=Path("results/subtypes"))
    args=parser.parse_args(argv)
    print(json.dumps(run(args.config,args.output_dir),indent=2,allow_nan=False))


if __name__=="__main__": main()
