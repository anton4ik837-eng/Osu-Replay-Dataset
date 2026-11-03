#!/usr/bin/env python3
"""Incremental paired quality gate that preserves validated incumbent heads."""
from __future__ import annotations
import argparse, copy, json
from pathlib import Path
import numpy as np
import train_diagnostic_model as dm


def model_predictions(model, x):
    mean=np.asarray(model["normalization"]["feature_mean"],dtype=float)
    scale=np.asarray(model["normalization"]["feature_scale"],dtype=float)
    if len(mean)!=x.shape[1] or len(scale)!=x.shape[1]:
        raise ValueError("Model feature schema does not match the current trainer.")
    scale=np.where(scale<1e-8,1.0,scale)
    weights={k:np.asarray(v,dtype=float) for k,v in model["weights"].items()}
    _,pred=dm.forward((x-mean)/scale,weights)
    return np.clip(pred,0.0,1.0)


def active_names(model):
    return dm.active_target_names(model)


def head_model(model,name):
    names=list(model.get("target_names",[]))
    if name not in names:
        raise ValueError(f"Model does not contain output head {name}.")
    j=names.index(name)
    result=copy.deepcopy(model)
    result.pop("head_models",None)
    result["target_names"]=[name]
    result["active_target_names"]=[name]
    result["baseline_wins"]=[name]
    result["weights"]["w2"]=np.asarray(result["weights"]["w2"],dtype=float)[:,[j]].tolist()
    result["weights"]["b2"]=np.asarray(result["weights"]["b2"],dtype=float)[[j]].tolist()
    return result


def head_mae(pred, rows, name):
    lo,hi=dm.RANGES[name]
    values=[s["targets"].get(name) for s in rows]
    valid=np.asarray([v is not None for v in values],dtype=bool)
    _, _, minimum = dm.target_minimums(name)
    if int(valid.sum())<minimum:
        raise ValueError(f"Insufficient held-out labels for {name}: {int(valid.sum())} < {minimum}.")
    actual=np.asarray([(float(v)-lo)/(hi-lo) for v in values if v is not None])
    return float(np.mean(np.abs(pred[valid,0]-actual)))*(hi-lo),int(valid.sum())


def compare_models(root:Path,incumbent_path:Path,candidate_path:Path,
                   seed:int=42,min_relative_improvement:float=0.01,
                   merged_output:Path|None=None):
    incumbent=json.loads(incumbent_path.read_text(encoding="utf-8"))
    candidate=json.loads(candidate_path.read_text(encoding="utf-8"))
    if incumbent.get("feature_names")!=candidate.get("feature_names"):
        raise ValueError("Incumbent and candidate feature schemas differ.")
    samples,groups,counts=dm.build_dataset(root)
    samples,groups,player_grouping=dm.ensure_independent_split_groups(samples,groups)
    splits,player_disjoint=dm.split_groups(samples,groups,seed)
    train_rows,test_rows=splits["train"],splits["test"]
    if len(test_rows)<8:
        raise ValueError("Too few held-out segments for a paired model comparison.")
    x=np.asarray([s["features"] for s in test_rows],dtype=float)
    old_active=active_names(incumbent)
    new_active=active_names(candidate)
    old_heads=incumbent.get("head_models") or {n:head_model(incumbent,n) for n in old_active}
    new_heads=candidate.get("head_models") or {n:head_model(candidate,n) for n in new_active}
    selected={n:copy.deepcopy(h) for n,h in old_heads.items() if n in old_active}
    metrics={}
    accepted=[]
    for name in new_active:
        if name not in new_heads:
            continue
        new_head=new_heads[name]
        new_pred=model_predictions(new_head,x)
        new_mae,label_count=head_mae(new_pred,test_rows,name)
        if name in old_active and name in old_heads:
            old_pred=model_predictions(old_heads[name],x)
            old_mae,_=head_mae(old_pred,test_rows,name)
            required=old_mae*(1.0-min_relative_improvement)
            passed=new_mae<required
            metrics[name]={"kind":"incumbent_comparison","test_segments":label_count,
                "incumbent_mae":round(old_mae,6),"candidate_mae":round(new_mae,6),
                "required_max_mae":round(required,6),
                "relative_improvement_percent":round((old_mae-new_mae)/max(old_mae,1e-12)*100,4),
                "accepted":passed}
            if passed:
                selected[name]=copy.deepcopy(new_head)
                accepted.append(name)
        else:
            lo,hi=dm.RANGES[name]
            train_values=[s["targets"].get(name) for s in train_rows if s["targets"].get(name) is not None]
            minimum_train, _, minimum_test = dm.target_minimums(name)
            if len(train_values)<minimum_train:
                metrics[name]={"kind":"new_head_baseline","accepted":False,
                               "reason":f"Insufficient training labels: {len(train_values)} < {minimum_train}."}
                continue
            baseline_value=float(np.median([(float(v)-lo)/(hi-lo) for v in train_values]))
            actual_values=[s["targets"].get(name) for s in test_rows]
            valid=np.asarray([v is not None for v in actual_values],dtype=bool)
            if int(valid.sum())<minimum_test:
                metrics[name]={"kind":"new_head_baseline","accepted":False,
                               "reason":f"Insufficient held-out labels: {int(valid.sum())} < {minimum_test}."}
                continue
            actual=np.asarray([(float(v)-lo)/(hi-lo) for v in actual_values if v is not None])
            baseline_mae=float(np.mean(np.abs(np.full(len(actual),baseline_value)-actual)))*(hi-lo)
            required=baseline_mae*(1.0-min_relative_improvement)
            passed=new_mae<required
            metrics[name]={"kind":"new_head_baseline","test_segments":label_count,
                "candidate_mae":round(new_mae,6),"baseline_mae":round(baseline_mae,6),
                "required_max_mae":round(required,6),
                "relative_improvement_percent":round((baseline_mae-new_mae)/max(baseline_mae,1e-12)*100,4),
                "accepted":passed}
            if passed:
                selected[name]=copy.deepcopy(new_head)
                accepted.append(name)
    promotion=bool(accepted)
    result={"quality_gate":"passed" if promotion else "rejected",
        "incumbent_version":incumbent.get("model_version"),
        "candidate_version":candidate.get("model_version"),
        "min_relative_improvement_percent":min_relative_improvement*100,
        "player_disjoint":player_disjoint,"split_grouping":"player" if player_grouping else "replay","dataset":counts,
        "paired_test_segments":len(test_rows),"compared_heads":metrics,
        "accepted_candidate_heads":accepted,
        "preserved_incumbent_heads":sorted(set(old_active)-set(accepted)),
        "promotion_allowed":promotion}
    if promotion:
        merged=copy.deepcopy(candidate)
        merged["head_models"]=selected
        merged["target_names"]=list(selected)
        merged["active_target_names"]=list(selected)
        merged["baseline_wins"]=list(selected)
        merged["model_stage"]="incremental_composite"
        merged["training"]=dict(merged.get("training") or {})
        merged["training"]["composite_heads"]={n:("candidate" if n in accepted else "incumbent") for n in selected}
        if merged_output:
            merged_output.parent.mkdir(parents=True,exist_ok=True)
            merged_output.write_text(json.dumps(merged,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        result["composite_heads"]=merged["training"]["composite_heads"]
    else:
        result["reason"]="No candidate head improved its incumbent or held-out median baseline."
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path("."))
    parser.add_argument("--incumbent",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--min-relative-improvement",type=float,default=0.01)
    parser.add_argument("--merged-output",type=Path,default=Path("models/replay-diagnostic-model.merged.json"))
    parser.add_argument("--report-output",type=Path,default=Path("models/quality-gate-report.json"))
    args=parser.parse_args()
    if not 0.0<=args.min_relative_improvement<1.0:
        raise ValueError("Minimum relative improvement must be in [0, 1).")
    result=compare_models(args.data_root.resolve(),args.incumbent,args.candidate,
                          args.seed,args.min_relative_improvement,args.merged_output)
    args.report_output.parent.mkdir(parents=True,exist_ok=True)
    args.report_output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    # A rejected candidate is an expected quality-gate outcome, not a CI error.
    # The workflow reads promotion_allowed before deciding whether to replace champion.


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,json.JSONDecodeError) as exc:
        raise SystemExit(f"MODEL QUALITY GATE FAILED: {exc}")
