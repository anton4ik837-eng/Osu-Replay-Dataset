#!/usr/bin/env python3
"""Paired held-out quality gate: candidate must beat the incumbent model."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import train_diagnostic_model as dm

def model_predictions(model, x):
    mean=np.asarray(model["normalization"]["feature_mean"],dtype=float)
    scale=np.asarray(model["normalization"]["feature_scale"],dtype=float)
    if len(mean)!=x.shape[1] or len(scale)!=x.shape[1]:
        raise ValueError("Model feature schema does not match the current trainer.")
    scale[scale<1e-8]=1.0
    weights={k:np.asarray(v,dtype=float) for k,v in model["weights"].items()}
    _,pred=dm.forward((x-mean)/scale,weights)
    return np.clip(pred,0.0,1.0)

def shared_active_targets(incumbent,candidate):
    """Return shared validated heads and their independent output-column indices."""
    old_names=list(incumbent.get("target_names",[]))
    new_names=list(candidate.get("target_names",[]))
    old_active=set(dm.active_target_names(incumbent))
    new_active=set(dm.active_target_names(candidate))
    return [(name,old_names.index(name),new_names.index(name))
            for name in old_names if name in new_names and name in old_active and name in new_active]

def compare_models(root:Path,incumbent_path:Path,candidate_path:Path,
                   seed:int=42,min_relative_improvement:float=0.01):
    incumbent=json.loads(incumbent_path.read_text(encoding="utf-8"))
    candidate=json.loads(candidate_path.read_text(encoding="utf-8"))
    if incumbent.get("feature_names")!=candidate.get("feature_names"):
        raise ValueError("Incumbent and candidate feature schemas differ.")
    samples,groups,counts=dm.build_dataset(root)
    splits,player_disjoint=dm.split_groups(samples,groups,seed)
    test=splits["test"]
    if len(test)<8:
        raise ValueError("Too few held-out segments for a paired model comparison.")
    shared=shared_active_targets(incumbent,candidate)
    result={"quality_gate":"rejected","incumbent_version":incumbent.get("model_version"),
      "candidate_version":candidate.get("model_version"),
      "min_relative_improvement_percent":min_relative_improvement*100.0,
      "player_disjoint":player_disjoint,"dataset":counts,"paired_test_segments":len(test),
      "compared_heads":{},"promotion_allowed":False}
    if not shared:
        result["reason"]=("No overlapping output head is validated in both incumbent and candidate; "
                          "the candidate cannot replace the incumbent.")
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return result
    x=np.asarray([s["features"] for s in test],dtype=float)
    old_pred=model_predictions(incumbent,x)
    new_pred=model_predictions(candidate,x)
    metrics={}; passed=True
    for name,old_j,new_j in shared:
        vals=[s["targets"].get(name) for s in test]
        valid=np.asarray([v is not None for v in vals],dtype=bool)
        if int(valid.sum())<(2 if name.startswith("hold_release_") else 5):
            raise ValueError(f"Insufficient paired test labels for incumbent head {name}.")
        lo,hi=dm.RANGES[name]
        actual=np.asarray([(float(v)-lo)/(hi-lo) for v in vals if v is not None])
        old_mae=float(np.mean(np.abs(old_pred[valid,old_j]-actual)))*(hi-lo)
        new_mae=float(np.mean(np.abs(new_pred[valid,new_j]-actual)))*(hi-lo)
        required=old_mae*(1.0-min_relative_improvement)
        head_pass=new_mae<required
        metrics[name]={"test_segments":int(valid.sum()),"incumbent_mae":round(old_mae,6),
          "candidate_mae":round(new_mae,6),"required_max_mae":round(required,6),
          "relative_improvement_percent":round((old_mae-new_mae)/max(old_mae,1e-12)*100.0,4),
          "passes":head_pass}
        passed=passed and head_pass
    result["quality_gate"]="passed" if passed else "rejected"
    result["compared_heads"]=metrics
    result["promotion_allowed"]=passed
    if not passed: result["reason"]="Candidate did not improve every shared validated output head."
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path("."))
    parser.add_argument("--incumbent",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--min-relative-improvement",type=float,default=0.01)
    parser.add_argument("--report-output",type=Path,default=Path("models/quality-gate-report.json"))
    args=parser.parse_args()
    if not 0.0<=args.min_relative_improvement<1.0:
        raise ValueError("Minimum relative improvement must be in [0, 1).")
    result=compare_models(args.data_root.resolve(),args.incumbent,args.candidate,
                          args.seed,args.min_relative_improvement)
    args.report_output.parent.mkdir(parents=True,exist_ok=True)
    args.report_output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if not result["promotion_allowed"]: raise SystemExit(3)

if __name__=="__main__":
    try: main()
    except (OSError,ValueError,KeyError,json.JSONDecodeError) as exc:
        raise SystemExit(f"MODEL QUALITY GATE FAILED: {exc}")
