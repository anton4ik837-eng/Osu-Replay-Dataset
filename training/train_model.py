#!/usr/bin/env python3
"""Train Replay Lab multi-task MLP from reviewed feature/label JSON files."""
import argparse, json, math, sys
from pathlib import Path
import numpy as np

try:
    from .replay_ids import is_valid_replay_id
except ImportError:
    from replay_ids import is_valid_replay_id

TARGETS=("timing_level","rhythm_stability","aim_control","reading_consistency","stream_stability","burst_control")
CONF={"low":0.5,"medium":0.75,"high":1.0}

def ids(path):
    if not path.exists(): raise ValueError(f"Missing split file: {path}")
    return [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip() and not s.lstrip().startswith("#")]

def load(root):
    splits={s:ids(root/"splits"/f"{s}.txt") for s in ("train","validation","test")}
    sets={k:set(v) for k,v in splits.items()}
    for a,b in (("train","validation"),("train","test"),("validation","test")):
        if sets[a]&sets[b]: raise ValueError(f"Split leakage {a}/{b}: {sorted(sets[a]&sets[b])[:5]}")
    if any(not v for v in splits.values()): raise ValueError("All split files must contain replay IDs.")
    data={}
    for split,items in splits.items():
        for rid in items:
            if rid in data: raise ValueError(f"Duplicate replay ID: {rid}")
            fp=root/"processed"/"features"/f"{rid}.json"; lp=root/"labels"/f"{rid}.json"
            if not fp.is_file() or not lp.is_file(): raise ValueError(f"{rid}: missing features or labels.")
            f=json.loads(fp.read_text(encoding="utf-8")); l=json.loads(lp.read_text(encoding="utf-8"))
            if f.get("replay_id")!=rid or l.get("replay_id")!=rid or f.get("schema_version")!=1 or l.get("schema_version")!=1:
                raise ValueError(f"{rid}: replay ID/schema mismatch.")
            mode=f.get("mode"); raw=f.get("features"); parser_version=f.get("parser_version")
            if not is_valid_replay_id(rid, mode): raise ValueError(f"{rid}: invalid replay filename ID.")
            if not isinstance(parser_version,str) or not parser_version.strip(): raise ValueError(f"{rid}: parser_version is required.")
            if mode not in ("standard","mania") or not isinstance(raw,dict) or not raw: raise ValueError(f"{rid}: invalid mode/features.")
            feats={}
            for k,v in raw.items():
                if v is None: continue
                if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v): raise ValueError(f"{rid}: invalid feature {k}.")
                feats[k]=float(v)
            td=l.get("targets",l); targets={}
            for k in TARGETS:
                v=td.get(k)
                if v is None: targets[k]=None
                elif isinstance(v,bool) or not isinstance(v,(int,float)) or not 1<=v<=5: raise ValueError(f"{rid}: {k} must be 1..5 or null.")
                else: targets[k]=(float(v)-1)/4
            c=l.get("confidence","medium")
            if c not in CONF: raise ValueError(f"{rid}: invalid confidence.")
            data[rid]={"mode":mode,"features":feats,"targets":targets,"weight":CONF[c],"parser_version":parser_version}
    versions={sample["parser_version"] for sample in data.values()}
    if len(versions)!=1: raise ValueError(f"Mixed parser versions in dataset: {sorted(versions)}")
    return data,splits,versions.pop()

def matrices(data,splits):
    numeric=sorted({k for s in data.values() for k in s["features"]})
    names=numeric+["__mode_standard__","__mode_mania__"]
    med={}
    for k in numeric:
        vals=[data[r]["features"][k] for r in splits["train"] if k in data[r]["features"]]
        med[k]=float(np.median(vals)) if vals else 0.0
    def vec(s): return [s["features"].get(k,med[k]) for k in numeric]+[float(s["mode"]=="standard"),float(s["mode"]=="mania")]
    raw=np.asarray([vec(data[r]) for r in splits["train"]],dtype=float); mu=raw.mean(0); sd=raw.std(0); sd[sd<1e-8]=1
    X={};Y={};M={};W={}
    for split,items in splits.items():
        X[split]=(np.asarray([vec(data[r]) for r in items])-mu)/sd
        Y[split]=np.zeros((len(items),len(TARGETS))); M[split]=np.zeros_like(Y[split]); W[split]=np.ones_like(Y[split])
        for i,r in enumerate(items):
            for j,k in enumerate(TARGETS):
                v=data[r]["targets"][k]
                if v is not None: Y[split][i,j]=v;M[split][i,j]=1;W[split][i,j]=data[r]["weight"]
    return names,med,mu,sd,X,Y,M,W

def sig(z): return 1/(1+np.exp(-np.clip(z,-30,30)))
def pred(x,p): return sig(np.tanh(x@p["w1"]+p["b1"])@p["w2"]+p["b2"])
def objective(x,y,m,w,p,l2,grad=False):
    h=np.tanh(x@p["w1"]+p["b1"]); z=sig(h@p["w2"]+p["b2"]); mw=m*w; d=max(float(mw.sum()),1)
    e=(z-y)*mw; loss=float((e*e).sum()/d+l2*((p["w1"]**2).sum()+(p["w2"]**2).sum()))
    if not grad:return loss
    go=2*e*z*(1-z)/d; gh=(go@p["w2"].T)*(1-h*h)
    g={"w1":x.T@gh+2*l2*p["w1"],"b1":gh.sum(0),"w2":h.T@go+2*l2*p["w2"],"b2":go.sum(0)}
    return loss,g

def fit(X,Y,M,W,a):
    rng=np.random.default_rng(a.seed); n=X["train"].shape[1]; h=a.hidden
    p={"w1":rng.normal(0,math.sqrt(2/(n+h)),(n,h)),"b1":np.zeros(h),
       "w2":rng.normal(0,math.sqrt(2/(h+len(TARGETS))),(h,len(TARGETS))),"b2":np.zeros(len(TARGETS))}
    best=None; bestloss=float("inf"); bestepoch=0; stale=0
    for epoch in range(1,a.epochs+1):
        order=rng.permutation(len(X["train"]))
        for start in range(0,len(order),32):
            ix=order[start:start+32]; _,g=objective(X["train"][ix],Y["train"][ix],M["train"][ix],W["train"][ix],p,a.l2,True)
            for k in p:p[k]-=a.lr*g[k]
        vl=objective(X["validation"],Y["validation"],M["validation"],W["validation"],p,0)
        if vl<bestloss-1e-7: bestloss=vl;bestepoch=epoch;stale=0;best={k:v.copy() for k,v in p.items()}
        else:
            stale+=1
            if stale>=a.patience:break
    return best,bestepoch,bestloss

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data-root",type=Path,default=Path("."));ap.add_argument("--output",type=Path,default=Path("models/replay-model.json"))
    ap.add_argument("--min-train",type=int,default=20);ap.add_argument("--min-validation",type=int,default=5);ap.add_argument("--min-test",type=int,default=5)
    ap.add_argument("--epochs",type=int,default=1200);ap.add_argument("--patience",type=int,default=60);ap.add_argument("--lr",type=float,default=.01)
    ap.add_argument("--l2",type=float,default=.0005);ap.add_argument("--hidden",type=int,default=16);ap.add_argument("--seed",type=int,default=42);a=ap.parse_args()
    root=a.data_root.resolve();data,splits,parser_version=load(root);names,med,mu,sd,X,Y,M,W=matrices(data,splits)
    for j,t in enumerate(TARGETS):
        counts={s:int(M[s][:,j].sum()) for s in M}; req={"train":a.min_train,"validation":a.min_validation,"test":a.min_test}
        if any(counts[s]<req[s] for s in req): raise ValueError(f"Not enough reviewed labels for {t}: {counts}; required {req}.")
    p,epoch,vl=fit(X,Y,M,W,a); report={}; testpred=pred(X["test"],p)
    for j,t in enumerate(TARGETS):
        mask=M["test"][:,j]>0
        if not mask.any(): report[t]={"count":0,"mae":None,"baseline_mae":None};continue
        actual=Y["test"][mask,j]*4+1;guess=testpred[mask,j]*4+1;base=float(np.median(Y["train"][M["train"][:,j]>0,j]*4+1))
        report[t]={"count":int(mask.sum()),"mae":round(float(np.mean(abs(guess-actual))),4),"baseline_mae":round(float(np.mean(abs(actual-base))),4)}
        if report[t]["mae"]>=report[t]["baseline_mae"]:print(f"WARNING: {t} did not beat baseline.",file=sys.stderr)
    if not all(report[t]["mae"] is not None and report[t]["mae"] < report[t]["baseline_mae"] for t in TARGETS):
        raise ValueError("Test metrics did not beat the train-median baseline for every target; no model artifact exported.")
    payload={"model_name":"Replay Lab multi-task MLP","model_version":"1.0.0","trained":True,
      "architecture":{"input_size":len(names),"hidden":a.hidden,"outputs":len(TARGETS),"activation":"tanh/sigmoid"},
      "parser_version":parser_version,"feature_names":names,"normalization":{"median_imputation":med,"mean":mu.tolist(),"scale":sd.tolist()},
      "targets":list(TARGETS),"weights":{k:v.tolist() for k,v in p.items()},
      "training":{"seed":a.seed,"best_epoch":epoch,"validation_loss":vl,"counts":{s:len(v) for s,v in splits.items()},"test_metrics":report}}
    out=a.output if a.output.is_absolute() else root/a.output;out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(out),"best_epoch":epoch,"test_metrics":report},ensure_ascii=False,indent=2))

if __name__=="__main__":
    try:main()
    except (ValueError,OSError,json.JSONDecodeError) as e:print(f"TRAINING STOPPED: {e}",file=sys.stderr);raise SystemExit(2)
