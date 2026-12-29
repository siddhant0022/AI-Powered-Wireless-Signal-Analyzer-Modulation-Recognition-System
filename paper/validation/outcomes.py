"""Prespecified scoring from a single frozen cache, with no confirmation-time fitting."""
from collections import defaultdict
import numpy as np
from scipy.special import softmax
from calibration import summarize_draws,calibration_metrics
from anomaly_metrics import binary_metrics,roc_auc_numpy,pr_auc_numpy
from checks import diagnostics,fft_power
from paper.verify import require
from research.diagnosis import decisions
from research.selective import operating,ranking,choose
from research.v2.measure import selective,strata,rule_calls,write_tables
from .protocol import first,WIDTHS,save,read,digest,C
from .records import FAMILIES


def aggregate(raw,cfg,w):
    def seq(x):
        return x.reshape(-1,16,*x.shape[1:])[:,:w]
    def avg(x):
        return seq(x).mean(1)
    p=summarize_draws(raw,cfg["T_star"],cfg["alpha_s"])
    std=np.sqrt(avg(p["snr_std_db"]**2)+seq(p["snr_mean_db"]).var(1))
    z=raw["logits"].astype(float)/cfg["T_star"]
    probs={"probability":avg(softmax(z,axis=1)),"mean_logits":softmax(avg(z),axis=1),
           "joint_mc":avg(p["probabilities"])}
    confidence={k:v.max(1) for k,v in probs.items()}
    confidence["joint_mc"]/=1+std/cfg["alpha_s"]
    return probs,confidence,avg(p["anomaly_probability"]),avg(p["type_probabilities"]),avg(p["snr_mean_db"])


def window_fit(raw,data,cfg):
    idx=data["family"]==0
    cuts={}
    for w in WIDTHS:
        probs,conf,*_=aggregate(raw,cfg,w)
        cuts[str(w)]={m:choose(ranking(conf[m][idx],p[idx].argmax(1)==data["mod"][idx]),.9)
                      for m,p in probs.items()}
    return cuts


def window_report(raw,data,spec,tables,boot):
    cfg=spec["cfg"]
    normal=data["family"]==0
    for w in WIDTHS:
        probs,conf,score,_,_=aggregate(raw,cfg,w)
        for name,p in probs.items():
            hit=p.argmax(1)==data["mod"]
            if name=="joint_mc":
                boot[f"w{w}"].append(hit[normal])
            for tier,ix in strata(data["snr"]).items():
                keep=ix&normal
                cm=calibration_metrics(p[keep],data["mod"][keep])
                bm=binary_metrics(~normal[ix],score[ix],cfg["binary_anom_threshold"])
                tau=spec["windows"][str(w)][name]
                op=operating(conf[name][keep],hit[keep],tau)
                tables["windows"].append(dict(seed=cfg["seed"],w=w,samples=128*w,tier=tier,method=name,
                    accuracy_all=hit[keep].mean(),ece=cm["ece"],nll=cm["nll"],brier=cm["brier"],tau=tau,
                    recall=bm["recall"],fpr=bm["false_positive_rate"],
                    roc_auc=roc_auc_numpy(~normal[ix],score[ix]),**op))


def signals(x,w):
    # Match checks.signal_checks for a one- or sixteen-window prefix.
    a=x[:,:w].reshape(-1,2,128)
    values=diagnostics(a)
    out={k:np.median(v.reshape(len(x),w),1) for k,v in values.items()}
    out["peak_bin"]=fft_power(a).reshape(len(x),w,-1).mean(1).argmax(1)-64
    return out


def diagnose(raw,data,spec,values,tables,w):
    cfg=spec["cfg"]
    seed=cfg["seed"]
    family=data["family"]
    prob,conf,score,types,mu=aggregate(raw,cfg,w)
    pred=dict(snr_mean_db=mu,confidence=conf["joint_mc"])
    det=softmax(raw["logits"].astype(float),axis=1).reshape(len(mu),16,-1)[:,:w].mean(1)
    det_score=raw["binary"].reshape(-1,16)[:,:w].mean(1)
    det_type=raw["type_probs_det"].reshape(len(mu),16,5)[:,:w].mean(1)
    for arm in ["det","det_gate","mc_gate","rules","mc_refit","rules_refit",
                "skip2","skip3","skip4","skip5","skip6"]:
        deterministic=arm.startswith("det")
        hit=(det if deterministic else prob["joint_mc"]).argmax(1)==data["mod"]
        cutoff=spec["mc_cut"] if arm.endswith("refit") else cfg["binary_anom_threshold"]
        scores=det_score if deterministic else score
        confidence=det.max(1) if deterministic else pred["confidence"]
        kind=np.where(scores>=cutoff,(det_type if deterministic else types).argmax(1)+1,0)
        rules=np.zeros(len(hit),int)
        if arm.startswith(("rules","skip")):
            kind,rules=rule_calls(pred,kind,values,cfg,spec["dsp"],int(arm[-1]) if arm.startswith("skip") else 0)
            review=rules==6
        elif arm=="det":
            review=np.zeros(len(hit),bool)
            kind=np.zeros(len(hit),int)
        else:
            tau=spec["fit"]["cutoffs"]["det"]["0.9"] if deterministic else cfg["tau_star"]
            review=(kind==0)&(confidence<tau)
        if arm in ("det","det_gate","mc_gate","rules","rules_refit"):
            tables["decisions"].extend(dict(seed=seed,w=w,arm=arm,recording_id=rid,
                 true_family=fam,alarm=k,review=int(r),rule=ru,correct=int(ok and fam==0),
                 score=s,confidence=c) for rid,fam,k,r,ru,ok,s,c in
                 zip(data["recording_id"],family,kind,review,rules,hit,scores,confidence))
        for tier,mask in strata(data["snr"]).items():
            info=dict(seed=seed,w=w,arm=arm,tier=tier)
            counts=decisions(family[mask],hit[mask],kind[mask],review[mask])
            tables["diagnosis"].append(dict(**info,**counts,**{f"rule_{j}":int((rules[mask]==j).sum())
                                             for j in range(1,10)}))
            if arm.startswith("skip"):
                continue
            if arm in ("mc_gate","mc_refit","det_gate"):
                for scope,eligible in [("all",family>=0),("seen",family<=5),("novel",(family==0)|(family>5))]:
                    ix=mask&eligible
                    label=family[ix]>0
                    if label.any():
                        tables["binary"].append(dict(**info,scope=scope,auc=roc_auc_numpy(label,scores[ix]),
                            pr=pr_auc_numpy(label,scores[ix]),**binary_metrics(label,scores[ix],cutoff)))
            for k,name in enumerate(FAMILIES):
                ix=mask&(family==k)
                if not ix.any():
                    continue
                sub=mask&((family==0)|(family==k))
                accept=(kind==0)&~review
                tables["families"].append(dict(**info,family=name,n=ix.sum(),unknown=(kind[ix]>0).mean(),
                    review=review[ix].mean(),accepted=accept[ix].mean(),
                    identified=(kind[ix]==k).mean() if 0<k<=5 else None,
                    known_accuracy=hit[ix].mean() if k==0 else None,
                    auc=roc_auc_numpy(family[sub]>0,scores[sub]) if k else None,
                    pr=pr_auc_numpy(family[sub]>0,scores[sub]) if k else None,
                    **{f"{key}{q}":np.percentile(v[ix],q) for q in (10,50,90)
                       for key,v in [("score",scores),("confidence",confidence)]}))


def paired(data,boot,n=1000):
    ok=data["family"]==0
    keys=np.stack([data[k][ok] for k in ("mod","snr","channel")],axis=1)
    _,ids=np.unique(keys,axis=0,return_inverse=True)
    cells=np.stack([np.flatnonzero(ids==i) for i in range(ids.max()+1)])
    rng=np.random.default_rng(518902)
    res=defaultdict(list)
    for start in range(0,n,40):
        idx=rng.integers(cells.shape[1],size=(min(40,n-start),*cells.shape))
        ix=cells[np.arange(len(cells))[:,None],idx].reshape(len(idx),-1)
        v={k:np.asarray(x)[:,ix].mean(-1) for k,x in boot.items()}
        for name in ("det","det_T","mc","joint_mc_det_T"):
            v[name+"_accuracy"]=v[name+"_hits"]/v[name+"_coverage"]
        for m in ("det","det_T","mc"):
            for f in ("coverage","accuracy"):
                v[m+"_minus_joint_"+f]=v[m+"_"+f]-v["joint_mc_det_T_"+f]
        v["direct_minus_raw_nll"]=v["mc_mix_T_nll"]-v["mc_nll"]
        v["direct_minus_detT_nll"]=v["mc_mix_T_nll"]-v["mc_det_T_nll"]
        v["gain16"]=v["w16"]-v["w1"]
        for key,x in v.items():
            res[key].extend(x.mean(0))
    return [dict(metric=k,lower=np.quantile(x,.025),upper=np.quantile(x,.975)) for k,x in res.items()]


def process(data,refs,folder,calibration=False):
    tables,boot=defaultdict(list),defaultdict(list)
    tables["groups"]=[{k:v[i] for k,v in data.items() if k!="X"} for i in range(len(data["X"]))]
    dsp={w:signals(data["X"],w) for w in (1,16)}
    for spec in refs:
        with np.load(folder/f"s{spec['cfg']['seed']}.npz") as d:
            raw=dict(d)
        if calibration:
            raw["type_probs_det"]=np.eye(5)[raw["type"]-1]  # rehearsal only, not used for fitting
            spec["windows"]=window_fit(raw,data,spec["cfg"])
        selective(first(raw),data,spec,tables,boot)
        window_report(raw,data,spec,tables,boot)
        for w in dsp:
            diagnose(raw,data,spec,dsp[w],tables,w)
            if not calibration:
                parity(data,raw,spec,w,tables)
    tables["intervals"]=paired(data,boot,40 if calibration else 1000)
    write_tables(folder,tables)


def parity(data,raw,spec,w,tables):
    """Replay actual service aggregation with cached model outputs, without a second forward."""
    from api.inference import Analyzer
    from types import FunctionType,SimpleNamespace
    from simulator import MODULATIONS
    fn=Analyzer.analyze
    cfg=spec["cfg"]
    runtime=SimpleNamespace(cfg=cfg,thresholds=spec["dsp"],model=SimpleNamespace(cfo_compensate=False),
                            calibration_path=True)
    rows=[r for r in tables["decisions"] if r["seed"]==cfg["seed"] and r["w"]==w and r["arm"]=="rules"]
    def cached(model,x,config):
        return summarize_draws(part,config["T_star"],config["alpha_s"])
    analyze=FunctionType(fn.__code__,dict(fn.__globals__,predict_frames=cached),fn.__name__,fn.__defaults__)
    mismatches=0
    for i,row in enumerate(rows):
        part={k:v[i*16:i*16+w] for k,v in raw.items()}
        result=analyze(runtime,data["X"][i,:w])
        mismatch=(result["rule"]!=row["rule"] or FAMILIES[row["alarm"]]!=result["anomaly_type"]
                  or not np.isclose(result["confidence"],row["confidence"]))
        mismatches+=int(mismatch)
        tables["service"].append(dict(seed=cfg["seed"],w=w,recording_id=row["recording_id"],
            label=result["modulation"],status=result["status"],rule=result["rule"],confidence=result["confidence"]))
    tables["parity"].append(dict(seed=cfg["seed"],w=w,n=len(rows),disagreements=mismatches))
