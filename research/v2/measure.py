"""Prespecified estimands. All choices supplied by the frozen design."""
import numpy as np
import torch
from scipy.special import softmax
from anomaly_metrics import roc_auc_numpy, pr_auc_numpy, binary_metrics
from calibration import calibration_metrics, sample_frames, summarize_draws
from checks import diagnostics, FEATURES, normalize
from paper.calibrate import table
from research.selective import distributions, ranking, operating
from research.diagnosis import decisions
from rules import decide
from .records import FAMILIES


def strata(db):
    return {"all":np.ones(len(db), bool), "low":db<0, "medium":(db>=0)&(db<10), "high":db>=10,
            **{str(k):db==k for k in np.unique(db)}}


@torch.inference_mode()
def infer(model, x, seed, batch, passes):
    x = normalize(x.reshape(-1,2,128))
    model.eval()
    raw = sample_frames(model, x, seed=seed, passes=passes, batch_size=batch)
    det = [model(t) for t in torch.from_numpy(x).split(batch)]
    raw["binary"] = torch.cat([t["anomaly_logit"] for t in det]).sigmoid().numpy().ravel()
    raw["type"] = torch.cat([t["type_logits"] for t in det]).argmax(1).numpy()+1
    return raw


def selective(first, data, spec, tables, boot):
    normal = data["family"] == 0
    y = data["mod"][normal]
    fit = spec["fit"]
    seed = fit["seed"]
    p, scores = distributions({k:v[normal] for k,v in first.items()}, fit["deterministic_T"],
                              fit["mixture_T"], fit["alpha_s"])
    rows = {}
    for method, (key, score) in scores.items():
        hit = p[key].argmax(1)==y
        rows[method] = hit
        for tier, mask in strata(data["snr"][normal]).items():
            curve = ranking(score[mask],hit[mask])
            if tier == "all":
                # Predeclared rank comparison, never used to select an application policy.
                top = np.argsort(-score,kind="stable")[:int(.45*len(score))]
                tables["fixed_rank"].append(dict(seed=seed,method=method,n=len(top),
                                                  accuracy=hit[top].mean(),coverage=len(top)/len(score)))
                for coverage, risk in zip(curve["coverage"], curve["risk"]):
                    tables["curves"].append(dict(seed=seed,method=method,coverage=coverage,risk=risk))
            for target, tau in fit["cutoffs"][method].items():
                op = operating(score[mask], hit[mask], tau)
                tables["selective"].append(dict(seed=seed,method=method,tier=tier,target=target,
                    accuracy_all=hit[mask].mean(),aurc=curve["aurc"],tau=tau,
                    incorrect_rate=op["wrong_accepted"]/op["n"] if tau is not None else None, **op))
    for name, prob in p.items():
        for tier, mask in strata(data["snr"][normal]).items():
            m = calibration_metrics(prob[mask], y[mask])
            bins = m.pop("bins")
            tables["calibration"].append(dict(seed=seed,method=name,tier=tier,**m))
            if tier=="all":
                tables["bins"].extend(dict(seed=seed,method=name,**b) for b in bins)
    for method in ("det","joint_mc_det_T","det_T","mc"):
        take = scores[method][1] >= fit["cutoffs"][method]["0.9"]
        boot[method+"_coverage"].append(take)
        boot[method+"_hits"].append(take & rows[method])
    for method in ("mc","mc_mix_T","mc_det_T"):
        boot[method+"_nll"].append(-np.log(np.maximum(p[method][np.arange(len(y)),y],1e-300)))


def windows(raw, data, spec, widths, tables, boot):
    n = len(data["snr"])
    cfg, fit = spec["cfg"], spec["fit"]
    pred = summarize_draws(raw, cfg["T_star"], cfg["alpha_s"])
    normal = data["family"]==0
    for w in widths:
        def prefix(x):
            return x.reshape(n,-1,*x.shape[1:])[:,:w]
        def avg(x):
            return prefix(x).mean(1)
        sigma = np.sqrt(avg(pred["snr_std_db"]**2)+prefix(pred["snr_mean_db"]).var(1))
        groups = {"probability":avg(softmax(raw["logits"].astype(float),axis=1)),
                  "mean_logits":softmax(avg(raw["logits"].astype(float)),axis=1),
                  "joint_mc":avg(pred["probabilities"])}
        for name, prob in groups.items():
            mc = name=="joint_mc"
            conf = prob.max(1)/(1+sigma/cfg["alpha_s"] if mc else 1.)
            tau = cfg["tau_star"] if mc else fit["cutoffs"]["det"]["0.9"]
            score = avg(raw["anomaly" if mc else "binary"])
            hit = prob.argmax(1)==data["mod"]
            if mc:
                boot[f"w{w}"].append(hit[normal])
            for tier, idx in strata(data["snr"]).items():
                mask = normal & idx
                m = calibration_metrics(prob[mask],data["mod"][mask])
                op = operating(conf[mask],hit[mask],tau)
                binary = binary_metrics(~normal[idx],score[idx],cfg["binary_anom_threshold"])
                tables["windows"].append(dict(seed=cfg["seed"],w=w,samples=128*w,tier=tier,method=name,
                    accuracy_all=hit[mask].mean(),ece=m["ece"],nll=m["nll"],brier=m["brier"],
                    recall=binary["recall"],fpr=binary["false_positive_rate"],
                    roc_auc=roc_auc_numpy(~normal[idx],score[idx]),**op))


def rule_calls(pred, kind, values, cfg, thresholds, skip=0):
    calls, rules = [], []
    for i, code in enumerate(kind):
        checks = {k:v[i] for k,v in values.items()}
        checks["flags"] = {k:checks[k]>thresholds[k] for k in FEATURES}
        if skip in (2,3,4):
            checks["flags"][("papr_f","clipping_ratio","kurtosis")[skip-2]]=False
        if (skip in (2,3,4) and code==skip-1) or (skip==5 and code in (4,5)):
            code=0
        row = decide(snr_db=pred["snr_mean_db"][i], confidence=pred["confidence"][i],
                     tau=0 if skip==6 else cfg["tau_star"], anomaly_type=FAMILIES[code],checks=checks)
        calls.append(FAMILIES.index(row["anomaly_type"]))
        rules.append(row["rule"])
    return np.array(calls), np.array(rules)


def diagnosis(first, data, spec, values, tables):
    cfg = spec["cfg"]
    seed = cfg["seed"]
    pred = summarize_draws(first,cfg["T_star"],cfg["alpha_s"])
    actual, db = data["family"], data["snr"]
    base = cfg["binary_anom_threshold"]
    for name in ("det","det_gate","mc_gate","mc_refit","rules","rules_refit",
                 "skip2","skip3","skip4","skip5","skip6"):
        det = name.startswith("det")
        score = first["binary" if det else "anomaly"]
        conf = softmax(first["logits"].astype(float),axis=1).max(1) if det else pred["confidence"]
        tau = spec["fit"]["cutoffs"]["det"]["0.9"] if det else cfg["tau_star"]
        hit = (first["logits"].argmax(1) if det else pred["modulation"]) == data["mod"]
        cutoff = spec["mc_cut"] if "refit" in name else base
        kind = np.where(score>=cutoff,first["type"] if det else first["type_probs"].argmax(1)+1,0)
        rule = np.zeros(len(kind),int)
        if name.startswith(("rules","skip")):
            kind,rule = rule_calls(pred,kind,values,cfg,spec["dsp"],int(name[-1]) if name.startswith("skip") else 0)
            review = rule==6
        else:
            review = (kind==0)&(conf<tau)&(name!="det")
        if name=="rules":
            tables["decisions"].extend(dict(seed=seed,group=i,family=a,called=k,rule=r,confidence=c,
                                            score=s,correct=int(h)) for i,(a,k,r,c,s,h) in
                                            enumerate(zip(actual,kind,rule,conf,score,hit)))
        for tier,mask in strata(db).items():
            counts = decisions(actual[mask],hit[mask],kind[mask],review[mask])
            tables["diagnosis"].append(dict(seed=seed,arm=name,tier=tier,threshold=cutoff,**counts,
                **{f"rule_{i}":int((rule[mask]==i).sum()) for i in range(1,10)}))
            if name.startswith("skip"):
                continue
            for k,family in enumerate(FAMILIES):
                select = mask & (actual==k)
                pos = mask & ((actual==0)|(actual==k))
                n = select.sum()
                accepted = select & (kind==0)&~review
                tables["families"].append(dict(seed=seed,arm=name,tier=tier,family=family,n=n,
                    unknown=(kind[select]>0).mean(),review=review[select].mean(),accepted=accepted.sum()/n,
                    identified=(kind[select]==k).mean() if 0<k<6 else None,
                    accuracy=hit[select].mean() if k==0 else None,
                    confidence10=np.quantile(conf[select],.1),median_confidence=np.median(conf[select]),
                    confidence90=np.quantile(conf[select],.9),median_score=np.median(score[select]),
                    score_auc=roc_auc_numpy(actual[pos]>0,score[pos]) if k else None,
                    score_pr=pr_auc_numpy(actual[pos]>0,score[pos]) if k else None))
            if name in ("det","mc_gate","mc_refit"):
                for scope, eligible in [("all",actual>=0),("seen",actual<=5),("novel",(actual==0)|(actual>5))]:
                    ix = eligible & mask
                    label = actual[ix]>0
                    tables["binary"].append(dict(seed=seed,tier=tier,arm=name,scope=scope,
                        auc=roc_auc_numpy(label,score[ix]),pr=pr_auc_numpy(label,score[ix]),
                        **binary_metrics(label,score[ix],cutoff)))


def bootstrap(data, boot, repeats, rng_seed):
    normal = data["family"]==0
    keys = np.stack([data[k][normal] for k in ("mod","snr","channel")],axis=1)
    _, ids = np.unique(keys,axis=0,return_inverse=True)
    cells = np.stack([np.flatnonzero(ids==i) for i in range(ids.max()+1)])
    rng = np.random.default_rng(rng_seed)
    results = []
    for start in range(0,repeats,50):
        idx = rng.integers(cells.shape[1], size=(min(50,repeats-start),*cells.shape))
        sample = cells[np.arange(len(cells))[:,None],idx].reshape(len(idx),-1)
        estimates = {k:np.asarray(v)[:,sample].mean(-1) for k,v in boot.items()}
        for method in ("det","joint_mc_det_T","det_T","mc"):
            estimates[method+"_accuracy"] = estimates[method+"_hits"]/estimates[method+"_coverage"]
        for key in ("accuracy","coverage"):
            estimates["det_minus_joint_"+key]=estimates["det_"+key]-estimates["joint_mc_det_T_"+key]
        estimates["direct_minus_raw_nll"]=estimates["mc_mix_T_nll"]-estimates["mc_nll"]
        estimates["direct_minus_old_nll"]=estimates["mc_mix_T_nll"]-estimates["mc_det_T_nll"]
        estimates["gain16"]=estimates["w16"]-estimates["w1"]
        results.append({k:v.mean(0) for k,v in estimates.items()})
    return [dict(metric=k,lower=lo,upper=hi) for k in results[0] if not k.endswith("_hits")
            for lo,hi in [np.quantile(np.concatenate([r[k] for r in results]),[.025,.975])]]


def write_tables(folder, tables):
    for key, rows in tables.items():
        table(folder/f"{key}.csv", rows)
