"""Read only completed studies. No threshold search or confirmation inference."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from paper.verify import read,require
from paper.protocol import digest,read_split
from paper.calibrate import table
from .protocol import OUT,F,P2,guard,MAN

SEEDS=(2026,2027,2028)
P=OUT/"probes"
J="joint_mc_det_T"

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def subset(data,**filters):
    return [r for r in data if all(r[k]==str(v) for k,v in filters.items())]

def verify_files(d):
    for name,h in read(d/"complete.json").items():
        require(digest(d/name)==h,f"Drift in {name}")

def stats(a):
    z=np.array(a,float)
    z=z[np.isfinite(z)]
    return dict(n_seeds=len(z),mean=z.mean() if z.size else "",sd=z.std(ddof=1) if z.size>1 else "")

def summarize(data,keys):
    groups=defaultdict(list)
    for r in data:
        groups[tuple(r[k] for k in keys.split())].append(r)
    for group,chunk in groups.items():
        meta=dict(zip(keys.split(),group))
        for metric in chunk[0]:
            if metric in {*meta,"seed","batch"}:
                continue
            arr=[]
            for s in SEEDS:
                nums=[float(r[metric]) for r in chunk if r["seed"]==str(s) and r[metric]!=""]
                arr.append(np.mean(nums) if nums else "")
            if any(v!="" for v in arr):
                yield meta,metric,arr

def entry(source,key,metric,arr):
    return dict(source=source,condition=" ".join(f"{k}={v}" for k,v in key.items()),metric=metric,
                **dict(zip(("s2026","s2027","s2028"),arr)),**stats([x for x in arr if x!=""]))

def baseline():
    import torch
    from model import load_model_checkpoint
    torch.set_num_threads(1)
    out=[]
    for name,domain in [("mod_only","simulated"),("radio_snr","radioml")]:
        vals=defaultdict(list)
        data=read_split(Path("data"),domain,"val")
        x=torch.as_tensor(data["X"][:16])
        for run in read(P2/"selected.json")[name]:
            d=P2/run
            require(digest(d/"best_model.pt")==read(d/"frozen.json")["sha256"],"checkpoint drift")
            net,_=load_model_checkpoint(d/"best_model.pt")
            with torch.inference_mode():
                y=net.eval()(x)
                logits=y[0] if isinstance(y,tuple) else y
                require(logits.shape==(16,11) and torch.isfinite(logits).all(),"baseline")
            params=sum(p.numel() for p in net.parameters())
            m=read(d/"test_metrics.json")[domain]
            vals["overall"].append(m["accuracy"]*100)
            for label,db in [("0-18",range(0,20,2)),("8-12",[8,10,12]),*((str(i),[i]) for i in [8,10,12])]:
                vals[label].append(np.mean([m["accuracy_by_snr"][str(i)] for i in db])*100)
        for k,a in vals.items():
            out.append(dict(model=name,data=domain,db=k,params=params,split="70/15/15 normal frames; 60 epochs",
                            s2026=a[0],s2027=a[1],s2028=a[2],accuracy_pct=np.mean(a),sd=np.std(a,ddof=1)))
    for k,val in zip(("overall","0-18","8-12","8","10","12"),(59.9,">80 (reported)",np.mean([79.27,82.14,84.09]),79.27,82.14,84.09)):
        out.append(dict(model="CCLDNN (He & Zeng 2024, Fig 6 and comparison table)",data="RadioML 2016.10A",
            db=k,params=754459,split="unmatched partition; 30 epochs",s2026="",s2027="",s2028="",accuracy_pct=val,sd=""))
    table(OUT/"baseline_parity.csv",out)

def md(path,title,items):
    keys=list(items[0])
    def line(x):
        return "| "+" | ".join(str(v).replace("|","/") for v in x)+" |\n"
    path.write_text("# "+title+"\n\n"+line(keys)+line(["---"]*len(keys))+"".join(
        line(f"{v:.6g}" if isinstance(v,float) else v for v in r.values()) for r in items),encoding="utf8")

def build():
    guard(MAN,(OUT/"protocol.sha256").read_text().strip())
    for d in [F,P]:
        verify_files(d)
    out=[]
    paired=[]
    for r in rows(OUT.parent/"phase3/publication_metrics.csv"):
        out.append(entry("historical",{},r["metric"],[float(r[f"s{s}"]) if r[f"s{s}"] else "" for s in SEEDS]))
    for r in rows(P2/"summary.csv"):
        out.append(entry("phase2",{k:r[k] for k in ("experiment","model","target")},r["metric"],
                         [float(r[f"s{s}"]) if r[f"s{s}"] else "" for s in SEEDS]))
    historic=Path("results_publication/v1")
    for path in sorted(historic.glob("summary-20261229T063633Z-6fe46e5c/*.csv")):
        for r in rows(path):
            out.append(entry("development_"+path.stem,{k:r[k] for k in ("tier","target","method","contrast")},
                             r["metric"],[float(r[f"s{s}"]) if r[f"s{s}"] else "" for s in SEEDS]))
    for path in sorted(historic.glob("diagnosis-20261229T063846Z-a659a499/*.csv")):
        data=rows(path)
        keys=" ".join(k for k in ("tier","arm","family") if k in data[0])
        for k,m,a in summarize(data,keys):
            out.append(entry("development_"+path.stem,k,m,a))
    for name,keys,ref in [
        ("selective","tier target method",J),("calibration","tier method","mc"),
        ("fixed_rank","method",J),("windows","tier w method","probability"),
        ("diagnosis","tier w arm","rules"),("binary","tier scope w arm","mc_gate"),
        ("families","tier family w arm","rules"),("gradients","model tier layer task other",None),
        ("embedding","model label tier",None)]:
        data=rows((P if name in ("gradients","embedding") else F)/(name+".csv"))
        results=list(summarize(data,keys))
        ix={(tuple(k.values()),m):a for k,m,a in results}
        for k,m,a in results:
            out.append(entry(name,k,m,a))
            if ref and list(k.values())[-1]!=ref:
                b=ix.get(((*list(k.values())[:-1],ref),m))
                if b is None:
                    continue
                delta=[v-u if u!="" and v!="" else "" for v,u in zip(a,b)]
                r=entry(name,{**k,"minus":ref},m,delta)
                if r["n_seeds"]==3:
                    width=4.30265273*r["sd"]/np.sqrt(3)
                    paired.append(dict(**r,t95_low=r["mean"]-width,t95_high=r["mean"]+width))
    for r in rows(P/"signal.csv"):
        for m in ("w1","ks","js_bits"):
            out.append(dict(source="matched",condition=" ".join(r[k] for k in ["label","tier","feature"]),
                metric=m,s2026="",s2027="",s2028="",n_seeds=0,mean=float(r[m]),sd=""))
    lat=list(OUT.glob("latency-*/latency.csv"))
    if lat:
        verify_files(lat[-1].parent)
        for r in rows(lat[-1]):
            for m in ("median_ms","p95_ms","windows_s","peak_mib"):
                out.append(entry("cpu",dict(path=r["path"],w=r["w"]),m,[float(r[m]),"",""]))
    control=OUT/"timing_control"
    if control.exists():
        verify_files(control)
        for r in rows(control/"latency.csv"):
            for m in ("median_ms","p95_ms","windows_s","peak_mib"):
                out.append(entry("timing_control",dict(path=r["path"],w=r["w"]),m,[float(r[m]),"",""]))
    table(OUT/"paired.csv",paired)
    table(OUT/"master_results_table.csv",out)
    md(OUT/"master_results_table.md","Historical publication units and validation v1 rates (fractions), counts and native distances. SD across available checkpoints. Blank means unavailable.",out)

if __name__=="__main__":
    build()
    baseline()
