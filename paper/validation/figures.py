"""Publication figures and compact tables. Reads only archived outputs."""
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .tables import F,P,OUT,SEEDS,J,rows,subset,md,table

DEST=OUT/"figures"
LABEL={"det":"MSP","det_T":"Scaled MSP","mc":"MC","mc_det_T":"MC / det T",
       "mc_mix_T":"MC / mix T",J:"Joint","joint_mc_mix_T":"Joint / mix T",
       "negative_entropy":"Neg. entropy","negative_energy":"Neg. energy"}

def panel(n=1):
    f,axes=plt.subplots(1,n,figsize=(4.35*n,3.25),layout="constrained",squeeze=False)
    for ax in axes[0]:
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    return axes[0]

def save(name):
    for ext in ["pdf","png"]:
        plt.savefig(DEST/f"{name}.{ext}",dpi=300)
    plt.close()

def summary():
    index=defaultdict(dict)
    for r in rows(OUT/"master_results_table.csv"):
        index[r["source"],r["condition"]][r["metric"]]=float(r["mean"])
    return index

def plots():
    DEST.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":9,"legend.fontsize":8,"axes.spines.top":False,"axes.spines.right":False})
    a=summary()
    data=rows(F/"curves.csv")
    bins=rows(F/"bins.csv")
    ax,cal=panel(2)
    cal.plot([0,1],[0,1],"k:",lw=1)
    for i,m in enumerate(["det","det_T","mc",J,"mc_det_T","mc_mix_T"]):
        color=f"C{i}"
        if m!=J:
            pts=[]
            for b in range(15):
                z=[r for r in subset(bins,method=m,bin=b) if int(r["n"])]
                if z:
                    pts.append([np.average([float(r[k]) for r in z],weights=[int(r["n"]) for r in z])
                                for k in ["confidence","accuracy"]])
            cal.plot(*zip(*pts),label=LABEL[m],color=color,marker=".",lw=1)
        x=np.linspace(.01,1,300)
        y=[]
        for seed in SEEDS:
            z=subset(data,method=m,seed=seed)
            y.append(np.interp(x,[float(r["coverage"]) for r in z],[float(r["risk"]) for r in z]))
        avg=np.mean(y,axis=0)
        ax.plot(x,avg,label=LABEL[m],color=color,ls=["-",":","--","-.","-",":"][i])
        if m in ("det",J):
            sd=np.std(y,axis=0,ddof=1)
            ax.fill_between(x,avg-sd,avg+sd,color=color,alpha=.14)
    ax.set(xlabel="Normal coverage",ylabel="Accepted error rate",ylim=(0,.5))
    cal.set(xlabel="Mean confidence",ylabel="Observed accuracy")
    for x in (ax,cal):
        x.legend(frameon=False)
    save("risk_reliability")
    axes=panel(2)
    for ax,metric in zip(axes,["accuracy_all","ece"]):
        for m,label in zip(["probability","mean_logits","joint_mc"],["Mean probability","Mean logits","MC joint"]):
            w=[1,2,4,8,16]
            ax.plot(range(5),[a["windows",f"tier=all w={k} method={m}"][metric] for k in w],".-",label=label)
            ax.set(xticks=range(5),xticklabels=w,xlabel="Consecutive windows",ylabel="Accuracy" if metric=="accuracy_all" else "ECE")
        ax.legend(frameon=False)
    save("continuous")
    ax,=panel()
    for m in ("PPM4","DCSK","4FSK","multitone"):
        x=list(range(-20,20,2))
        ax.plot(x,[a["families",f"tier={k} family={m} w=1 arm=rules"]["accepted"] for k in x],".-",label=m)
    ax.set(xlabel="SNR (dB)",ylabel="False acceptance rate",ylim=(-.03,1.03))
    ax.legend(frameon=False)
    save("unfamiliar")
    axes=panel(3)
    pca=rows(P/"pca.csv")
    for ax,m in zip(axes,["sim_snr","radio_snr","mixed"]):
        for src in ["sim","radio"]:
            z=subset(pca,model=m,seed=2026,src=src)
            ax.scatter(*[[float(r[k]) for r in z] for k in ["pc1","pc2"]],s=4,alpha=.28,label=src,rasterized=True)
        ax.set(title=m,xlabel="PC1",ylabel="PC2")
        ax.legend()
    save("domain")
    ax,=panel()
    for arm in ["det_gate","mc_gate","rules","rules_refit","mc_refit"]:
        x,y=zip(*[(a["diagnosis",f"tier=all w={w} arm={arm}"]["healthy_fpr"],
                   a["diagnosis",f"tier=all w={w} arm={arm}"]["fault_accepted"]/1080) for w in [1,16]])
        ax.plot(x,y,"o-",label=arm)
        ax.scatter(x[1],y[1],marker="s",color="black",s=8)
    ax.set(xlabel="Healthy false alarm rate",ylabel="Fault acceptance rate",title="Circles at W=1, black centers at W=16")
    ax.legend(frameon=False,ncol=2,loc="upper right")
    ax.set_ylim(.055,.14)
    save("diagnostic")
    lat=rows(next(OUT.glob("latency-*/latency.csv")))
    ax,=panel()
    for path in ["score_det","score_mc20","complete_analysis","loopback_http"]:
        z=subset(lat,path=path)
        ax.plot(*[[float(r[k]) for r in z] for k in ["w","median_ms"]],".-",label=path)
    ax.set(xscale="log",xlabel="Windows per call",ylabel="Median CPU wall time (ms)")
    ax.legend(frameon=False)
    save("latency")
    result=[]
    for m,name in LABEL.items():
        points=[a["selective",f"tier=all target={t} method={m}"] for t in (.85,.9,.95)]
        d=points[1]
        result.append(dict(method=name,passes=1 if m in ("det","det_T","negative_energy") else 20,
            accuracy=d["accuracy_all"],aurc=d["aurc"],wrong=d["incorrect_rate"],
            **{f"{k}_{t}":p.get(k) for t,p in zip([85,90,95],points) for k in ["coverage","accuracy"]},
            at45=a["fixed_rank",f"method={m}"]["accuracy"]))
    table(OUT/"confidence.csv",result)
    md(OUT/"confidence.md","First-window means. Target suffixes denote calibration constraints. Wrong is per normal at the 90% target.",result)

if __name__=="__main__":
    plots()
