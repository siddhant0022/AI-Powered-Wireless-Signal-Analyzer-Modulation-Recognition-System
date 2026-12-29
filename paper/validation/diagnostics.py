"""Training split only. No optimizer, validation or confirmation data."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.distance import jensenshannon,cdist,pdist
from scipy.stats import ks_2samp,wasserstein_distance

from train import _anomaly_losses
from model import load_model_checkpoint
from paper.protocol import digest,read_split,save
from paper.verify import require,read
from paper.calibrate import table
from research.v2.probes import features,matched,embed
from research.v2.measure import strata
from .protocol import metadata,OUT,AUDIT,P2,simulator


def grads(model,data,ix,pos):
    def t(key):
        return torch.as_tensor(data[key][ix])
    flag=t("anomaly").float()
    mod=t("mod").long()
    scaled=t("snr").float()/20
    output=model(t("X"))
    if model.use_anomaly:
        losses=_anomaly_losses(output,mod,scaled,flag,t("anomaly_type").long(),torch.tensor(pos),
                              lambda_snr=.5,lambda_anom=1.)
        losses.pop("total")
        losses["snr"]=losses["snr"]*.5
    else:
        logits,s=output
        keep=flag==0
        losses={"mod":torch.nn.functional.cross_entropy(logits[keep],mod[keep]),
                "snr":torch.nn.functional.smooth_l1_loss(s.flatten()[keep],scaled[keep])}
    blocks={"stem":model.features[:3],"block1":model.features[3:5],
            "block2":model.features[5:10],"block3":model.features[10:],"shared.0":model.shared[0]}
    layers={k:list(m.parameters()) for k,m in blocks.items()}
    params=sum(layers.values(),[])
    vectors={k:{} for k in blocks}
    for name,loss in losses.items():
        values=iter(torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True))
        for block,weights in layers.items():
            parts=[]
            for w in weights:
                g=next(values)
                parts.append((torch.zeros_like(w) if g is None else g).flatten())
            vectors[block][name]=torch.cat(parts)
    total=sum(float(v.detach()) for v in losses.values())
    for block,vs in vectors.items():
        for task,v in vs.items():
            value=float(losses[task].detach())
            yield dict(layer=block,task=task,other="",norm=float(v.norm()),cos=None,negative=None,
                       loss=value,share=value/total)
        for a,b in combinations(vs,2):
            x,y=vs[a],vs[b]
            cosine=float(torch.cosine_similarity(x,y,0)) if x.norm()*y.norm()>0 else None
            yield dict(layer=block,task=a,other=b,norm=None,cos=cosine,
                       negative=int(cosine<0) if cosine is not None else None,loss=None,share=None)


def distance(x,y):
    u,v=x.ravel(),y.ravel()
    edges=np.histogram_bin_edges(np.concatenate([u,v]),bins=48)
    counts=[np.histogram(z,edges)[0] for z in (u,v)]
    return dict(sim_mean=u.mean(),rml_mean=v.mean(),sim_p90=np.percentile(u,90),rml_p90=np.percentile(v,90),
                w1=wasserstein_distance(u,v),ks=ks_2samp(u,v,method="asymp").statistic,
                js_bits=jensenshannon(*counts,base=2)**2)


def mmd(x,y,bw):
    def kernel(a,b):
        return np.exp(-cdist(a,b,"sqeuclidean")/(2*bw*bw)).mean()
    return kernel(x,x)+kernel(y,y)-2*kernel(x,y)


def pca(x):
    z=x-x.mean(0)
    eig,v=np.linalg.eigh(z.T@z)
    return z@v[:,-2:][:,::-1],eig[::-1][:2]/eig.sum()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rng",type=int,default=78514)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--batches",type=int,default=6)
    p.add_argument("--per-cell",type=int,default=8)
    p.add_argument("--threads",type=int,default=1)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    rng=np.random.default_rng(args.rng)
    folder=OUT/"probes"
    folder.mkdir(exist_ok=False)
    sources=read(P2/"selected.json")
    arms=["all","grad_only","sim_snr","radio_snr","mixed"]
    weights={a:digest(P2/a/"best_model.pt") for k in arms for a in sources[k]}
    for a,h in weights.items():
        require(read(P2/a/"frozen.json")["sha256"]==h,"Weights changed")
    archives=read(AUDIT)["inputs"]["archives"]
    save(folder/"manifest.json",dict(meta=metadata(),args=vars(args),weights=weights,
        archives=archives,code=digest(Path(__file__)),helper=digest(Path("research/v2/probes.py"))))
    frames=[]
    for name in ("simulated","radioml"):
        require(digest(Path(archives[name]["file"]))==archives[name]["sha256"],"Data drift")
        data=read_split(Path("data"),name,"train")
        ids=matched(data,args.per_cell,rng)
        frames.append(data["X"][ids])
        np.savez(folder/f"{name}.npz",indices=ids)
        if name=="simulated":
            sim=data
            label,db=sim["mod"][ids],sim["snr"][ids]
    ratios=dict(normal=int((sim["anomaly"]==0).sum()),fault=int(sim["anomaly"].sum()),
        types=np.bincount(sim["anomaly_type"]).tolist(),
        classes=np.bincount(sim["mod"][sim["anomaly"]==0]).tolist(),
        radio_classes=np.bincount(data["mod"]).tolist(),radio=len(data["X"]))
    save(folder/"counts.json",ratios)
    batches=[]
    for tier,mask in strata(sim["snr"]).items():
        if tier not in ("all","low","medium","high"):
            continue
        for j,ix in enumerate(rng.choice(np.flatnonzero(mask),(args.batches,args.batch),replace=False)):
            batches.append((tier,j,ix))
    np.savez(folder/"batch_ids.npz",indices=np.stack([ix for _,_,ix in batches]))
    out=[]
    for arm in arms[:3]:
        for path in sources[arm]:
            net,_=load_model_checkpoint(P2/path/"best_model.pt")
            net.eval()
            for tier,j,ix in batches:
                n=int(sim["anomaly"][ix].sum())
                for row in grads(net,sim,ix,ratios["normal"]/ratios["fault"]):
                    out.append(dict(model=arm,seed=read(P2/path/"config.yaml")["seed"],
                                    tier=tier,batch=j,normal=len(ix)-n,faults=n,**row))
            print(path,flush=True)
    table(folder/"gradients.csv",out)
    x,y=frames
    (f,a),(g,b)=features(x),features(y)
    masks=[(simulator.MODULATIONS[c] if c>=0 else "all",tier,mask&((label==c)|(c<0)))
           for c in [-1,*range(11)] for tier,mask in strata(db).items() if tier in ("all","low","medium","high")]
    out=[]
    for name,tier,ix in masks:
        for key in f:
            out.append(dict(label=name,tier=tier,n=ix.sum(),feature=key,**distance(f[key][ix],g[key][ix])))
        out.append(dict(label=name,tier=tier,n=ix.sum(),feature="mean_psd",sim_mean=None,rml_mean=None,
            sim_p90=None,rml_p90=None,w1=wasserstein_distance(np.arange(128)/128,np.arange(128)/128,
            a[ix].mean(0),b[ix].mean(0)),ks=np.max(abs(np.cumsum(a[ix].mean(0)-b[ix].mean(0)))),
            js_bits=jensenshannon(a[ix].mean(0),b[ix].mean(0),base=2)**2))
    table(folder/"signal.csv",out)
    out,points=[],[]
    for arm in arms[2:]:
        for path in sources[arm]:
            net,_=load_model_checkpoint(P2/path/"best_model.pt")
            net.eval()
            z=embed(net,np.concatenate(frames)).astype(float)
            seed=read(P2/path/"config.yaml")["seed"]
            proj,ev=pca(z)
            bw=np.median(pdist(z[::7]))
            u,v=np.split(z,2)
            for c,tier,ix in masks:
                X,Y=u[ix],v[ix]
                shift=np.linalg.norm(X.mean(0)-Y.mean(0))
                rms=np.sqrt((X.var(0).sum()+Y.var(0).sum())/2)
                out.append(dict(model=arm,seed=seed,label=c,tier=tier,n=len(X),centroid=shift,
                    standardized=shift/rms,bw=bw,mmd2=mmd(X,Y,bw),sim_half_mmd2=mmd(X[::2],X[1::2],bw),
                    pc1=ev[0],pc2=ev[1]))
            for j,(q,r) in enumerate(proj):
                points.append(dict(model=arm,seed=seed,src="sim" if j<len(x) else "radio",
                                   label=label[j%len(x)],db=db[j%len(x)],pc1=q,pc2=r))
            print(path,flush=True)
    table(folder/"embedding.csv",out)
    table(folder/"pca.csv",points)
    save(folder/"complete.json",{p.name:digest(p) for p in folder.iterdir()})


if __name__=="__main__":
    main()
