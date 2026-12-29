"""Exploratory training-only probes. Eval mode, no optimizer, fixed shared weights."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
import torch

from model import load_model_checkpoint
from train import _anomaly_losses
from paper.calibrate import table
from paper.protocol import digest, read_split, save
from paper.verify import read, require
from research.integrity import begin
from .study import ROOT, AUDIT, P2
from .records import simulator


def gradients(model, data, batch, weight):
    def get(key):
        return torch.tensor(data[key][batch])
    y, a, k = get("mod").long(), get("anomaly").float(), get("anomaly_type").long()
    losses = _anomaly_losses(model(get("X")), y, get("snr").float()/20, a, k,
                             torch.tensor(weight,dtype=torch.float32),lambda_snr=.5, lambda_anom=1.)
    layers = list(model.features.parameters()) + list(model.shared.parameters())
    split = len(layers)-2
    result, vectors = {}, {}
    for key, coef in dict(mod=1.,snr=.5,anomaly=1.,type=1.).items():
        loss = coef*losses[key]
        result[key+"_loss"] = float(loss.detach())
        grads = torch.autograd.grad(loss,layers,retain_graph=True)
        vectors[key] = [torch.cat([g.flatten() for g in part])
                        for part in (grads[:split],grads[split:])]
    for i,layer in enumerate(("encoder","dense")):
        for key,v in vectors.items():
            result[layer+"_"+key] = float(v[i].norm())
        for left,right in combinations(vectors,2):
            x,z = vectors[left][i],vectors[right][i]
            result[f"{layer}_{left}_{right}"] = float(torch.cosine_similarity(x,z,0)) if x.norm()*z.norm()>0 else None
    return dict(normal=int((a==0).sum()),faults=int(a.sum()),**result)


def features(x):
    z=x[:,0].astype(float)+1j*x[:,1]
    mag=np.abs(z)
    phase=np.angle(z)
    inst=np.angle(z[:,1:]*z[:,:-1].conj())/(2*np.pi)
    power=np.abs(np.fft.fftshift(np.fft.fft(z),axes=-1))**2
    power/=power.sum(1,keepdims=True)
    return dict(envelope=mag,abs_i=abs(z.real),abs_q=abs(z.imag),
                phase_resultant=abs(np.exp(1j*phase).mean(1)),phase=phase,
                frequency=inst,frequency_sd=inst.std(1),bandwidth=(power*abs(np.arange(-64,64)/128)).sum(1),
                concentration=power.max(1)),power


def matched(data,count,rng):
    rows=[]
    for label in range(11):
        for db in simulator.SNR_LIST:
            eligible=np.flatnonzero((data["mod"]==label)&(data["snr"]==db)&(data["anomaly"]==0))
            rows.extend(rng.choice(eligible,count,replace=False))
    return np.array(rows)


@torch.inference_mode()
def embed(model,x):
    return torch.cat([model.encode(b)[0] for b in torch.from_numpy(x).split(128)]).numpy()


def separation(x,y):
    scale=np.sqrt((x.var(0).sum()+y.var(0).sum())/2)
    return float(np.linalg.norm(x.mean(0)-y.mean(0))/max(scale,1e-12))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=68015)
    p.add_argument("--batches",type=int,default=12)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--per-cell",type=int,default=12)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,default=ROOT)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    rng=np.random.default_rng(args.seed)
    files=read(AUDIT)["inputs"]["archives"]
    choices=read(P2/"selected.json")
    weights={item:digest(P2/item/"best_model.pt") for key in ("all","mixed") for item in choices[key]}
    for k,h in weights.items():
        require(h==read(P2/k/"frozen.json")["sha256"],"Changed weights")
    folder=begin("training_probes",args,dict(data=files,checkpoints=weights,code=digest(Path(__file__))))
    records=[]
    for name in ("simulated","radioml"):
        require(digest(Path(files[name]["file"]))==files[name]["sha256"],"Data changed")
        data=read_split(Path("data"),name,"train")
        ids=matched(data,args.per_cell,rng)
        records.append(data["X"][ids])
        np.savez(folder/f"{name}.npz",indices=ids)
        if name=="simulated":
            sim=data
            label,db=data["mod"][ids],data["snr"][ids]
    batches=[]
    for tier,mask in [("all",sim["snr"]<100),("low",sim["snr"]<0),("medium",(sim["snr"]>=0)&(sim["snr"]<10)),
                      ("high",sim["snr"]>=10)]:
        groups=rng.choice(np.flatnonzero(mask),(args.batches,args.batch),replace=False)
        for j,idx in enumerate(groups):
            batches.append((tier,j,idx))
    np.savez(folder/"batches.npz",rows=np.stack([x for _,_,x in batches]))
    weight=float((sim["anomaly"]==0).sum()/sim["anomaly"].sum())
    rows=[]
    for source in choices["all"]:
        model,_=load_model_checkpoint(P2/source/"best_model.pt")
        model.eval()
        for tier,j,idx in batches:
            rows.append(dict(seed=read(P2/source/"config.yaml")["seed"],tier=tier,batch=j,
                             **gradients(model,sim,idx,weight)))
        print(source,flush=True)
    table(folder/"gradients.csv",rows)
    a,b=records
    (f,g),(h,i)=features(a),features(b)
    embeddings={}
    for source in choices["mixed"]:
        model,_=load_model_checkpoint(P2/source/"best_model.pt")
        model.eval()
        embeddings[read(P2/source/"config.yaml")["seed"]]=(embed(model,a),embed(model,b))
    out=[]
    for c in [-1,*range(11)]:
        for level in [None,*simulator.SNR_LIST]:
            ix=((label==c)|(c==-1))&((db==level)|(level is None))
            row=dict(label=simulator.MODULATIONS[c] if c>=0 else "all",snr="all" if level is None else level,
                     n=int(ix.sum()),js_spectrum=jensenshannon(g[ix].mean(0),i[ix].mean(0),base=2))
            for k in f:
                x,y=f[k][ix].flatten(),h[k][ix].flatten()
                row[k+"_W1"]=wasserstein_distance(x,y)
                for src,z in [("sim",x),("rml",y)]:
                    row[k+"_"+src]=z.mean()
                    for pct in (10,50,90):
                        row[f"{k}_{src}_p{pct}"]=np.percentile(z,pct)
            for seed,(x,y) in embeddings.items():
                row[f"centroid_{seed}"]=separation(x[ix],y[ix])
                row[f"split_half_{seed}"]=separation(x[ix][::2],x[ix][1::2])
                row[f"scale_ratio_{seed}"]=float(np.sqrt(x[ix].var(0).sum()/max(1e-12,y[ix].var(0).sum())))
            out.append(row)
    table(folder/"domain.csv",out)
    save(folder/"complete.json",{p.name:digest(p) for p in folder.iterdir()})


if __name__=="__main__":
    main()
