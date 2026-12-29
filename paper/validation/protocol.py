"""Exclusive two-partition validation. Fit and seal before accessing confirmation data."""
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import json
import platform
import subprocess
import sys

import numpy as np
import scipy
import torch
from calibration import _dropout_only
from checks import normalize
from model import load_model_checkpoint
from paper.protocol import digest,save
from paper.verify import require,read
from research.integrity import P2,P3
from research.selective import choose,ranking,mixture_temperature,distributions
from research.v2.study import f1_cut,AUDIT
from .records import generate,validate,FAMILIES,simulator,historical

OUT=Path("results_paper/validation_v1")
C=OUT/"calibration_3026"
F=OUT/"confirmation_4026"
MAN=OUT/"protocol_manifest.json"
SEEDS=(2026,2027,2028)
WIDTHS=[1,2,4,8,16]


def design(seed):
    require(seed in (3026,4026),"Unregistered split")
    return dict(seed=seed, snrs=list(range(-20,20,2)),channels=simulator.CHANNELS,
                windows=WIDTHS,normal_reps=3 if seed==3026 else 5,
                fault_reps=2 if seed==3026 else 3,modulations=simulator.MODULATIONS,
                families=FAMILIES[:6] if seed==3026 else FAMILIES, cfo_max=.01,
                samples=2048,window_size=128,min_power_exclusive=1e-6)


def now():
    return datetime.now(timezone.utc).isoformat()


def metadata():
    git=subprocess.check_output(["git","-c",f"safe.directory={Path.cwd().as_posix()}",
                                "rev-parse","HEAD"],text=True).strip()
    return dict(git=git,platform=platform.platform(),python=sys.version,numpy=np.__version__,
                torch=str(torch.__version__),scipy=scipy.__version__,threads=torch.get_num_threads(),
                device="cpu",utc=now(),training=False)


def code():
    paths=[Path("paper/validation")/p for p in ("protocol.py","records.py","outcomes.py","PROTOCOL.md")]
    paths += [Path(d) for d in ("simulator.py","model.py","checks.py","rules.py","api/inference.py",
             "calibration.py","anomaly_metrics.py","research/selective.py","research/diagnosis.py",
             "research/v2/records.py","research/v2/study.py","research/v2/measure.py","paper/protocol.py")]
    return {p.as_posix():digest(p) for p in paths}


def sources():
    result=[]
    for s,src in zip(SEEDS,read(P2/"selected.json")["all"],strict=True):
        cfg=read(P3/f"s{s}"/"calibration_config.json")
        dsp=read(P3/f"s{s}"/"check_thresholds.json")
        frozen=read(P2/src/"frozen.json")
        require(cfg["source"]==src and cfg["seed"]==s and not cfg["smoke"] and
                cfg["archive_sha256"]==dsp["archive_sha256"] and cfg["passes"]==20 and
                cfg["binary_anom_threshold"]==frozen["threshold"] and
                cfg["checkpoint_sha256"]==digest(P2/src/"best_model.pt")==frozen["sha256"],"Source drift")
        result.append(dict(cfg=cfg,dsp=dsp["thresholds"],epoch=frozen["epoch"],dsp_percentile=dsp["percentile"]))
    return result


@torch.inference_mode()
def predict(model, frames, cfg):
    # One shared encoder pass. Identity dropout gives deterministic logits for all heads.
    parts=defaultdict(list)
    model.eval()
    with _dropout_only(model,torch.device("cpu"),cfg["seed"]):
        for x in torch.from_numpy(normalize(frames.reshape(-1,2,128))).split(cfg["batch_size"]):
            emb,sp=model.encode(x)
            model.shared[2].eval()
            det=model.heads(emb,sp)
            model.shared[2].train()
            draws=[model.heads(emb,sp) for _ in range(cfg["passes"])]
            def stack(key):
                return torch.stack([d[key] for d in draws],1)
            row=dict(logits=det["mod_logits"],binary=det["anomaly_logit"].sigmoid().flatten(),
                     type_probs_det=det["type_logits"].softmax(1),type=det["type_logits"].argmax(1)+1,draws=stack("mod_logits"),
                     snr_db=stack("snr_pred").squeeze(-1)*20,
                     anomaly=stack("anomaly_logit").sigmoid().mean(1).flatten(),
                     type_probs=stack("type_logits").softmax(-1).mean(1))
            for k,v in row.items():
                parts[k].append(v)
    return {k:torch.cat(v).numpy() for k,v in parts.items()}


def first(raw):
    return {k:v[::16] for k,v in raw.items()}


def generate_partition(folder,seed,seen,previous):
    data=generate(design(seed),seed)
    sha=validate(data,seed,previous,seen)
    data["X"]=normalize(data["X"].reshape(-1,2,128)).reshape(data["X"].shape)
    np.savez_compressed(folder/"recordings.npz",**data)
    save(folder/"partition.json",dict(design=design(seed),normalized_sha256=sha,
        archive=digest(folder/"recordings.npz"),n=len(data["group"]),duplicates=0,overlap=0))
    return data


def fit(data,raw,cfg):
    samples=first(raw)
    mask=data["family"]==0
    normals={k:v[mask] for k,v in samples.items()}
    y=data["mod"][mask]
    t=mixture_temperature(normals["draws"],y,cfg["T_star"])
    p,scores=distributions(normals,cfg["T_star"],t,cfg["alpha_s"])
    cuts={}
    for name,(key,score) in scores.items():
        curve=ranking(score,p[key].argmax(1)==y)
        cuts[name]={str(a):choose(curve,a) for a in (.85,.9,.95)}
    return dict(seed=cfg["seed"],alpha_s=cfg["alpha_s"],deterministic_T=cfg["T_star"],mixture_T=t,
                cutoffs=cuts)


def calibrate():
    C.mkdir(exist_ok=False,parents=True)
    refs=sources()
    save(C/"started.json",dict(meta=metadata(),design=design(3026),refs=refs,
                               source={str(p):digest(p) for p in Path("paper/validation").glob("*.py")}))
    data=generate_partition(C,3026,set(),set())
    for ref in refs:
        cfg=ref["cfg"]
        model,_=load_model_checkpoint(P2/cfg["source"]/"best_model.pt")
        raw=predict(model,data["X"],cfg)
        np.savez(C/f"s{cfg['seed']}.npz",**raw)
        ref["fit"]=fit(data,raw,cfg)
        ref["mc_cut"]=f1_cut(data["family"]>0,first(raw)["anomaly"])
        print("Fitted",cfg["seed"],flush=True)
    save(C/"fit.json",refs)
    save(C/"complete.json",{p.name:digest(p) for p in C.iterdir()})


def freeze():
    from .outcomes import process
    require(not MAN.exists() and not F.exists(),"Study already frozen")
    refs=read(C/"fit.json")
    stamp=read(C/"complete.json")
    for name,h in stamp.items():
        require(digest(C/name)==h,"Calibration drift")
    for spec,ref in zip(refs,sources(),strict=True):
        require(all(spec[k]==v for k,v in ref.items()),"Source mismatch")
    with np.load(C/"recordings.npz") as d:
        data=dict(d)
    # Exercise all reports on calibration rows before sealing.
    process(data,refs,C,True)
    manifest=dict(id="validation_v1",meta=metadata(),development="historical, v1 and v2",
        calibration=design(3026),confirmation=design(4026),specs=refs,calibration_files=stamp,
        domain="Physical-Layer Wireless Signal Diagnosis & Uncertainty-Aware Automatic Modulation Classification",
        protocol=Path("paper/validation/PROTOCOL.md").read_text(encoding="utf8"),
        source=code(),archives=read(AUDIT)["inputs"]["archives"])
    save(MAN,manifest)
    sha=digest(MAN)
    (OUT/"protocol.sha256").write_text(sha+"\n")
    print(sha)


def guard(path,sha):
    require(digest(path)==sha,"Manifest digest mismatch")
    m=read(path)
    require(m["source"]==code() and m["calibration"]==design(3026) and
            m["confirmation"]==design(4026),"Configuration drift")
    for name,h in m["calibration_files"].items():
        require(digest(C/name)==h,"Calibration drift")
    require(read(C/"fit.json")==[{k:v for k,v in spec.items() if k!="windows"} for spec in m["specs"]],"Policy drift")
    for ref,spec in zip(sources(),m["specs"],strict=True):
        require(all(spec[k]==v for k,v in ref.items()),"Checkpoint drift")
    return m


def confirm(sha):
    from .outcomes import process
    m=guard(MAN,sha)
    require(sha==(OUT/"protocol.sha256").read_text().strip(),"Wrong claim")
    F.mkdir(exist_ok=False)
    save(F/"claim.json",dict(sha256=sha,meta=metadata()))
    seen=historical(m["archives"])
    previous=set()
    with np.load(C/"recordings.npz") as d:
        validate(d,3026,previous,seen)
    data=generate_partition(F,4026,seen,previous)
    del seen
    for spec in m["specs"]:
        cfg=spec["cfg"]
        model,_=load_model_checkpoint(P2/cfg["source"]/"best_model.pt")
        raw=predict(model,data["X"],cfg)
        np.savez(F/f"s{cfg['seed']}.npz",**raw)
        del raw
        print("Scored",cfg["seed"],flush=True)
    process(data,m["specs"],F,False)
    save(F/"complete.json",{p.name:digest(p) for p in F.iterdir()})


if __name__=="__main__":
    torch.set_num_threads(3)
    if sys.argv[1:]==["calibrate"]:
        calibrate()
    elif sys.argv[1:]==["freeze"]:
        freeze()
    elif len(sys.argv)==3 and sys.argv[1]=="confirm":
        confirm(sys.argv[2])
    else:
        raise SystemExit("calibrate | freeze | confirm SHA256")
