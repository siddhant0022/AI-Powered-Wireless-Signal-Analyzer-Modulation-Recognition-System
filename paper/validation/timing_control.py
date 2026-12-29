"""Timing only. Private application clone and synthetic noise. No production policy changes."""
from types import FunctionType, MethodType
from copy import copy
from time import perf_counter_ns
import io
import numpy as np
import torch
from fastapi import FastAPI
from scipy.special import entr
from api.main import analyze,analyzer
from api.inference import Analyzer
from calibration import unpack_model_output,predict_frames
from .latency import local_server,statistics,peak_mb
from .tables import OUT,MAN,read,table,digest
from paper.protocol import save
from pathlib import Path

@torch.inference_mode()
def deterministic(model,x,cfg):
    z,s,b,t=unpack_model_output(model(torch.from_numpy(x)))
    return dict(probabilities=z.double().softmax(1).numpy(),snr_mean_db=s.flatten().numpy()*20,
        snr_std_db=np.zeros(len(x)),anomaly_probability=b.sigmoid().flatten().numpy(),
        type_probabilities=t.softmax(1).numpy())

def clone(fn,**overrides):
    x=FunctionType(fn.__code__,dict(fn.__globals__,**overrides),fn.__name__,fn.__defaults__)
    x.__annotations__=fn.__annotations__
    return x

def main():
    torch.set_num_threads(3)
    cfg=read(MAN)["specs"][0]
    mc=analyzer()
    assert mc.seed==2026 and mc.device=="cpu"
    det=copy(mc)
    det.analyze=MethodType(clone(Analyzer.analyze,predict_frames=deterministic),det)
    app=FastAPI()
    app.post("/det")(clone(analyze,analyzer=lambda:det))
    app.post("/mc")(clone(analyze,analyzer=lambda:mc))
    from contextlib import contextmanager
    server=contextmanager(clone(local_server.__wrapped__,app=app))
    rng=np.random.default_rng(61153)
    dest=OUT/"timing_control"
    dest.mkdir()
    result=[]
    samples=[]
    def record(w,methods):
        times={m:[] for m in methods}
        for i in range(-8,50):
            for m in rng.permutation(list(methods)):
                t=perf_counter_ns()
                methods[m]()
                if i>=0:
                    ms=(perf_counter_ns()-t)/1e6
                    times[m].append(ms)
                    samples.append(dict(path=m,w=w,i=i,ms=ms))
        for m,y in times.items():
            result.append(dict(path=m,w=w,**statistics(y,w),peak_mib=peak_mb()))
    @torch.inference_mode()
    def score(name):
        if name in ("det","det_T","negative_energy"):
            z=mc.model(torch.from_numpy(x))["mod_logits"].double()
            if name=="negative_energy":
                return z.logsumexp(1)
            return (z/(mc.cfg["T_star"] if name=="det_T" else 1)).softmax(1).amax(1)
        t=cfg["fit"]["mixture_T"] if "mix" in name else mc.cfg["T_star"] if "det" in name else 1.
        p=predict_frames(mc.model,x,dict(mc.cfg,T_star=t))
        if name=="negative_entropy":
            return -entr(p["probabilities"]).sum(1)
        return p["confidence"] if "joint" in name else p["probabilities"].max(1)
    x=rng.standard_normal((1,2,128),dtype="f")
    record(1,{m:lambda m=m:score(m) for m in cfg["fit"]["cutoffs"]})
    with server() as client:
        for w in [1,16,100]:
            x=rng.standard_normal((w,2,128),dtype="f")
            buf=io.BytesIO()
            np.save(buf,x)
            content=buf.getvalue()
            def upload(path):
                r=client.post(path,files={"file":("sample.npy",content)})
                r.raise_for_status()
            record(w,dict(analysis_det=lambda:det.analyze(x,mc_passes=1),analysis_mc=lambda:mc.analyze(x),
                          http_det=lambda:upload("/det"),http_mc=lambda:upload("/mc")))
    table(dest/"latency.csv",result)
    table(dest/"samples.csv",samples)
    save(dest/"manifest.json",dict(seed=61153,warm=8,repeats=50,threads=3,
        code=digest(Path(__file__)),model=digest(Path(mc.path)),order="random permutation per block",
        note="Private timing clone. HTTP default argument 20 ignored by deterministic predictor. No decisions retained."))
    save(dest/"complete.json",{p.name:digest(p) for p in dest.iterdir()})

if __name__=="__main__":
    main()
