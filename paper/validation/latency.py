"""Isolated CPU measurement. Use an idle machine for the full run."""
import argparse
from contextlib import contextmanager
import io
from pathlib import Path
import socket
from threading import Thread
import time

import httpx
import numpy as np
import torch
import uvicorn

from api.main import app, analyzer
from paper.calibrate import table
from paper.protocol import digest,save
from paper.verify import require
from research.integrity import begin
from rules import decide
from .protocol import OUT as ROOT


def hardware():
    import sys
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k,"ProcessorNameString")[0].strip()
    import platform
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":",1)[1].strip()
    return platform.processor()


def peak_mb():
    import sys
    if sys.platform=="win32":
        import ctypes as c
        class Counters(c.Structure):
            _fields_=[("cb",c.c_uint32),("faults",c.c_uint32),("peak",c.c_size_t),
                      ("other",c.c_size_t*7)]
        info=Counters()
        handle=c.c_void_p(-1)
        if not c.windll.psapi.GetProcessMemoryInfo(handle,c.byref(info),c.sizeof(info)):
            raise OSError("GetProcessMemoryInfo")
        return info.peak/2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)


@contextmanager
def local_server():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
        server=uvicorn.Server(uvicorn.Config(app,log_level="error",access_log=False))
        worker=Thread(target=server.run,kwargs=dict(sockets=[sock]),daemon=True)
        worker.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.05)
            require(server.started,"Could not start loopback benchmark")
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",trust_env=False,timeout=30) as client:
                yield client
        finally:
            server.should_exit=True
            worker.join(10)


def statistics(times,w):
    ms=np.asarray(times)
    return dict(n=len(ms),median_ms=np.median(ms),p95_ms=np.percentile(ms,95),
                p99_ms=np.percentile(ms,99) if len(ms)>=200 else None,
                max_ms=ms.max(),requests_s=1000/ms.mean(),windows_s=w*1000/ms.mean())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--warm",type=int,default=10)
    p.add_argument("--repeats",type=int,default=50)
    p.add_argument("--sizes",type=int,nargs="+",default=[1,2,4,8,10,16,100])
    p.add_argument("--seed",type=int,default=61153)
    args=p.parse_args()
    torch.manual_seed(args.seed)
    runtime=analyzer()
    require(runtime.device=="cpu" and runtime.seed==2026 and runtime.epochs==60,"Expected production CPU")
    torch.set_num_threads(args.threads)
    model=runtime.model
    path=Path(runtime.path)
    folder=begin("latency",args,dict(code=digest(Path(__file__)),cpu=hardware(),cfg=runtime.cfg,
            parameters=sum(v.numel() for v in model.parameters()),weight_bytes=path.stat().st_size,
            sha256=digest(path),pre_benchmark_peak_mib=peak_mb()))
    rows,raw=[],[]
    def record(name,w,fn):
        for _ in range(args.warm):
            fn()
        times=[]
        for _ in range(args.repeats):
            start=time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns()-start)/1e6)
        raw.extend(dict(path=name,w=w,index=i,ms=t) for i,t in enumerate(times))
        rows.append(dict(path=name,w=w,**statistics(times,w),peak_mib=peak_mb()))
        print(name,w,rows[-1]["median_ms"],flush=True)

    rng=np.random.default_rng(args.seed)
    frames={w:rng.standard_normal((w,2,128),dtype=np.float32) for w in args.sizes}
    with torch.inference_mode():
        record("rule_only",1,lambda:decide(modulation="QPSK",snr_db=15,confidence=.8,tau=.39))
        for w,x in frames.items():
            t=torch.from_numpy(x)
            def mc():
                emb,fft=model.encode(t)
                return [model.heads(emb,fft) for _ in range(runtime.cfg["passes"])]
            record("network_det",w,lambda:model(t))
            def confidence(det):
                from calibration import predict_frames
                if det:
                    return model(t)["mod_logits"].double().softmax(1).amax(1)
                return predict_frames(model,x,runtime.cfg)["confidence"]
            record("score_det",w,lambda:confidence(True))
            record("score_mc20",w,lambda:confidence(False))
            model.shared[2].train()
            try:
                record("network_mc20",w,mc)
            finally:
                model.eval()
            record("complete_analysis",w,lambda:runtime.analyze(x))
    with local_server() as client:
        bad=[]
        for arr in (np.zeros((2,128)),np.full((2,128),np.nan),np.ones((2,127))):
            buf=io.BytesIO()
            np.save(buf,arr)
            reply=client.post("/analyze",files={"file":("bad.npy",buf.getvalue())})
            require(reply.status_code==422 and reply.json()["rule"]==1,"Invalid input accepted")
            bad.append(dict(shape=arr.shape,status=reply.status_code,rule=reply.json()["rule"]))
        save(folder/"invalid.json",bad)
        for w,x in frames.items():
            if w not in (1,10,16,100):
                continue
            buf=io.BytesIO()
            np.save(buf,x)
            payload=buf.getvalue()
            def request():
                r=client.post("/analyze",files={"file":("capture.npy",payload)})
                r.raise_for_status()
                require(r.json()["num_windows"]==w,"Incomplete response")
            record("loopback_http",w,request)
    table(folder/"samples.csv",raw)
    table(folder/"latency.csv",rows)
    save(folder/"complete.json",{p.name:digest(p) for p in folder.iterdir()})


if __name__=="__main__":
    main()

