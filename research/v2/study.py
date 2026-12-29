"""Rehearse, freeze, then claim a single confirmation study."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import secrets
from pathlib import Path

import numpy as np
import torch

from anomaly_metrics import roc_curve_numpy
from api.inference import Analyzer
from checks import diagnostics
from model import load_model_checkpoint
from paper.protocol import digest, save
from paper.verify import read, require
from research.integrity import P2, P3, begin
from . import records, measure
from .records import FAMILIES

ROOT = Path("results_publication/v2")
VAL = Path("results_publication/v1/validation-20261229T063350Z-2a7b4ec6")
AUDIT = Path("results_publication/v1/integrity-20261229T063218Z-51b921ca/manifest.json")
PROTOCOL = Path("research/v2/PROTOCOL.md")


def f1_cut(labels,scores):
    fpr,tpr,cuts = roc_curve_numpy(labels,scores)
    n = labels.sum()
    tp,fp = np.rint(tpr*n),np.rint(fpr*(len(labels)-n))
    return float(cuts[np.argmax(2*tp/(n+tp+fp))])


def plan(args, dev):
    hashes = read(VAL/"complete.json")
    for k in ["manifest.json","validation_fit.json"]:
        require(digest(VAL/k)==hashes[k], "Calibration records changed")
    archives = read(AUDIT)["inputs"]["archives"]
    meta = read(VAL/"manifest.json")["inputs"]
    path = Path(archives["simulated"]["file"])
    require(digest(path)==meta["sha256"],"Archive mismatch")
    with np.load(path) as d:
        labels = d["anomaly"][d["split"]==1]
    specs = []
    for fit in read(VAL/"validation_fit.json"):
        seed = fit["seed"]
        cfg = read(P3/f"s{seed}"/"calibration_config.json")
        dsp = read(P3/f"s{seed}"/"check_thresholds.json")
        weights = P2/cfg["source"]/"best_model.pt"
        cache = VAL/f"validation_{seed}.npz"
        require(cfg==meta["models"][str(seed)]["calibration"] and
                digest(weights)==cfg["checkpoint_sha256"] and dsp["archive_sha256"]==meta["sha256"]
                and digest(cache)==hashes[cache.name] and len(fit["cutoffs"])==9, "Bad frozen inputs")
        with np.load(cache) as raw:
            mc_cut = f1_cut(labels,raw["anomaly"])
        specs.append(dict(fit=fit,cfg=cfg,mc_cut=mc_cut,dsp=dsp["thresholds"]))
    require([s["cfg"]["seed"] for s in specs]==[2026,2027,2028],"Missing seed")
    return dict(archives=archives, specs=specs, dev=dev, validation=hashes,
                design=dict(snrs=[-8,4,14] if dev else list(range(-20,20,2)),
                    normal_reps=1 if dev else args.normal_reps,fault_reps=1 if dev else args.fault_reps,
                    windows=[1,2,4,8,16],families=FAMILIES,modulations=records.simulator.MODULATIONS,
                    channels=records.simulator.CHANNELS, bootstrap=10 if dev else args.bootstrap,
                    bootstrap_seed=91733,development_seed=91734),
                protocol=digest(PROTOCOL), code={p.as_posix():digest(p) for p in
                [Path("research/v2")/f for f in ("study.py","records.py","measure.py","__init__.py")]})


def guard(folder, expected):
    require(digest(folder/"manifest.json")==expected,"Manifest changed")
    manifest = read(folder/"manifest.json")
    for name,sha in (manifest["source_sha256"] | manifest["inputs"]["code"]).items():
        require(digest(Path(name))==sha, f"Source drift: {name}")
    require(digest(PROTOCOL)==manifest["inputs"]["protocol"],"Protocol changed")
    return manifest


def claim(folder):
    with (folder/"started.json").open("x",encoding="utf8") as stream:
        import json
        entropy = secrets.randbits(128)
        json.dump(dict(entropy=str(entropy),utc=datetime.now(timezone.utc).isoformat(),
                       manifest=digest(folder/"manifest.json")),stream)
    return entropy


def requests(data,spec,tables):
    runtime = Analyzer(device="cpu")
    require(runtime.cfg["seed"]==spec["cfg"]["seed"] and
            digest(Path(runtime.path))==spec["cfg"]["checkpoint_sha256"] and
            runtime.thresholds==spec["dsp"] and all(runtime.cfg[k]==v for k,v in spec["cfg"].items()),
            "Production configuration changed")
    calls, rules, hit = [],[],[]
    for i,x in enumerate(data["X"][:,0]):
        r = runtime.analyze(x)
        calls.append(FAMILIES.index(r["anomaly_type"]))
        rules.append(r["rule"])
        hit.append(r["model_modulation"]==records.simulator.MODULATIONS[data["mod"][i]])
        tables["service"].append(dict(group=i,rule=r["rule"],status=r["status"],label=r["modulation"],
            anomaly=r["anomaly_type"],score=r["anomaly_prob"],confidence=r["confidence"]))
    rules = np.array(rules)
    for tier, mask in measure.strata(data["snr"]).items():
        tables["service_counts"].append(dict(tier=tier,**measure.decisions(data["family"][mask],
            np.array(hit)[mask],np.array(calls)[mask],rules[mask]==6),
            **{f"rule_{i}":int((rules[mask]==i).sum()) for i in range(1,10)}))


def run(folder, manifest):
    cfg = manifest["inputs"]
    torch.set_num_threads(manifest["settings"]["threads"])
    design = cfg["design"]
    dev = cfg["dev"]
    groups = set()
    seen = set() if dev else records.historical(cfg["archives"])
    if not dev:
        require(digest(Path(cfg["rehearsal"])/"recordings.npz")==cfg["rehearsal_sha"],
                "Changed development recordings")
        with np.load(Path(cfg["rehearsal"])/"recordings.npz") as rehearsal:
            records.validate(rehearsal, design["development_seed"],groups,seen)
    for spec in cfg["specs"]:
        ref = spec["cfg"]
        require(digest(P2/ref["source"]/"best_model.pt")==ref["checkpoint_sha256"],"Weight changed")
    entropy = design["development_seed"] if dev else claim(folder)
    require(dev or entropy not in (2026,2027,2028,design["development_seed"]), "Seed overlap")
    data = records.generate(design,entropy)
    normalized = records.validate(data,entropy,groups,seen)
    del seen
    np.savez_compressed(folder/"recordings.npz",**data)
    save(folder/"data.json",dict(entropy=str(entropy),groups=len(data["group"]),
        normalized_sha=normalized,archive_sha=digest(folder/"recordings.npz")))
    print("Inputs verified",len(data["group"]),flush=True)
    boot,tables = defaultdict(list),defaultdict(list)
    tables["groups"] = [{k:v[i] for k,v in data.items() if k!="X"} for i in range(len(data["group"]))]
    values = diagnostics(data["X"][:,0])
    for spec in cfg["specs"]:
        ref = spec["cfg"]
        seed = ref["seed"]
        model,_ = load_model_checkpoint(P2/ref["source"]/"best_model.pt")
        raw = measure.infer(model,data["X"],seed,ref["batch_size"],ref["passes"])
        np.savez(folder/f"pred_{seed}.npz",**raw)
        first = {k:v[::max(design["windows"])] for k,v in raw.items()}
        measure.selective(first,data,spec,tables,boot)
        measure.windows(raw,data,spec,design["windows"],tables,boot)
        measure.diagnosis(first,data,spec,values,tables)
        del raw, first
        print("Completed seed",seed,flush=True)
    tables["intervals"] = measure.bootstrap(data,boot,design["bootstrap"],design["bootstrap_seed"])
    requests(data,cfg["specs"][0],tables)
    measure.write_tables(folder,tables)
    save(folder/"complete.json",{p.name:digest(p) for p in folder.iterdir() if p.is_file()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["rehearse","freeze","confirm"])
    p.add_argument("--output",type=Path,default=ROOT)
    p.add_argument("--folder",type=Path)
    p.add_argument("--sha")
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--normal-reps",type=int,default=6)
    p.add_argument("--fault-reps",type=int,default=3)
    p.add_argument("--bootstrap",type=int,default=1000)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage=="confirm":
        m=guard(args.folder,args.sha)
        require(m["stage"]=="freeze" and not m["inputs"]["dev"],"Unfrozen")
        run(args.folder,m)
        return
    dev = args.stage=="rehearse"
    cfg=plan(args,dev)
    if not dev:
        stamp = read(args.folder/"complete.json")
        rehearsal=guard(args.folder,stamp["manifest.json"])
        require(rehearsal["stage"]=="rehearse" and rehearsal["inputs"]["specs"]==cfg["specs"],
                "Rehearsal required")
        cfg.update(rehearsal=str(args.folder),rehearsal_sha=stamp["recordings.npz"])
    folder=begin(args.stage,args,cfg)
    sha=digest(folder/"manifest.json")
    print(sha,flush=True)
    if dev:
        run(folder,guard(folder,sha))


if __name__=="__main__":
    main()
