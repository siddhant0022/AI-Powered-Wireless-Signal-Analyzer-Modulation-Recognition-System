"""Post-hoc tables only. No training, model loading or waveform upload."""
import argparse
import json
import os
from pathlib import Path
from .tables import OUT,P2,F,MAN,rows,read,digest,require

PROJECT="wireless-signal-analyzer"

def mode(offline):
    return "offline" if offline or not os.getenv("WANDB_API_KEY") else os.getenv("WANDB_MODE","online")

def collect():
    histories=[]
    trials=[]
    for h in sorted(P2.rglob("history.csv")):
        trial=h.parent.relative_to(P2).as_posix()
        cfg=read(h.parent/"config.yaml")
        metrics=read(h.parent/"val_metrics.json")
        trials.append(dict(trial=trial,seed=cfg["seed"],settings=json.dumps(cfg,sort_keys=True),
            validation_accuracy=metrics.get("accuracy"),checkpoint=read(h.parent/"frozen.json")["sha256"]
            if (h.parent/"frozen.json").exists() else "not selected"))
        for r in rows(h):
            histories.append(dict(trial=trial,**{k:float(v) if v else None for k,v in r.items()}))
    require(len(trials)==60 and len(histories)==3600,"Incomplete Phase 2")
    cal=[]
    for d in sorted((OUT.parent/"phase3").glob("s202[678]")):
        cfg=read(d/"calibration_config.json")
        for split in ("val","test"):
            m=read(d/f"{split}_metrics.json")
            cal.append(dict(seed=cfg["seed"],split=split,T=cfg["T_star"],tau=cfg["tau_star"],
                            ece=m["after"]["ece"],nll=m["after"]["nll"],brier=m["after"]["brier"]))
    require(len(cal)==6,"Missing calibration runs")
    return dict(trials=trials,epochs=histories,phase3=cal,
        summaries=[r for r in rows(OUT/"master_results_table.csv")
                   if r["source"] in ("historical","cpu","timing_control","phase2") or r["condition"].startswith("tier=all ")],
        confirmation=[r for r in rows(F/"selective.csv") if r["tier"] in ("all","low","medium","high")],
        intervals=rows(F/"intervals.csv"),baseline=rows(OUT/"baseline_parity.csv"))

def export(data,images,folder,offline=True):
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    process_mode=mode(offline)
    old=os.environ.copy()
    try:
        for key in ("DIR","CACHE_DIR","DATA_DIR","CONFIG_DIR"):
            path=folder/key
            path.mkdir(exist_ok=True)
            os.environ["WANDB_"+key]=str(path)
        os.environ.update(WANDB_MODE=process_mode,WANDB_SILENT="true",WANDB_DISABLE_CODE="true")
        import wandb
        with wandb.init(project=PROJECT,mode=process_mode,dir=str(folder),job_type="post-hoc",
                        config=dict(training=False,protocol=digest(MAN) if MAN.exists() else "fixture",
                                    trials=len(data["trials"])),save_code=False) as run:
            for key,items in data.items():
                columns=list(items[0])
                require(len(items)<=10000,"W&B table too large")
                def cell(v):
                    if v=="":
                        return None
                    try:
                        return float(v)
                    except (ValueError,TypeError):
                        return v
                values=[[cell(r.get(k)) if k not in ("tier","db","accuracy_pct") else r[k] for k in columns] for r in items]
                run.log({key:wandb.Table(columns=columns,data=values)})
            for img in images:
                run.log({img.stem:wandb.Image(str(img))})
            return dict(mode=process_mode,id=run.id,project=PROJECT,sdk=wandb.__version__,
                        tables={k:len(v) for k,v in data.items()},plots=len(images))
    finally:
        for k in ("DIR","CACHE_DIR","DATA_DIR","CONFIG_DIR","SILENT","DISABLE_CODE","MODE"):
            key="WANDB_"+k
            if key in old:
                os.environ[key]=old[key]
            else:
                os.environ.pop(key,None)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline",action="store_true")
    args=parser.parse_args()
    result=export(collect(),sorted((OUT/"figures").glob("*.png")),OUT/"wandb_local",args.offline)
    print(result)
    (OUT/f"wandb_{result['mode']}.json").write_text(json.dumps(result,indent=2))
