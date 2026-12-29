import json
import numpy as np
import pytest
import torch
from model import MultiTaskCNN
from paper.validation.diagnostics import distance,mmd,grads
from paper.validation.latency import statistics,peak_mb
from paper.validation.timing_control import deterministic
from paper.validation.tables import summarize,stats,verify_files,digest
from paper.validation.literature import register
from paper.validation.figures import LABEL
from paper.validation.export_wandb import mode,export


def test_distances_and_memory():
    a=np.arange(16.).reshape(8,2)
    assert distance(a,a)["ks"]==0
    assert abs(mmd(a,a,1.))<1e-10 and mmd(a,a+100,1.)>0
    assert statistics([1,2,3],2)["windows_s"]==1000
    assert peak_mb()>0


def test_gradient_mask_and_frozen_timing_predictor():
    net=MultiTaskCNN(use_snr=True,use_anomaly=True,use_anomaly_type=True,isolate_aux=True).eval()
    d=dict(X=np.random.default_rng(43).normal(size=(4,2,128)).astype("f"),
           anomaly=np.array([0,0,1,1]),mod=np.array([1,2,-1,-1]),snr=np.zeros(4),
           anomaly_type=np.array([0,0,1,2]))
    g=list(grads(net,d,np.arange(4),1.))
    assert len({r["layer"] for r in g})==5
    assert all(r["norm"]==0 for r in g if not r["other"] and r["task"]!="mod")
    assert all(p.grad is None for p in net.parameters())
    p=deterministic(net,d["X"],{})
    assert p["probabilities"].shape==(4,11) and not p["snr_std_db"].any()


def test_per_seed_then_across_seed():
    data=[dict(seed=str(s),arm="x",value=v) for s,v in [(2026,"1"),(2026,"3"),(2027,"4"),(2028,"6")]]
    _,_,a=next(summarize(data,"arm"))
    assert stats(a)==dict(mean=4.,sd=2.,n_seeds=3)


def test_integrity_stamp(tmp_path):
    f=tmp_path/"a"
    f.write_text("a")
    (tmp_path/"complete.json").write_text(json.dumps({"a":digest(f)}))
    verify_files(tmp_path)
    f.write_text("b")
    with pytest.raises(ValueError):
        verify_files(tmp_path)


def test_literature_and_methods():
    papers=register()["papers"]
    assert len({p["url"] for p in papers})==len(papers)==17
    assert sum(p["role"]=="survey" for p in papers)==3
    assert len(LABEL)==9


def test_export_mode(monkeypatch):
    monkeypatch.delenv("WANDB_MODE",raising=False)
    monkeypatch.delenv("WANDB_API_KEY",raising=False)
    assert mode(False)=="offline"
    monkeypatch.setenv("WANDB_API_KEY","fixture")
    assert mode(False)=="online" and mode(True)=="offline"


def test_offline_wandb(tmp_path):
    pytest.importorskip("wandb")
    result=export({"trials":[{"seed":99,"score":.5}]},[],tmp_path,True)
    assert result["mode"]=="offline" and list(tmp_path.rglob("*.wandb"))
