from collections import defaultdict

import numpy as np
import pytest

import simulator
from research.v2.records import generate, validate
from research.v2.study import claim, guard, f1_cut
from research.v2.measure import rule_calls, bootstrap
from paper.protocol import save, digest


def test_continuous_group_separation_and_duplicates():
    spec = dict(snrs=[4],windows=[1,2,4,8,16],normal_reps=1,fault_reps=1)
    a,b = [generate(spec,seed) for seed in (42,43)]
    assert simulator.FRAME_LEN == 128
    assert a["X"].shape == (36,16,2,128)
    assert set(a["family"])==set(range(8))
    assert np.array_equal(generate(spec,42)["X"],a["X"])
    seen, groups = set(),set()
    validate(a,42,groups,seen)
    with pytest.raises(ValueError,match="groups"):
        validate(b,42,groups,seen)
    validate(b,43,groups,seen)
    with pytest.raises(ValueError,match="Duplicate"):
        validate(a,44,groups,seen)


def test_frozen_config_cannot_be_replaced(tmp_path):
    p=tmp_path/"manifest.json"
    save(p,dict(inputs=dict(code={"missing":""})))
    sha=digest(p)
    save(p,dict(inputs={}))
    with pytest.raises(ValueError,match="Manifest"):
        guard(tmp_path,sha)
    claim(tmp_path)
    with pytest.raises(FileExistsError):
        claim(tmp_path)


def test_threshold_and_rule_priority():
    assert f1_cut(np.array([0,0,1,1]),np.array([.2,.4,.5,.6]))==.5
    values=dict(papr_f=[20],clipping_ratio=[.9],kurtosis=[0],peak_bin=[1])
    args=(dict(snr_mean_db=[4],confidence=[.1]),[4],values,dict(tau_star=.5),
          dict(papr_f=10,clipping_ratio=.5,kurtosis=2))
    assert rule_calls(*args)[1].item()==2
    assert rule_calls(*args,skip=2)[1].item()==3


def test_paired_bootstrap_identical_methods():
    data=dict(family=np.zeros(8),mod=np.tile([0,1],4),snr=np.zeros(8),channel=np.zeros(8))
    b=defaultdict(list)
    for k in ("det","det_T","mc","joint_mc_det_T"):
        b[k+"_coverage"]=[np.ones(8)]
        b[k+"_hits"]=[np.arange(8)%2]
    for k in ("mc_mix_T_nll","mc_nll","mc_det_T_nll","w16","w1"):
        b[k]=[np.ones(8)]
    rows=bootstrap(data,b,100,555)
    assert all(r["lower"]==r["upper"]==0 for r in rows if "minus" in r["metric"])
