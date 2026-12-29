from pathlib import Path
import numpy as np
import pytest
import torch
from model import MultiTaskCNN
from calibration import sample_frames
from checks import normalize
from paper.validation.protocol import design,guard,predict
from paper.validation.records import generate,validate
from paper.validation.outcomes import aggregate


def test_exclusive_synthetic_roots_and_labels():
    for seed in (2026,2027,2028):
        with pytest.raises(ValueError):
            design(seed)
    spec=design(3026)
    assert len(spec["families"])==6 and len(design(4026)["families"])==10
    # Only fixture seeds in unit tests.
    spec.update(snrs=[2],normal_reps=1,fault_reps=1,families=design(4026)["families"])
    a,b=[generate(spec,i) for i in (51,52)]
    previous,seen=set(),set()
    for seed,d in [(51,a),(52,b)]:
        validate(d,seed,previous,seen)
        x=normalize(d["X"].reshape(-1,2,128))
        assert np.allclose((x**2).sum(1).mean(1),1.,atol=1e-6)
        assert set(d["family"])==set(range(10))
    assert not set(a["recording_id"]) & set(b["recording_id"])
    with pytest.raises(ValueError,match="Duplicate"):
        validate(a,51,set(),seen)
    with pytest.raises(ValueError,match="Overlapping"):
        validate(a,51,previous,set())
    with pytest.raises(ValueError,match="Split"):
        validate(a,52,set(),set())


def test_configuration_mutation(tmp_path):
    p=tmp_path/"manifest.json"
    p.write_text("{}")
    with pytest.raises(ValueError,match="digest"):
        guard(p,"a"*64)


def test_one_encoder_traversal_and_mc_parity():
    net=MultiTaskCNN(use_snr=True,use_anomaly=True,use_anomaly_type=True).eval()
    x=np.random.default_rng(17).normal(size=(1,16,2,128)).astype("f")
    count=[]
    handle=net.features.register_forward_hook(lambda *args:count.append(1))
    cfg=dict(seed=53,batch_size=16,passes=3,T_star=1.1,alpha_s=5.)
    raw=predict(net,x,cfg)
    assert count==[1]
    handle.remove()
    ref=sample_frames(net,normalize(x[0]),passes=3,seed=53,batch_size=16)
    assert all(np.allclose(raw[k],ref[k]) for k in ref)
    p,_,_,_,_=aggregate(raw,cfg,1)
    assert np.allclose(p["probability"],p["mean_logits"])
