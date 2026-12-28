from io import BytesIO
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, DEMOS
from api.inference import Analyzer


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def upload(client, data, ext="npy", query=""):
    buf = BytesIO()
    if ext == "npy":
        np.save(buf, data)
    elif ext == "npz":
        np.savez_compressed(buf, X=data)
    else:
        np.savetxt(buf, data, delimiter=",", header="I,Q", comments="")
    return client.post("/analyze"+query, files={"file": ("test."+ext, buf.getvalue())})


def test_health_info_cors(client):
    assert client.get("/health").json()["status"] == "ok"
    response = client.get("/info", headers={"Origin":"http://localhost:5173"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    info = response.json()
    assert len(info["modulations"]) == 11 and len(info["anomaly_types"]) == 5
    assert info["calibration"]["T_star"] > 0 and info["input"]["frame_size"] == 128
    assert client.get("/demo/missing").status_code == 404


@pytest.mark.parametrize("name", DEMOS)
def test_demo(client, name):
    response = client.get("/demo/"+name)
    assert response.status_code == 200
    result = response.json()
    assert result["demo"] == name and result["num_windows"] == 4
    assert len(result["waveform"]["i"]) == len(result["constellation"]["q"]) == 512
    assert len(result["spectrum"]["power_db"]) == 128
    assert 0 < result["confidence"] <= 1 and result["mc_passes"] == 20
    assert len(result["top3_predictions"]) == 3
    if name == "jamming_tone":
        assert result["signal_checks"]["peak_bin"] == 24


@pytest.mark.parametrize("ext,shape", [("npy",(2,128)), ("npz",(4,2,128)), ("csv",(512,2)),
                                       ("npy",(2,129)), ("npy",(2,128*3))])
def test_formats(client, ext, shape):
    data = np.random.default_rng(3).normal(size=shape)
    response = upload(client, data, ext, "?mc_passes=3&cfo_compensate=true")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["num_windows"] == data.size//256
    assert result["discarded_samples"] == (data.size//2)%128
    assert result["cfo_compensated"] and result["mc_passes"] == 3
    scores = result["confidence_breakdown"]
    assert result["confidence"] == pytest.approx(scores["c_mod"]*scores["c_snr"])
    assert result["quality"] in {"Poor","Fair","Good"}


@pytest.mark.parametrize("bad", [np.zeros((128,2)), np.ones((2,127)), np.full((2,128),np.nan),
                                  np.full((2,128),np.inf), np.ones((2,3,128)), np.array([{}])])
def test_bad_capture(client, bad):
    response = upload(client, bad)
    assert response.status_code == 422
    assert response.json()["status"] == "Invalid" and response.json()["rule"] == 1


def test_malformed_upload(client):
    for name in ("x.npy","x.npz","x.csv","x.txt"):
        assert client.post("/analyze", files={"file":(name,b"bad")}).status_code == 422
    assert client.get("/demo/qpsk_good?mc_passes=1").status_code == 422


def test_no_weights(tmp_path,monkeypatch):
    monkeypatch.delenv("SIGNAL_CHECKPOINT", raising=False)
    runtime = Analyzer(tmp_path, "cpu")
    assert runtime.health()["model_mode"] == "initialized" and not runtime.health()["calibrated"]
    assert runtime.analyze(np.ones((2,128)))["status"] == "Needs Review"
