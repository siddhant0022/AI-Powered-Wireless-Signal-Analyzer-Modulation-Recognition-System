"""Local FastAPI service for baseband recordings."""
from functools import lru_cache
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import simulator as sim
from api.inference import Analyzer, MAX_WINDOWS
from build_dataset import make_normal_frame, to_iq
from dataset_loader import ANOMALY_TYPES, MODULATIONS, QUALITY_NAMES
from rules import decide

app = FastAPI(title="Wireless Signal Analyzer", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
MAX_BYTES = 8 * 1024 * 1024
NORMAL = {"qpsk_good": ("QPSK", 18), "qam16_fair": ("QAM16", 6), "bpsk_low_snr": ("BPSK", -8)}
DEMOS = [*NORMAL, *ANOMALY_TYPES[1:]]


@lru_cache(maxsize=1)
def analyzer():
    return Analyzer()


@app.get("/health")
def health():
    return analyzer().health()


@app.get("/info")
def info():
    runtime = analyzer()
    return dict(**runtime.health(), modulations=MODULATIONS, anomaly_types=ANOMALY_TYPES[1:],
                quality_tiers=QUALITY_NAMES, demos=DEMOS, thresholds=runtime.thresholds,
                calibration={k: runtime.cfg[k] for k in ("T_star", "tau_star", "alpha_s", "binary_anom_threshold")},
                input=dict(formats=[".npy", ".npz", ".csv"], shapes=["2,N", "N,2", "W,2,128"],
                           npz_keys=["X", "iq", "arr_0"], frame_size=128, max_windows=MAX_WINDOWS,
                           max_bytes=MAX_BYTES))


def demo_signal(name):
    if name not in DEMOS:
        raise HTTPException(404, "Unknown demo signal")
    rng = np.random.default_rng(2026 + DEMOS.index(name))
    frames = []
    for _ in range(4):
        mod, snr = NORMAL.get(name, ("QPSK", 18))
        if name.startswith("unknown_"):
            wave = sim.gen_ofdm(rng) if name == "unknown_ofdm" else sim.gen_chirp(rng)
            z = sim.add_awgn(sim.apply_channel(wave, "awgn", rng), snr, rng)
        else:
            z = make_normal_frame(mod, snr, "awgn", rng)
            if name == "jamming_tone":
                # One continuous tone at bin +24, 8 dB above the wanted signal.
                z = z + 10**.4 * np.exp(2j*np.pi*24*np.arange(128)/128)
            injector = {"clipping": sim.inject_clipping,
                        "impulsive_noise": sim.inject_impulses}.get(name)
            if injector:
                z = injector(z, rng)
        frames.append(to_iq(z))
    return np.stack(frames)


@app.get("/demo/{name}")
def demo(name: str, cfo_compensate: bool = False, mc_passes: int = Query(20, ge=2, le=100)):
    return dict(demo=name, **analyzer().analyze(demo_signal(name), cfo_compensate, mc_passes))


def parse_capture(name, content):
    ext = Path(name).suffix.lower()
    if not content:
        raise ValueError("The uploaded file is empty.")
    if ext == ".csv":
        text = content.decode("utf-8-sig").strip()
        header = text.partition("\n")[0].lower().replace(" ", "").strip() == "i,q"
        return np.loadtxt(StringIO(text), delimiter=",", skiprows=int(header), ndmin=2, comments=None)
    if ext == ".npz":
        with ZipFile(BytesIO(content)) as archive:
            if sum(f.file_size for f in archive.infolist()) > MAX_BYTES:
                raise ValueError("Uncompressed archive exceeds 8 MiB.")
            for key in ("X.npy", "iq.npy", "arr_0.npy"):
                if key in archive.namelist():
                    return parse_capture(key, archive.read(key))
        raise ValueError("NPZ must contain X, iq or arr_0.")
    if ext == ".npy" and content.startswith(b"\x93NUMPY"):
        return np.load(BytesIO(content), allow_pickle=False)
    raise ValueError("Upload a valid .npy, .npz or .csv recording.")


@app.post("/analyze")
def analyze(file: UploadFile, cfo_compensate: bool = False, mc_passes: int = Query(20, ge=2, le=100)):
    if file.size and file.size > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds 8 MiB")
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds 8 MiB")
    try:
        capture = parse_capture(file.filename or "", content)
    except (ValueError, EOFError, BadZipFile, OSError, RuntimeError, OverflowError, TypeError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "Malformed or unreadable recording."
        return JSONResponse(decide(error=reason[:240]), status_code=422)
    runtime = analyzer()
    try:
        return runtime.analyze(capture, cfo_compensate, mc_passes)
    except ValueError as exc:
        return JSONResponse(decide(error=str(exc)), status_code=422)
