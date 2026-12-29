"""Private simulator instance for continuous recordings, preserving production globals."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

import simulator
from checks import normalize
from paper.verify import require
from paper.protocol import digest
from research.integrity import fingerprint

FAMILIES = simulator.ANOMALY_TYPES + ["PPM4", "DCSK"]


def instance(length):
    spec = importlib.util.spec_from_file_location("recording_sim", simulator.__file__)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    sim.FRAME_LEN = length
    return sim


def novel(name, rng, length):
    if name == "PPM4":
        # One rectangular two-sample pulse in one of four slots per symbol.
        return np.eye(4)[rng.integers(4, size=length//8)].repeat(2, axis=1).ravel()
    if name != "DCSK":
        raise ValueError(name)
    # Eight chaotic reference chips followed by the same or inverted sequence.
    x = rng.uniform(-1, 1)
    chips = []
    for _ in range(length//2):
        x = 1 - 2*x*x
        chips.append(x)
    ref = np.reshape(chips, (-1, 8))
    return np.hstack([ref, ref*rng.choice([-1, 1], (len(ref), 1))]).ravel()


def generate(design, entropy):
    sim = instance(128*max(design["windows"]))
    groups = []
    iq = []
    for db in design["snrs"]:
        for channel in sim.CHANNELS:
            for code, family in enumerate(FAMILIES):
                count = design["fault_reps"] if code else len(sim.MODULATIONS)*design["normal_reps"]
                for rep in range(count):
                    idx = len(iq)
                    rng = np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=(idx,)))
                    label = rep % 11 if not code else int(rng.integers(11)) if code < 4 else -1
                    if code < 4:
                        z = sim.GENERATORS[sim.MODULATIONS[label]](rng)
                    elif code < 6:
                        z = (sim.gen_ofdm if code == 4 else sim.gen_chirp)(rng)
                    else:
                        z = novel(family, rng, sim.FRAME_LEN)
                    offsets = []
                    y = sim.add_awgn(sim.apply_channel(z, channel, rng, offsets=offsets), db, rng)
                    if 0 < code < 4:
                        y = [sim.inject_jamming_tone, sim.inject_clipping, sim.inject_impulses][code-1](y, rng)
                    iq.append(np.stack([y.real, y.imag], 0).astype("f").reshape(2,-1,128).transpose(1,0,2))
                    groups.append((idx, db, sim.CHAN_ID[channel], code, label, offsets[0]))
    return dict(X=np.stack(iq), **{k:np.asarray(v, dtype=float if k=="cfo" else int)
                for k,v in zip(("group","snr","channel","family","mod","cfo"),zip(*groups))})


def validate(data, entropy, previous, seen):
    ids = {(entropy, int(i)) for i in data["group"]}
    require(len(ids) == len(data["X"]) and not ids.intersection(previous), "Overlapping groups")
    previous.update(ids)
    frames = data["X"].reshape(-1,2,128)
    x = normalize(frames)
    for row in x:
        key = hashlib.sha256(row).digest()
        require(key not in seen, "Duplicate normalized frame")
        seen.add(key)
    return fingerprint(x)


def historical(archives):
    seen = set()
    for ref in archives.values():
        path = Path(ref["file"])
        require(digest(path) == ref["sha256"], "Historical data changed")
        with np.load(path) as data:
            for x in data["X"]:
                seen.add(hashlib.sha256(x).digest())
    return seen
