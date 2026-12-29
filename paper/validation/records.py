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

FAMILIES = simulator.ANOMALY_TYPES + ["PPM4", "DCSK", "4FSK", "multitone"]


from research.v2.records import instance, novel as legacy_novel


def novel(name,rng,length):
    if name=="4FSK":
        tones = np.repeat(rng.choice([-3,-1,1,3],length//8),8)
        return np.exp(2j*np.pi*np.cumsum(tones/32))
    if name=="multitone":
        bins = rng.choice(np.arange(-48,49),5,replace=False)
        phase = rng.uniform(0,2*np.pi,(5,1))
        return np.exp(1j*(phase+2*np.pi*bins[:,None]*np.arange(length)/128)).sum(0)
    return legacy_novel(name,rng,length)


def generate(design, entropy):
    sim = instance(128*max(design["windows"]))
    groups = []
    iq = []
    for db in design["snrs"]:
        for channel in sim.CHANNELS:
            for code, family in enumerate(design["families"]):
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
    return dict(recording_id=np.arange(len(iq))+entropy*100000, X=np.stack(iq), **{k:np.asarray(v, dtype=float if k=="cfo" else int)
                for k,v in zip(("group","snr","channel","family","mod","cfo"),zip(*groups))})


def validate(data, entropy, previous, seen):
    ids = set(data["recording_id"].tolist())
    require(np.array_equal(data["recording_id"],entropy*100000+data["group"]), "Split mismatch")
    require(len(ids) == len(data["X"]) and not ids.intersection(previous), "Overlapping groups")
    previous.update(ids)
    frames = data["X"].reshape(-1,2,128)
    x = normalize(frames)
    require(np.max(abs((x**2).sum(1).mean(1)-1))<1e-5, "Power drift")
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

