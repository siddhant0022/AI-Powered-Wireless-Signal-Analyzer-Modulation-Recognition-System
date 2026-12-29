"""Warm CPU latency for the same recording analysis used by POST /analyze."""
from time import perf_counter
import json
import numpy as np
from api.inference import Analyzer


def benchmark(repeats=10):
    runtime = Analyzer(device="cpu")
    rng = np.random.default_rng(2026)
    results = dict(device="cpu", mc_passes=20, repeats=repeats, model=runtime.mode,
                   seed=runtime.seed, training_epochs=runtime.epochs, selected_epoch=runtime.epoch)
    for w in (1, 100):
        frames = rng.standard_normal((w, 2, 128), dtype=np.float32)
        runtime.analyze(frames)
        times = []
        for _ in range(repeats):
            start = perf_counter()
            runtime.analyze(frames)
            times.append((perf_counter()-start)*1000)
        results[str(w)] = dict(median_ms=round(float(np.median(times)), 3),
                               p95_ms=round(float(np.percentile(times, 95)), 3),
                               max_ms=round(max(times), 3))
    return results


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
