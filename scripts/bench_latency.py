"""Measure /predict latency from the client side against a running API.

Sends real holdout rows one at a time over one keep-alive connection, after a warm-up,
and prints p50 / p95 / p99 in milliseconds. Sequential on purpose: this measures the
cost of ONE prediction (validation + model + JSONL write + HTTP), not throughput.

Run:  python scripts/bench_latency.py                 (1000 requests to localhost:8000)
      python scripts/bench_latency.py http://localhost:8000 2000
"""

import sys
import time

import httpx
import numpy as np
import pandas as pd

from sentinel.config import get_settings
from sentinel.data.split import FEATURES

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
WARMUP = 50  # first calls pay one-off costs (connection setup, lazy imports, caches)

holdout = pd.read_parquet(get_settings().processed_dir / "holdout.parquet")
rows = holdout[FEATURES].sample(n + WARMUP, random_state=0, replace=n + WARMUP > len(holdout))
payloads = rows.to_dict(orient="records")

latencies_ms = []
with httpx.Client(base_url=url, timeout=10) as client:
    for i, payload in enumerate(payloads):
        t0 = time.perf_counter()
        r = client.post("/predict", json=payload)
        elapsed = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        if i >= WARMUP:
            latencies_ms.append(elapsed)

p50, p95, p99 = np.percentile(latencies_ms, [50, 95, 99])
print(f"requests={len(latencies_ms)} (after {WARMUP} warm-up)  url={url}")
print(f"p50={p50:.1f} ms  p95={p95:.1f} ms  p99={p99:.1f} ms  max={max(latencies_ms):.1f} ms")
