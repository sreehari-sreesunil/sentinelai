"""Send one real legit and one real fraud transaction from the holdout to a running API.

Run:  python scripts/send_sample.py            (API at http://localhost:8000)
      python scripts/send_sample.py http://localhost:8001
"""

import sys

import httpx
import pandas as pd

from sentinel.config import get_settings
from sentinel.data.split import FEATURES, TARGET

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
holdout = pd.read_parquet(get_settings().processed_dir / "holdout.parquet")

print("health:", httpx.get(f"{url}/health").json())
for label in (0, 1):
    row = holdout[holdout[TARGET] == label].iloc[0]
    r = httpx.post(f"{url}/predict", json=row[FEATURES].to_dict())
    print(f"true Class={label} ->", r.status_code, r.json())
