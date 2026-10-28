"""One command: refresh data -> walk-forward evaluation -> fit production model.

    python backend/train.py [--skip-eval] [--refresh]
"""
import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from engine import data, evaluate, features as F  # noqa: E402
from engine.config import ARTIFACT_DIR  # noqa: E402
from engine.models import Forecaster  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="force re-download of market data")
    a = ap.parse_args()
    raw = data.load_all(force=a.refresh)
    df = F.build_dataset(raw)
    if not a.skip_eval:
        rep = evaluate.run_and_save(df)
        print(json.dumps(rep, indent=1))
    ARTIFACT_DIR.mkdir(exist_ok=True)
    fc = Forecaster(F.feature_columns(df)).fit(df)
    with open(ARTIFACT_DIR / "forecaster.pkl", "wb") as f:
        pickle.dump(fc, f)
    print("saved production model ->", ARTIFACT_DIR / "forecaster.pkl")
