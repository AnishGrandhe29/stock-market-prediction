"""Feature-group ablation under the same walk-forward protocol (linear heads, fast).

    python backend/ablation.py   ->  models/ablation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.insert(0, str(Path(__file__).parent))
from engine import data, features as F  # noqa: E402
from engine.config import ARTIFACT_DIR, WF_MIN_TRAIN_DAYS, WF_STEP_DAYS  # noqa: E402
from engine.models import Prep  # noqa: E402

GROUPS = {
    "own": ["ret1", "ret5", "ret20", "prev_gap", "prev_intraday", "prev_range", "close_pos", "rv5", "rv20", "rv_ratio",
            "atr_pct", "dist_ma20", "dist_ma50", "dist_ma200", "rsi14", "macd_hist", "bb_pctb", "dd_252",
            "ivix", "ivix_chg", "ivix_z", "ivix_vs_rv", "bank_rel5"],
    "us": ["g_spx", "g_spx5", "g_ndx", "g_es", "g_vixus"],
    "other_global": ["g_dxy", "g_us10y", "g_usdinr", "g_brent", "g_gold", "g_nikkei", "g_hsi"],
    "calendar": ["dow", "is_monday", "month_end", "month"],
}
CONFIGS = {
    "Domestic only (price, trend, volatility)": ["own"],
    "Calendar only": ["calendar"],
    "US markets only": ["us"],
    "Other global only (Asia, FX, commodities)": ["other_global"],
    "Domestic + US markets": ["own", "us"],
    "All global (no domestic)": ["us", "other_global"],
    "All features": ["own", "us", "other_global", "calendar"],
}


def run(df, cols):
    d = df.dropna(subset=["gap", "cc"])
    pg, pc, ag, ac = [], [], [], []
    for s in range(WF_MIN_TRAIN_DAYS, len(d), WF_STEP_DAYS):
        tr, te = d.iloc[:s], d.iloc[s:s + WF_STEP_DAYS]
        prep = Prep().fit(tr[cols])
        Ztr, Zte = prep.transform(tr[cols]), prep.transform(te[cols])
        pg.append(Ridge(alpha=400).fit(Ztr, tr["gap"]).predict(Zte))
        pc.append(LogisticRegression(C=0.02, max_iter=500).fit(Ztr, (tr["cc"] > 0).astype(int)).predict_proba(Zte)[:, 1])
        ag.append(te["gap"].values)
        ac.append(te["cc"].values)
    pg, pc, ag, ac = map(np.concatenate, (pg, pc, ag, ac))
    y = (ac > 0).astype(int)
    return {"gap_mae_bps": float(np.abs(pg - ag).mean() * 1e4), "gap_dir_acc": float((np.sign(pg) == np.sign(ag)).mean()),
            "gap_corr": float(np.corrcoef(pg, ag)[0, 1]), "cc_acc": float(((pc > .5) == y).mean()),
            "cc_brier": float(((pc - y) ** 2).mean()), "n": int(len(ag))}


if __name__ == "__main__":
    df = F.build_dataset(data.load_all())
    out = {name: run(df, sum((GROUPS[g] for g in gs), [])) for name, gs in CONFIGS.items()}
    (ARTIFACT_DIR / "ablation.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(f"{k:45s} MAE {v['gap_mae_bps']:.1f}  DA {v['gap_dir_acc']:.3f}  corr {v['gap_corr']:.3f}  ccAcc {v['cc_acc']:.3f}  brier {v['cc_brier']:.4f}")
