"""Generate report figures from the real evaluation artifacts.   python Report_V2/make_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Report_V2" / "figures"
OUT.mkdir(exist_ok=True)
ev = json.loads((ROOT / "models" / "evaluation.json").read_text())
wf = pd.read_csv(ROOT / "models" / "walk_forward_predictions.csv", index_col=0, parse_dates=True)
bt = pd.read_csv(ROOT / "models" / "backtest.csv", index_col=0, parse_dates=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREEN, RED, GREY, AMBER = "#2f5fb3", "#1f8a5b", "#c0392b", "#7f8c8d", "#d68910"


def box(ax, x, y, w, h, text, fc="#eaf1fb", ec=BLUE, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 9); ax.axis("off")
    box(ax, 0.2, 7.3, 3.4, 1.4, "Market data (Yahoo Finance)\nNIFTY, Bank Nifty, India VIX,\nS&P 500, Nasdaq, US VIX, DXY,\nUS10Y, USD/INR, Brent, Gold,\nNikkei, Hang Seng, ES futures", fc="#f4f6f7", ec=GREY, fs=7)
    box(ax, 4.4, 7.3, 3.2, 1.4, "Leakage-safe alignment\nday t uses data up to close of t-1;\nglobal bars strictly before t", fs=7.5)
    box(ax, 8.4, 7.3, 3.4, 1.4, "Feature engineering\n39 inputs: trend, momentum,\nvolatility, overnight global,\ncalendar", fs=7.5)
    arrow(ax, 3.6, 8.0, 4.4, 8.0); arrow(ax, 7.6, 8.0, 8.4, 8.0)
    arrow(ax, 10.1, 7.3, 10.1, 6.4); arrow(ax, 10.1, 6.4, 6.0, 6.4); arrow(ax, 6.0, 6.4, 6.0, 5.9)
    heads = [("Gap head\nRidge + boosting", 0.2), ("Interval head\nQuantile boosting\n(10%, 90%)", 2.5), ("Direction head\nLogistic + boosting\n(day, intraday)", 4.8),
             ("Post-open head\n+ realised gap", 7.1), ("Range head\nHAR-style ridge", 9.4)]
    for t, x in heads:
        box(ax, x, 4.3, 2.2, 1.5, t, fc="#e8f6ef", ec=GREEN, fs=7.5)
        arrow(ax, x + 1.1, 4.3, x + 1.1, 3.5) if False else None
    ax.text(6.0, 6.05, "Forecaster (fit on expanding window, refit quarterly)", ha="center", fontsize=8, style="italic")
    box(ax, 0.2, 2.2, 5.4, 1.3, "Trade logic\npivots, regime (VIX + trend), confidence gate (56%),\nstop/targets from expected range, position size", fc="#fdf2e0", ec=AMBER, fs=7.5)
    box(ax, 6.2, 2.2, 5.6, 1.3, "Evaluation\nwalk-forward vs baselines, calibration, interval coverage,\nafter-cost backtest, feature-group ablation", fc="#fdf2e0", ec=AMBER, fs=7.5)
    for x in (1.3, 3.6, 5.9, 8.2, 10.5):
        arrow(ax, x, 4.3, x, 3.7 if x < 6 else 3.7)
    box(ax, 0.2, 0.3, 3.6, 1.2, "SQLite track record\nforecast logged pre-session,\nscored after close", fc="#f4f6f7", ec=GREY, fs=7.5)
    box(ax, 4.2, 0.3, 3.6, 1.2, "FastAPI service\n/forecast /post-open /evaluation\n/track-record /news /candles", fc="#f4f6f7", ec=GREY, fs=7.5)
    box(ax, 8.2, 0.3, 3.6, 1.2, "Next.js terminal UI\nBriefing, Chart & Levels,\nPerformance, Methodology", fc="#f4f6f7", ec=GREY, fs=7.5)
    arrow(ax, 2.9, 2.2, 2.0, 1.5); arrow(ax, 5.0, 2.2, 6.0, 1.5); arrow(ax, 9.0, 2.2, 6.6, 1.5)
    arrow(ax, 3.8, 0.9, 4.2, 0.9); arrow(ax, 7.8, 0.9, 8.2, 0.9)
    fig.savefig(OUT / "architecture.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def timeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_xlim(0, 24); ax.set_ylim(0, 4); ax.axis("off")
    ax.plot([0.5, 23.5], [2, 2], color="#444", lw=1.5)
    ev_ = [(2, "NIFTY close\nday t-1\n15:30 IST", BLUE), (8.5, "US close\n(t-1 session)\n~01:30 IST", GREEN), (13, "Asia open\nNikkei / HSI\n~05:30 IST", GREY),
           (17.5, "Forecast\nrun (pre-open)\n~08:30 IST", AMBER), (21.5, "NIFTY open\nday t\n09:15 IST", RED)]
    for x, t, c in ev_:
        ax.plot(x, 2, "o", color=c, ms=9)
        ax.text(x, 2.45, t, ha="center", va="bottom", fontsize=7.5)
    ax.annotate("", xy=(17.5, 1.2), xytext=(2, 1.2), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.5))
    ax.text(9.7, 0.7, "All model inputs for day t come from this window", ha="center", fontsize=8, color=GREEN)
    ax.text(21.5, 1.2, "target: open(t) / close(t-1) - 1", ha="center", fontsize=7.5, color=RED)
    fig.savefig(OUT / "timeline.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def calibration():
    c = ev["metrics"]["calibration_cc"]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = np.arange(len(c)); w = 0.38
    ax.bar(x - w / 2, [i["predicted"] * 100 for i in c], w, label="Predicted P(up)", color=GREY)
    ax.bar(x + w / 2, [i["realised"] * 100 for i in c], w, label="Realised frequency", color=BLUE)
    for i, r in enumerate(c):
        ax.text(i, 3, f"n={int(r['n'])}", ha="center", fontsize=7, color="white")
    ax.set_xticks(x); ax.set_xticklabels([r["bin"] for r in c], fontsize=8); ax.set_ylabel("%"); ax.set_xlabel("Predicted probability bin"); ax.legend(frameon=False)
    ax.set_ylim(0, 80)
    fig.savefig(OUT / "calibration.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def by_year():
    y = ev["metrics"]["by_year"]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    yrs = [i["year"] for i in y]
    ax.plot(yrs, [i["gap_dir_acc"] * 100 for i in y], "-o", color=GREEN, label="Gap direction", ms=4)
    ax.plot(yrs, [i["cc_dir_acc"] * 100 for i in y], "-o", color=BLUE, label="Day direction", ms=4)
    ax.axhline(50, color=GREY, ls="--", lw=1); ax.axhline(66, color=AMBER, ls=":", lw=1); ax.text(yrs[0], 66.8, "always gap-up (66%)", fontsize=7, color=AMBER)
    ax.set_ylabel("Directional accuracy (%)"); ax.set_xlabel("Year"); ax.legend(frameon=False, loc="lower left"); ax.set_ylim(45, 85)
    fig.savefig(OUT / "by_year.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def equity():
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot((1 + bt["pre_open_ret"]).cumprod(), color=BLUE, label="Model, pre-open signal")
    ax.plot((1 + bt["post_open_ret"]).cumprod(), color=GREEN, label="Model, post-open signal")
    ax.plot((1 + bt["buy_hold_ret"]).cumprod(), color=RED, label="Always long, open to close")
    ax.set_yscale("log"); ax.set_ylabel("Growth of 1 unit (log)"); ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "equity.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def scatter():
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(wf["gap"] * 100, wf["gap_act"] * 100, s=4, alpha=0.35, color=BLUE)
    lim = [-3, 3]; ax.plot(lim, lim, color=GREY, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Predicted gap (%)"); ax.set_ylabel("Actual gap (%)")
    ax.text(-2.8, 2.5, f"corr = {np.corrcoef(wf['gap'], wf['gap_act'])[0, 1]:.2f}", fontsize=9)
    fig.savefig(OUT / "scatter.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def shots():
    src = Path(r"C:/Users/naama/AppData/Local/Temp/claude/A--4-2-project--Gift-Nifty-stock-market-prediction/e4f51288-70a9-4886-9376-9afcf250ccb6/scratchpad/shots")
    home, perf, chart = (Image.open(src / n).convert("RGB") for n in ("home.png", "perf.png", "chart.png"))
    home.crop((0, 0, 1400, 880)).save(OUT / "ui_briefing_top.png")
    home.crop((0, 880, 1400, 1950)).save(OUT / "ui_briefing_bottom.png")
    chart.crop((0, 0, 1400, 800)).save(OUT / "ui_chart.png")
    perf.crop((0, 0, 1400, 1250)).save(OUT / "ui_performance.png")


if __name__ == "__main__":
    for f in (architecture, timeline, calibration, by_year, equity, scatter, shots):
        f()
    print(sorted(p.name for p in OUT.iterdir()))
