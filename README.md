# NIFTY 50 Pre-Market Terminal (v2)

A probabilistic pre-market forecasting system for the NIFTY 50. Before the 09:15 IST open it answers four things a trader needs:

1. **Where will NIFTY open?** Predicted open and gap with an 80% interval.
2. **Which way will the day close?** Calibrated probability, with the model's real historical hit-rate at that confidence.
3. **How far will it move?** Expected high/low and range, plus pivots and a regime read.
4. **Is there a trade?** A gated plan (entry, stop, targets, position size) that says **NO TRADE** unless confidence clears a validated threshold.

At 09:15 you can enter the real opening price and get an updated intraday call.

## Run

```bat
run.bat
```

or manually:

```bash
pip install -r backend/requirements.txt
python backend/train.py                              # downloads data, walk-forward evaluation, fits model (~3 min)
python -m uvicorn api:app --app-dir backend --port 8000
cd frontend && npm install && npm run dev            # http://localhost:3000
python -m pytest backend/tests                       # look-ahead leakage tests
```

## Architecture

```mermaid
flowchart TB
    YF["Yahoo Finance<br/>14 daily series"]
    DATA["data.py<br/>download + cache"]
    FEAT["features.py<br/>pre-open data only"]

    subgraph OFF["Offline training (train.py)"]
        EVAL["evaluate.py<br/>walk-forward test"]
        FIT["models.py<br/>fit forecaster"]
        REP[("evaluation.json<br/>+ result CSVs")]
        PKL[("forecaster.pkl")]
        EVAL --> REP
        FIT --> PKL
    end

    subgraph LIVE["Live backend"]
        SVC["service.py<br/>builds briefing"]
        LEV["levels.py<br/>trade plan"]
        DB[("SQLite<br/>forecast log")]
        SENT["sentiment.py<br/>news score"]
        API["api.py<br/>FastAPI :8000"]
        SVC <--> LEV
        SVC <--> DB
        SVC <--> SENT
        SVC --> API
    end

    RSS["Google News<br/>RSS"]
    UI["Next.js UI<br/>:3000"]

    YF --> DATA --> FEAT
    FEAT -->|"history"| EVAL
    FEAT -->|"history"| FIT
    FEAT -->|"next session"| SVC
    REP --> SVC
    PKL --> SVC
    SENT <--> RSS
    API <-->|"/api/*"| UI
```

Training and live forecasting share the same data and feature code. News sentiment is shown for context and is not a model input. The live price in the header is a separate 5-minute Yahoo Finance quote fetched by `service.py`.

### Code layout

```
backend/engine/
  data.py       Yahoo Finance download + local cache (14 series, 2008->today)
  features.py   leakage-safe features (inputs for day t end before the t open)
  models.py     ridge + boosting gap model, quantile intervals, direction + range heads
  evaluate.py   expanding-window walk-forward, baselines, calibration, after-cost backtest
  levels.py     pivots, regime, gated trade plan
  sentiment.py  RSS news sentiment (context only)
  store.py      SQLite log of every forecast, scored after the session
  service.py    builds the live briefing
backend/api.py  FastAPI (/api/forecast, /post-open, /evaluation, /track-record, ...)
frontend/       Next.js 14 + Tailwind + lightweight-charts + recharts
```

## Honest results (walk-forward, 2013-2026, 3,366 test days)

| Metric | Result | Reference |
|---|---|---|
| Opening-gap direction | **73.2%** | always-gap-up 66.0%, US-futures beta baseline 72.9%; on gaps > 30 bps: 81.3% vs 68.8% |
| Gap MAE | 31.8 bps | zero-gap guess 39.2 bps |
| Day direction, confidence >= 60% | 67.0% (on 39% of days) | overall 59.8%, base rate 53.4% |
| Intraday direction after open | 52.4% | ~coin flip: no reliable edge |
| 80% gap interval coverage | 73.7% | slightly over-confident |

Most of the predictability is the overnight global move; the model adds a small, real edge over a simple baseline. Intraday direction is not predictable with these inputs, and the system says so rather than forcing a signal. Full tables and charts are on the **Performance** page; regenerate any time with `python backend/train.py`.

## What changed from v1

- Replaced the unvalidated multimodal "ACMI++" network and its US-stock checkpoint (48-51% accuracy, a coin flip) with a leakage-safe pipeline validated against baselines.
- Removed the manual prediction-overwrite endpoint/script, output clamping and formula-derived "probabilities".
- Dropped auth, Redis, user/watchlist/alert pages and the 10k-line legacy backend that were not part of forecasting.
- New trading-terminal UI: briefing, chart with forecast levels, performance, methodology.
- Reproducible: no hard-coded paths, one-command run, look-ahead tests.

## Limitations

- "GIFT Nifty" has no free data feed; S&P futures and other global closes are the overnight proxy. A real GIFT Nifty feed is the best next upgrade.
- Index open prices from Yahoo may differ from the official first tick; backtest figures are indicative.
- Accuracy has softened since 2024; monitor the live track record.
- Research project, not investment advice.
