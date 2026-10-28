"""FastAPI app.   Run:  uvicorn api:app --app-dir backend --port 8000"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from engine import service  # noqa: E402
from engine.config import ARTIFACT_DIR  # noqa: E402

app = FastAPI(title="NIFTY 50 Pre-Market Forecast API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                   allow_methods=["*"], allow_headers=["*"])


def _guard(fn, *a, **k):
    try:
        return fn(*a, **k)
    except FileNotFoundError:
        raise HTTPException(503, "Model not trained yet. Run: python backend/train.py")
    except Exception as exc:  # surface a readable error to the UI
        raise HTTPException(500, f"{type(exc).__name__}: {exc}")


@app.get("/api/health")
def health():
    return {"ok": True, "model_ready": (ARTIFACT_DIR / "forecaster.pkl").exists()}


@app.get("/api/forecast")
def forecast(refresh: bool = False):
    return _guard(service.build_forecast, refresh)


@app.get("/api/post-open")
def post_open(open_price: float = Query(..., gt=1000)):
    return _guard(service.post_open, open_price)


@app.get("/api/quote")
def quote():
    return _guard(service.quote)


@app.get("/api/candles")
def candles(days: int = Query(250, ge=20, le=1500)):
    return _guard(service.candles, days)


@app.get("/api/news")
def news():
    return _guard(service.news)


@app.get("/api/evaluation")
def evaluation():
    return {"report": _guard(service.evaluation), "equity": _guard(service.equity_curves),
            "history": _guard(service.history, 120)}


@app.get("/api/track-record")
def track_record():
    return _guard(service.track_record)
