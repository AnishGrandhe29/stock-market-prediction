"""Live news sentiment from public RSS feeds (context only, not a model input:
there is no point-in-time headline history to train on without lookahead)."""
from __future__ import annotations

import re
import time
from urllib.parse import quote

import feedparser

QUERIES = ["Nifty 50", "Sensex", "RBI policy India", "FII DII India markets", "India stock market"]
_TTL = 15 * 60
_cache: dict = {"t": 0, "v": None}

POS = {"surge", "rally", "gain", "gains", "jump", "jumps", "rise", "rises", "high", "record", "bull", "bullish",
       "up", "upbeat", "strong", "growth", "buying", "inflow", "inflows", "beat", "beats", "optimism", "recovery",
       "rebound", "boost", "positive", "cut", "easing", "soar", "soars", "climb", "climbs"}
NEG = {"fall", "falls", "drop", "drops", "slump", "crash", "plunge", "plunges", "tumble", "tumbles", "bear",
       "bearish", "down", "weak", "weakness", "selling", "outflow", "outflows", "miss", "misses", "fear", "fears",
       "war", "tariff", "tariffs", "inflation", "loss", "losses", "sell-off", "selloff", "decline", "declines",
       "negative", "hike", "slide", "slides", "risk", "concern", "concerns", "volatile", "panic"}


def score(text: str) -> float:
    words = re.findall(r"[a-z\-]+", text.lower())
    p, n = sum(w in POS for w in words), sum(w in NEG for w in words)
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def fetch_news(max_items: int = 25) -> dict:
    if _cache["v"] and time.time() - _cache["t"] < _TTL:
        return _cache["v"]
    items, seen = [], set()
    for q in QUERIES:
        url = f"https://news.google.com/rss/search?q={quote(q)}+when:1d&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue
        for e in feed.entries[:8]:
            title = re.sub(r"\s+-\s+[^-]+$", "", e.get("title", "")).strip()
            if title and title not in seen:
                seen.add(title)
                items.append({"title": title, "source": e.get("source", {}).get("title", ""),
                              "published": e.get("published", ""), "link": e.get("link", ""),
                              "score": score(title)})
    items = items[:max_items]
    scores = [i["score"] for i in items if i["score"] != 0]
    overall = sum(scores) / len(scores) if scores else 0.0
    label = "Bullish" if overall > 0.15 else "Bearish" if overall < -0.15 else "Neutral"
    result = {"score": overall, "label": label, "n": len(items),
              "n_pos": sum(i["score"] > 0 for i in items), "n_neg": sum(i["score"] < 0 for i in items),
              "headlines": items}
    if items:
        _cache.update(t=time.time(), v=result)
    return result
