"""
Data ingestion service for stock data.
Fetches OHLCV data from multiple sources with fallback strategy.
Priority: NSE India -> Yahoo Finance -> Alpha Vantage -> Cached/Fallback
"""
import asyncio
import time
from datetime import datetime, date, timedelta
from typing import List, Optional, Dict, Any
import yfinance as yf
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.models.stock import StockPrice
from app.core.redis import get_cache, set_cache
from app.services.indicators import compute_technical_indicators
from app.config import settings
import json
import aiohttp


# Configuration
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds
CACHE_TTL_REALTIME = 300  # 5 minutes for realtime data (increased from 2)
CACHE_TTL_HISTORICAL = 3600  # 1 hour for historical data
YAHOO_REQUEST_DELAY = 3  # 3 seconds between Yahoo requests
NSE_REQUEST_DELAY = 1  # 1 second between NSE requests

# Circuit breaker configuration
CIRCUIT_BREAKER = {
    "yahoo": {"failures": 0, "last_failure": None, "open_until": None},
    "nse": {"failures": 0, "last_failure": None, "open_until": None},
    "alpha_vantage": {"failures": 0, "last_failure": None, "open_until": None}
}
CIRCUIT_BREAKER_THRESHOLD = 3  # Open circuit after 3 failures
CIRCUIT_BREAKER_TIMEOUT = 300  # 5 minutes

# Rate limiting
LAST_REQUEST_TIME = {
    "yahoo": None,
    "nse": None,
    "alpha_vantage": None
}


def is_circuit_open(source: str) -> bool:
    """Check if circuit breaker is open for a source."""
    breaker = CIRCUIT_BREAKER.get(source)
    if not breaker or breaker["open_until"] is None:
        return False
    
    if datetime.now() > breaker["open_until"]:
        # Reset circuit breaker
        breaker["failures"] = 0
        breaker["open_until"] = None
        print(f"🔄 Circuit breaker for {source} reset")
        return False
    
    return True


def record_failure(source: str):
    """Record a failure for circuit breaker."""
    breaker = CIRCUIT_BREAKER.get(source)
    if not breaker:
        return
    
    breaker["failures"] += 1
    breaker["last_failure"] = datetime.now()
    
    if breaker["failures"] >= CIRCUIT_BREAKER_THRESHOLD:
        breaker["open_until"] = datetime.now() + timedelta(seconds=CIRCUIT_BREAKER_TIMEOUT)
        print(f"⚠️ Circuit breaker opened for {source} until {breaker['open_until']}")


def record_success(source: str):
    """Record a success to reset failure count."""
    breaker = CIRCUIT_BREAKER.get(source)
    if breaker:
        breaker["failures"] = 0
        breaker["open_until"] = None


async def rate_limit_delay(source: str):
    """Apply rate limiting delay based on last request time."""
    global LAST_REQUEST_TIME
    
    last_time = LAST_REQUEST_TIME.get(source)
    delay = YAHOO_REQUEST_DELAY if source == "yahoo" else NSE_REQUEST_DELAY
    
    if last_time:
        elapsed = (datetime.now() - last_time).total_seconds()
        if elapsed < delay:
            wait_time = delay - elapsed
            print(f"⏳ Rate limiting: waiting {wait_time:.1f}s before {source} request")
            await asyncio.sleep(wait_time)
    
    LAST_REQUEST_TIME[source] = datetime.now()


async def fetch_from_nse(symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
    """
    Fetch data from NSE India (primary source for Indian stocks).
    """
    if is_circuit_open("nse"):
        print("⚠️ NSE circuit breaker is open, skipping")
        return None
    
    try:
        await rate_limit_delay("nse")
        
        # Only works for NIFTY index
        if symbol != "^NSEI":
            return None
        
        from nsepython import index_history
        
        print(f"📊 Fetching {symbol} from NSE...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days + 30)
        
        loop = asyncio.get_event_loop()
        df = await loop.run_in_executor(
            None,
            lambda: index_history(
                symbol="NIFTY 50",
                start_date=start_date.strftime("%d-%m-%Y"),
                end_date=end_date.strftime("%d-%m-%Y")
            )
        )
        
        if df is None or df.empty:
            record_failure("nse")
            return None
        
        # Rename columns
        df = df.rename(columns={
            'HistoricalDate': 'Date',
            'OPEN': 'Open',
            'HIGH': 'High',
            'LOW': 'Low',
            'CLOSE': 'Close',
            'VOLUME': 'Volume'
        })
        
        # Parse dates
        try:
            df['Date'] = pd.to_datetime(df['Date'], format='%d-%b-%Y')
        except:
            try:
                df['Date'] = pd.to_datetime(df['Date'], format='%d %b %Y')
            except:
                df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=True)
        
        df = df.set_index('Date')
        df = df.sort_index()
        
        # Add Adj Close if not present
        if 'Adj Close' not in df.columns:
            df['Adj Close'] = df['Close']
        
        record_success("nse")
        print(f"✅ NSE: Fetched {len(df)} days for {symbol}")
        return df
        
    except Exception as e:
        print(f"❌ NSE fetch failed: {str(e)}")
        record_failure("nse")
        return None


async def fetch_from_yahoo(symbol: str, days: int = 365) -> Optional[pd.DataFrame]:
    """
    Fetch data from Yahoo Finance (backup source with rate limiting).
    """
    if is_circuit_open("yahoo"):
        print("⚠️ Yahoo Finance circuit breaker is open, skipping")
        return None
    
    try:
        await rate_limit_delay("yahoo")
        
        print(f"📊 Fetching {symbol} from Yahoo Finance...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days + 30)
        
        loop = asyncio.get_event_loop()
        
        # Use yfinance with retry
        for attempt in range(MAX_RETRIES):
            try:
                df = await loop.run_in_executor(
                    None,
                    lambda: yf.download(
                        symbol,
                        start=start_date.strftime('%Y-%m-%d'),
                        end=end_date.strftime('%Y-%m-%d'),
                        progress=False
                    )
                )
                
                if not df.empty:
                    # Fix for yfinance MultiIndex columns for single ticker
                    if isinstance(df.columns, pd.MultiIndex):
                        try:
                            # Try to select the symbol level if it exists
                            df = df.xs(symbol, axis=1, level=1)
                        except KeyError:
                            # Or just drop the second level
                            df = df.droplevel(1, axis=1)
                    
                    record_success("yahoo")
                    print(f"✅ Yahoo: Fetched {len(df)} days for {symbol}")
                    return df
                    
            except Exception as e:
                error_msg = str(e)
                
                # Check for rate limiting
                if "429" in error_msg or "Too Many Requests" in error_msg:
                    print(f"⚠️ Yahoo rate limited (attempt {attempt + 1}/{MAX_RETRIES})")
                    if attempt < MAX_RETRIES - 1:
                        wait_time = RETRY_DELAY * (2 ** attempt)
                        print(f"⏳ Waiting {wait_time}s before retry...")
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        record_failure("yahoo")
                        return None
                else:
                    raise e
        
        record_failure("yahoo")
        return None
        
    except Exception as e:
        print(f"❌ Yahoo fetch failed: {str(e)}")
        record_failure("yahoo")
        return None


async def fetch_from_alpha_vantage(symbol: str) -> Optional[Dict[str, Any]]:
    """
    Fetch real-time price from Alpha Vantage (backup for Yahoo Finance).
    Free tier: 25 requests/day, 5 requests/minute.
    """
    if is_circuit_open("alpha_vantage"):
        print("⚠️ Alpha Vantage circuit breaker is open, skipping")
        return None
    
    if not settings.alpha_vantage_api_key:
        print("⚠️ Alpha Vantage API key not configured")
        return None
    
    try:
        await rate_limit_delay("alpha_vantage")
        
        # Map our symbols to Alpha Vantage format
        # NIFTY 50 is available as an ETF tracking it
        av_symbol = symbol
        if symbol == "^NSEI":
            # Use NIFTY 50 ETF or BSE index as proxy
            av_symbol = "NSEI.BSE"  # Try BSE index
        
        url = (
            f"https://www.alphavantage.co/query"
            f"?function=GLOBAL_QUOTE"
            f"&symbol={av_symbol}"
            f"&apikey={settings.alpha_vantage_api_key}"
        )
        
        print(f"📊 Fetching {symbol} from Alpha Vantage...")
        
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=15) as response:
                if response.status != 200:
                    print(f"❌ Alpha Vantage HTTP error: {response.status}")
                    record_failure("alpha_vantage")
                    return None
                
                data = await response.json()
        
        # Check for API errors
        if "Error Message" in data or "Note" in data:
            error_msg = data.get("Error Message") or data.get("Note", "Rate limit")
            print(f"⚠️ Alpha Vantage API: {error_msg}")
            record_failure("alpha_vantage")
            return None
        
        quote = data.get("Global Quote", {})
        if not quote:
            print("⚠️ Alpha Vantage: No data returned")
            record_failure("alpha_vantage")
            return None
        
        # Parse the response
        current_price = float(quote.get("05. price", 0))
        previous_close = float(quote.get("08. previous close", 0))
        
        if current_price == 0:
            record_failure("alpha_vantage")
            return None
        
        record_success("alpha_vantage")
        print(f"✅ Alpha Vantage: Got price {current_price} for {symbol}")
        
        return {
            "symbol": symbol,
            "price": current_price,
            "previous_close": previous_close or current_price,
            "change": float(quote.get("09. change", 0)),
            "change_pct": float(quote.get("10. change percent", "0").replace("%", "")),
            "high": float(quote.get("03. high", current_price)),
            "low": float(quote.get("04. low", current_price)),
            "open": float(quote.get("02. open", current_price)),
            "volume": int(quote.get("06. volume", 0)),
            "timestamp": datetime.now().isoformat(),
            "source": "alpha_vantage"
        }
        
    except asyncio.TimeoutError:
        print("❌ Alpha Vantage request timed out")
        record_failure("alpha_vantage")
        return None
    except Exception as e:
        print(f"❌ Alpha Vantage fetch failed: {str(e)}")
        record_failure("alpha_vantage")
        return None


async def fetch_stock_data(
    symbol: str,
    days: int,
    db: AsyncSession,
    force_refresh: bool = False
) -> List[StockPrice]:
    """
    Fetch historical OHLCV data using multi-source strategy.
    Priority: NSE India -> Yahoo Finance -> Cached data
    
    Args:
        symbol: Stock symbol (e.g., ^NSEI, RELIANCE.NS)
        days: Number of days of history to fetch
        db: Database session
        force_refresh: If True, delete existing data and refetch
    
    Returns:
        List of StockPrice objects
    """
    # Check cache first (unless forcing refresh)
    if not force_refresh:
        cache_key = f"stock_data:{symbol}:{days}"
        cached = await get_cache(cache_key)
        if cached:
            print(f"📦 Using cached data for {symbol}")
            return []  # Data already in DB
    
    # Delete existing data if refreshing
    if force_refresh:
        await db.execute(delete(StockPrice).where(StockPrice.symbol == symbol))
        await db.commit()
        print(f"🗑️ Cleared existing data for {symbol}")
    
    # Multi-source fetching strategy
    df = None
    
    # Skip NSE as it frequently hangs and times out
    # Try Yahoo Finance directly
    df = await fetch_from_yahoo(symbol, days)
    
    # If still no data, return empty
    if df is None or df.empty:
        print(f"❌ Could not fetch data for {symbol} from any source")
        return []
    
    # Convert to StockPrice objects
    prices = []
    for idx, row in df.iterrows():
        price_date = idx.date() if hasattr(idx, 'date') else idx
        
        # Check if already exists
        existing = await db.execute(
            select(StockPrice).where(
                StockPrice.symbol == symbol,
                StockPrice.date == price_date
            )
        )
        if existing.scalar_one_or_none():
            continue
        
        price = StockPrice(
            symbol=symbol,
            date=price_date,
            open=float(row['Open']),
            high=float(row['High']),
            low=float(row['Low']),
            close=float(row['Close']),
            volume=float(row['Volume']) if 'Volume' in row and pd.notna(row['Volume']) else 0,
            adj_close=float(row.get('Adj Close', row['Close'])),
        )
        db.add(price)
        prices.append(price)
    
    await db.commit()
    
    # Update cache
    await set_cache(f"stock_data:{symbol}:{days}", "1", expire=CACHE_TTL_HISTORICAL)
    
    print(f"✅ Stored {len(prices)} new price records for {symbol}")
    
    # Compute technical indicators for the new data
    try:
        print(f"🔄 Computing technical indicators for {symbol}...")
        indicators = await compute_technical_indicators(symbol, db)
        print(f"✅ Computed {len(indicators)} technical indicator records")
    except Exception as e:
        print(f"❌ Error computing indicators for {symbol}: {e}")
        
    return prices


async def get_realtime_price_from_nse(symbol: str) -> Optional[Dict[str, Any]]:
    """Get realtime price from NSE."""
    if is_circuit_open("nse"):
        return None
    
    try:
        if symbol != "^NSEI":
            return None
        
        await rate_limit_delay("nse")
        
        from nsepython import nse_quote_ltp
        
        loop = asyncio.get_event_loop()
        price = await loop.run_in_executor(
            None,
            lambda: nse_quote_ltp("NIFTY 50")
        )
        
        if price:
            record_success("nse")
            return {
                "symbol": symbol,
                "price": float(price),
                "source": "nse"
            }
        
        record_failure("nse")
        return None
        
    except Exception as e:
        print(f"❌ NSE realtime fetch failed: {str(e)}")
        record_failure("nse")
        return None


async def get_realtime_price(symbol: str) -> dict:
    """
    Get real-time price for a symbol with multi-source fallback.
    Priority: Cache -> NSE -> Yahoo Finance -> Fallback
    """
    # Check cache (5 minute TTL to reduce API calls)
    cache_key = f"realtime:{symbol}"
    cached = await get_cache(cache_key)
    if cached:
        print(f"📦 Using cached realtime price for {symbol}")
        return json.loads(cached)
    
    # Try NSE first for NIFTY - COMMENTED OUT to prioritize Yahoo which has High/Low/Volume
    # nse_data = await get_realtime_price_from_nse(symbol)
    # if nse_data:
    #     # Get more details from database for previous close
    #     # For now, just use the price
    #     price_data = {
    #         "symbol": symbol,
    #         "price": nse_data["price"],
    #         "previous_close": nse_data["price"],  # Would need historical data
    #         "change": 0,
    #         "change_pct": 0,
    #         "high": nse_data["price"],
    #         "low": nse_data["price"],
    #         "open": nse_data["price"],
    #         "volume": 0,
    #         "timestamp": datetime.now().isoformat(),
    #         "source": "nse"
    #     }
    #     await set_cache(cache_key, json.dumps(price_data), expire=CACHE_TTL_REALTIME)
    #     return price_data
    
    # Fallback to Yahoo Finance with retry logic
    if is_circuit_open("yahoo"):
        print("⚠️ Yahoo circuit breaker open, using fallback data")
        return get_fallback_price_data(symbol)
    
    loop = asyncio.get_event_loop()
    
    for attempt in range(MAX_RETRIES):
        try:
            await rate_limit_delay("yahoo")
            
            ticker = await loop.run_in_executor(None, lambda: yf.Ticker(symbol))
            
            # Try fast_info first (fewer API calls)
            try:
                fast_info = await loop.run_in_executor(None, lambda: ticker.fast_info)
                current_price = getattr(fast_info, 'last_price', None)
                previous_close = getattr(fast_info, 'previous_close', None)
                
                if current_price:
                    # Fetch additional metrics from fast_info
                    day_high = getattr(fast_info, 'day_high', current_price)
                    day_low = getattr(fast_info, 'day_low', current_price)
                    day_open = getattr(fast_info, 'open', current_price)
                    volume = getattr(fast_info, 'last_volume', 0) or 0

                    # fast_info.last_volume returns 0 for index symbols (^NSEI).
                    # Fall back to a 1-day bar download which has the actual Volume column.
                    if volume == 0:
                        try:
                            today_bar = await loop.run_in_executor(
                                None,
                                lambda: yf.download(
                                    symbol, period="5d", interval="1d",
                                    progress=False, auto_adjust=True
                                )
                            )
                            if not today_bar.empty:
                                if isinstance(today_bar.columns, pd.MultiIndex):
                                    try:
                                        today_bar = today_bar.xs(symbol, axis=1, level=1)
                                    except KeyError:
                                        today_bar = today_bar.droplevel(1, axis=1)
                                today_bar.columns = [c.lower() for c in today_bar.columns]
                                if 'volume' in today_bar.columns:
                                    vol_val = today_bar['volume'].iloc[-1]
                                    if pd.notna(vol_val):
                                        volume = int(vol_val)
                        except Exception as vol_err:
                            print(f"[WARN] Volume fallback failed for {symbol}: {vol_err}")

                    price_data = {
                        "symbol": symbol,
                        "price": current_price,
                        "previous_close": previous_close or current_price,
                        "change": (current_price - previous_close) if previous_close else 0,
                        "change_pct": ((current_price - previous_close) / previous_close * 100) if previous_close else 0,
                        "high": day_high,
                        "low": day_low,
                        "open": day_open,
                        "volume": volume,
                        "timestamp": datetime.now().isoformat(),
                        "source": "yahoo_fast"
                    }
                    
                    record_success("yahoo")
                    await set_cache(cache_key, json.dumps(price_data), expire=CACHE_TTL_REALTIME)
                    return price_data
                    
            except Exception:
                # Fallback to info (more API calls but more data)
                info = await loop.run_in_executor(None, lambda: ticker.info)
                
                current_price = info.get('regularMarketPrice') or info.get('currentPrice') or info.get('previousClose')
                previous_close = info.get('previousClose') or info.get('regularMarketPreviousClose')
                
                if current_price:
                    price_data = {
                        "symbol": symbol,
                        "price": current_price,
                        "previous_close": previous_close or current_price,
                        "change": (current_price - previous_close) if previous_close else 0,
                        "change_pct": ((current_price - previous_close) / previous_close * 100) if previous_close else 0,
                        "high": info.get('dayHigh') or info.get('regularMarketDayHigh') or current_price,
                        "low": info.get('dayLow') or info.get('regularMarketDayLow') or current_price,
                        "open": info.get('open') or info.get('regularMarketOpen') or current_price,
                        "volume": info.get('volume') or info.get('regularMarketVolume') or 0,
                        "timestamp": datetime.now().isoformat(),
                        "source": "yahoo_info"
                    }
                    
                    record_success("yahoo")
                    await set_cache(cache_key, json.dumps(price_data), expire=CACHE_TTL_REALTIME)
                    return price_data
                
        except Exception as e:
            error_msg = str(e)
            
            if "429" in error_msg or "Too Many Requests" in error_msg:
                print(f"⚠️ Yahoo rate limited (attempt {attempt + 1}/{MAX_RETRIES})")
                if attempt < MAX_RETRIES - 1:
                    wait_time = RETRY_DELAY * (2 ** attempt)
                    print(f"⏳ Waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                else:
                    record_failure("yahoo")
                    break
            else:
                print(f"❌ Yahoo realtime fetch failed: {error_msg}")
                record_failure("yahoo")
                break
    
    # Try Alpha Vantage as backup
    alpha_data = await fetch_from_alpha_vantage(symbol)
    if alpha_data:
        await set_cache(cache_key, json.dumps(alpha_data), expire=CACHE_TTL_REALTIME)
        return alpha_data
    
    # Use database's last known price as graceful fallback
    print(f"⚠️ All APIs failed for {symbol}, using database cache")
    db_fallback = await get_db_cached_price(symbol)
    if db_fallback:
        await set_cache(cache_key, json.dumps(db_fallback), expire=60)  # Short cache
        return db_fallback
    
    # Last resort: return unavailable status (frontend should handle gracefully)
    print(f"❌ No data available for {symbol}")
    return get_unavailable_price_data(symbol)


async def get_db_cached_price(symbol: str) -> Optional[dict]:
    """Get last known price from database when APIs fail."""
    try:
        from app.core.database import get_db
        from sqlalchemy import select
        
        # Import here to avoid circular imports
        async for db in get_db():
            result = await db.execute(
                select(StockPrice)
                .where(StockPrice.symbol == symbol)
                .order_by(StockPrice.date.desc())
                .limit(1)
            )
            price = result.scalar_one_or_none()
            
            if price:
                return {
                    "symbol": symbol,
                    "price": price.close,
                    "previous_close": price.close,
                    "change": 0.0,
                    "change_pct": 0.0,
                    "high": price.high,
                    "low": price.low,
                    "open": price.open,
                    "volume": price.volume or 0,
                    "timestamp": datetime.now().isoformat(),
                    "source": "database_cache",
                    "cache_date": price.date.isoformat(),
                    "is_cached": True
                }
            break
    except Exception as e:
        print(f"⚠️ DB cache lookup failed: {e}")
    
    return None


def get_unavailable_price_data(symbol: str) -> dict:
    """Return unavailable status when all sources fail (no fake data)."""
    return {
        "symbol": symbol,
        "price": None,
        "previous_close": None,
        "change": None,
        "change_pct": None,
        "high": None,
        "low": None,
        "open": None,
        "volume": None,
        "timestamp": datetime.now().isoformat(),
        "source": "unavailable",
        "error": "All data sources temporarily unavailable",
        "is_unavailable": True
    }


# Keep old function name for compatibility but mark as deprecated
def get_fallback_price_data(symbol: str) -> dict:
    """DEPRECATED: Use get_unavailable_price_data instead."""
    return get_unavailable_price_data(symbol)


async def fetch_nifty50_constituents(db: AsyncSession):
    """Fetch data for all NIFTY 50 constituent stocks."""
    constituents = [
        "^NSEI",  # NIFTY 50 Index
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
        "HINDUNILVR.NS", "BHARTIARTL.NS", "SBIN.NS", "BAJFINANCE.NS", "ITC.NS",
    ]
    
    for symbol in constituents:
        try:
            print(f"\n📊 Processing {symbol}...")
            await fetch_stock_data(symbol, 365, db)
            # Add delay between constituents to avoid rate limiting
            await asyncio.sleep(2)
        except Exception as e:
            print(f"❌ Error fetching {symbol}: {e}")
            continue
