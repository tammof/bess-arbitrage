from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from entsoe import EntsoePandasClient

logger = logging.getLogger(__name__)

import os as _os

CACHE_DIR = Path(_os.environ.get("BESS_CACHE_DIR", Path(__file__).parent / "cache"))
TIMEZONE = "Europe/Berlin"

# Bidding zone split: DE-AT-LU until 2018-09-30, then DE-LU
_SPLIT_DATE = pd.Timestamp("2018-10-01", tz=TIMEZONE)


def _zone_for_date(dt: pd.Timestamp) -> str:
    return "DE_LU" if dt >= _SPLIT_DATE else "DE_AT_LU"


def _fetch_with_retry(
    query_fn: Callable[[str, pd.Timestamp, pd.Timestamp], pd.Series],
    zone: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    label: str = "prices",
    max_retries: int = 3,
) -> pd.Series:
    for attempt in range(max_retries):
        try:
            return query_fn(zone, start, end)
        except Exception as e:
            if attempt < max_retries - 1 and ("429" in str(e) or "500" in str(e) or "503" in str(e)):
                wait = 2 ** (attempt + 1)
                logger.warning("ENTSO-E %s request failed (%s), retrying in %ds...", label, e, wait)
                time.sleep(wait)
            else:
                raise


def fetch_prices(
    api_key: str,
    year: int,
    lookback_days: int = 60,
    force_refresh: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.Series:
    """Fetch hourly Day-Ahead prices for a date range with monthly caching.

    Only fetches the months needed for the requested range (+ lookback).
    Each month is cached individually so subsequent requests reuse them.

    Returns a pandas Series with tz-aware DatetimeIndex (Europe/Berlin)
    and values in EUR/MWh.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Determine actual time range needed
    if start_date is not None:
        sim_start = pd.Timestamp(start_date, tz=TIMEZONE)
    else:
        sim_start = pd.Timestamp(f"{year}-01-01", tz=TIMEZONE)
    if end_date is not None:
        sim_end = pd.Timestamp(end_date, tz=TIMEZONE) + pd.Timedelta(days=1)
    else:
        sim_end = pd.Timestamp(f"{year + 1}-01-01", tz=TIMEZONE)

    # Include lookback period for forecast history
    fetch_start = sim_start - pd.Timedelta(days=lookback_days)
    fetch_end = sim_end

    # Build list of months to cover
    month_starts = pd.date_range(
        fetch_start.normalize().replace(day=1), fetch_end.normalize(),
        freq="MS", tz=TIMEZONE,
    )

    logger.info("fetch_prices called: start_date=%s end_date=%s force_refresh=%s months=%d cache_dir=%s",
                 start_date, end_date, force_refresh, len(month_starts), CACHE_DIR)

    client = None
    parts: list[pd.Series] = []

    for m_start in month_starts:
        m_end = m_start + pd.DateOffset(months=1)
        cache_key = f"da_prices_{m_start.year}-{m_start.month:02d}.parquet"
        cache_file = CACHE_DIR / cache_key

        logger.debug("Month %s: cache_file=%s exists=%s force_refresh=%s",
                     cache_key, cache_file, cache_file.exists(), force_refresh)

        if cache_file.exists() and not force_refresh:
            logger.info("Cache hit: %s", cache_key)
            df = pd.read_parquet(cache_file)
            series = df["price_eur_mwh"]
            series.index = pd.DatetimeIndex(series.index).tz_convert(TIMEZONE)
            parts.append(series)
            continue

        # Lazy-init client
        if client is None:
            client = EntsoePandasClient(api_key=api_key)
        query_fn = lambda zone, s, e: client.query_day_ahead_prices(zone, start=s, end=e)
        zone = _zone_for_date(m_start)

        logger.info("Fetching %s da_prices: %s to %s", zone, m_start, m_end)
        try:
            chunk = _fetch_with_retry(query_fn, zone, m_start, m_end, "da_prices")
            # Resample to hourly if needed
            if _infer_resolution_minutes(chunk) < 60:
                chunk = chunk.resample("h").mean()
            # Fill NaNs
            if chunk.isna().any():
                chunk = chunk.ffill()
            # Cache this month
            chunk.to_frame("price_eur_mwh").to_parquet(cache_file)
            logger.info("Cached %s", cache_key)
            parts.append(chunk)
        except Exception as e:
            logger.warning("Month %s failed: %s", m_start.strftime("%Y-%m"), e)

    if not parts:
        raise RuntimeError(f"Keine DA-Preise abrufbar für {fetch_start.date()} – {fetch_end.date()}")

    prices = pd.concat(parts).sort_index()
    prices = prices[~prices.index.duplicated(keep="first")]

    return prices


def fetch_ida_prices(
    api_key: str,
    year: int,
    sequence: int = 1,
    force_refresh: bool = False,
) -> pd.Series:
    """Fetch hourly Intraday Auction prices for a full year.

    Parameters
    ----------
    api_key : ENTSO-E API key
    year : calendar year
    sequence : IDA auction sequence (1, 2, or 3)
    force_refresh : bypass parquet cache

    Returns a pandas Series with tz-aware DatetimeIndex (Europe/Berlin)
    and values in EUR/MWh.  Returns an empty Series if no data is available.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"ida{sequence}_prices_{year}.parquet"

    if cache_file.exists() and not force_refresh:
        logger.info("Loading cached ida%d_prices from %s", sequence, cache_file)
        df = pd.read_parquet(cache_file)
        series = df["price_eur_mwh"]
        series.index = pd.DatetimeIndex(series.index).tz_convert(TIMEZONE)
        return series

    client = EntsoePandasClient(api_key=api_key)
    start = pd.Timestamp(f"{year}-01-01", tz=TIMEZONE)
    end = pd.Timestamp(f"{year + 1}-01-01", tz=TIMEZONE)
    zone = _zone_for_date(start)

    logger.info("Fetching %s IDA%d prices: %s to %s", zone, sequence, start, end)
    try:
        prices = _fetch_with_retry(
            lambda z, s, e: client.query_intraday_prices(z, start=s, end=e, sequence=sequence),
            zone, start, end,
            label=f"ida{sequence}_prices",
        )
    except Exception as e:
        # IDA data is not available for all years/periods
        if "NoMatchingDataError" in type(e).__name__ or "No matching data" in str(e):
            logger.warning("No IDA%d data available for %d: %s", sequence, year, e)
            return pd.Series(dtype=float)
        raise

    prices = prices[~prices.index.duplicated(keep="first")]

    # Resample to hourly if sub-hourly
    if _infer_resolution_minutes(prices) < 60:
        logger.info("Resampling ida%d_prices from sub-hourly to hourly (mean)", sequence)
        prices = prices.resample("h").mean()

    # Forward-fill NaNs
    nan_count = prices.isna().sum()
    if nan_count > 0:
        logger.warning("%d NaN values in ida%d_prices, forward-filling", nan_count, sequence)
        prices = prices.ffill()

    # Cache
    prices.to_frame("price_eur_mwh").to_parquet(cache_file)
    logger.info("Cached ida%d_prices to %s", sequence, cache_file)

    return prices


def _infer_resolution_minutes(series: pd.Series) -> int:
    if len(series) < 2:
        return 60
    diffs = series.index.to_series().diff().dropna()
    median_minutes = diffs.dt.total_seconds().median() / 60
    return int(round(median_minutes))


def _is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
