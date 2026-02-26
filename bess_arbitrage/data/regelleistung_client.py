from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent / "cache"

_BASE_URL = "https://www.regelleistung.net/apps/cpp-publisher/api/v2/tenders/files"

# Map PRODUCT strings like POS_00_04 to block index 0-5
_BLOCK_HOURS = {
    0: (0, 4),
    1: (4, 8),
    2: (8, 12),
    3: (12, 16),
    4: (16, 20),
    5: (20, 24),
}

_PRODUCT_BLOCK = {
    "POS_00_04": 0, "NEG_00_04": 0,
    "POS_04_08": 1, "NEG_04_08": 1,
    "POS_08_12": 2, "NEG_08_12": 2,
    "POS_12_16": 3, "NEG_12_16": 3,
    "POS_16_20": 4, "NEG_16_20": 4,
    "POS_20_24": 5, "NEG_20_24": 5,
}


def fetch_afrr_capacity_prices(
    year: int, force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch aFRR capacity (Leistungspreis) results from regelleistung.net.

    Returns DataFrame with columns: date, block (0-5),
    pos_price_eur_mw_h, neg_price_eur_mw_h.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"afrr_capacity_{year}.parquet"

    if cache_file.exists() and not force_refresh:
        logger.info("Loading cached aFRR capacity prices from %s", cache_file)
        return pd.read_parquet(cache_file)

    url = (
        f"{_BASE_URL}/RESULT_OVERVIEW_CAPACITY_MARKET_aFRR_"
        f"{year}-01-01_{year}-12-31.xlsx"
    )
    logger.info("Fetching aFRR capacity prices: %s", url)
    df_raw = pd.read_excel(url, engine="openpyxl")

    # Normalise column names: strip whitespace and use upper case
    df_raw.columns = [c.strip() for c in df_raw.columns]

    # Find the date column
    date_col = _find_column(df_raw, ["DATE_FROM", "DELIVERY_DATE"])
    product_col = _find_column(df_raw, ["PRODUCT"])
    price_col = _find_column(df_raw, ["GERMANY_MARGINAL_CAPACITY_PRICE"])

    records: list[dict] = []
    for _, row in df_raw.iterrows():
        product = str(row[product_col]).strip().upper()
        if product not in _PRODUCT_BLOCK:
            continue

        block = _PRODUCT_BLOCK[product]
        direction = "pos" if product.startswith("POS") else "neg"
        price = float(row[price_col]) if pd.notna(row[price_col]) else 0.0
        date = pd.Timestamp(row[date_col]).normalize()

        records.append({
            "date": date,
            "block": block,
            "direction": direction,
            "price": price,
        })

    df_long = pd.DataFrame(records)
    if df_long.empty:
        logger.warning("No aFRR capacity data parsed for %d", year)
        return pd.DataFrame(columns=["date", "block", "pos_price_eur_mw_h", "neg_price_eur_mw_h"])

    # Pivot: one row per (date, block) with pos + neg prices
    df_pivot = df_long.pivot_table(
        index=["date", "block"],
        columns="direction",
        values="price",
        aggfunc="first",
    ).reset_index()

    df_pivot.columns.name = None
    df_pivot = df_pivot.rename(columns={
        "pos": "pos_price_eur_mw_h",
        "neg": "neg_price_eur_mw_h",
    })
    for col in ["pos_price_eur_mw_h", "neg_price_eur_mw_h"]:
        if col not in df_pivot.columns:
            df_pivot[col] = 0.0
    df_pivot = df_pivot.fillna(0.0)

    df_pivot.to_parquet(cache_file, index=False)
    logger.info("Cached aFRR capacity prices to %s (%d rows)", cache_file, len(df_pivot))
    return df_pivot


def fetch_afrr_energy_prices(
    api_key: str, year: int, force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch aFRR activation (energy) prices from ENTSO-E Transparency Platform.

    Uses actual PICASSO settlement prices (15-min, resampled to hourly).
    Periods without activation get price 0.

    Returns DataFrame with columns: datetime (tz-aware Europe/Berlin),
    pos_energy_price_eur_mwh, neg_energy_price_eur_mwh.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"afrr_energy_{year}.parquet"

    if cache_file.exists() and not force_refresh:
        logger.info("Loading cached aFRR energy prices from %s", cache_file)
        df = pd.read_parquet(cache_file)
        df["datetime"] = pd.DatetimeIndex(df["datetime"]).tz_convert("Europe/Berlin")
        return df

    from entsoe import EntsoePandasClient

    client = EntsoePandasClient(api_key=api_key)
    tz = "Europe/Berlin"
    # German TSO area code for balancing data
    area = "10YDE-VE-------2"

    start = pd.Timestamp(f"{year}-01-01", tz=tz)
    end = pd.Timestamp(f"{year + 1}-01-01", tz=tz)

    # Fetch in monthly chunks to avoid ENTSO-E gateway timeouts
    # Stop early if a month fails (future months won't have data)
    chunks: list[pd.DataFrame] = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.DateOffset(months=1), end)
        logger.info("Fetching aFRR energy prices: %s to %s", chunk_start, chunk_end)
        try:
            chunk = _fetch_with_retry(
                lambda zone, s, e: client.query_activated_balancing_energy_prices(zone, start=s, end=e),
                area, chunk_start, chunk_end, label="aFRR energy",
            )
            chunks.append(chunk)
        except Exception as e:
            logger.warning("No aFRR energy data for %s to %s: %s — stopping early", chunk_start, chunk_end, e)
            break
        chunk_start = chunk_end

    if not chunks:
        logger.warning("No aFRR energy data available for %d", year)
        full_index = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h", tz=tz)
        result = pd.DataFrame({
            "datetime": full_index,
            "pos_energy_price_eur_mwh": 0.0,
            "neg_energy_price_eur_mwh": 0.0,
        })
        result.to_parquet(cache_file, index=False)
        return result

    raw = pd.concat(chunks)
    raw = raw[~raw.index.duplicated(keep="first")].sort_index()

    # Filter to aFRR only (exclude mFRR etc.)
    if "ReserveType" in raw.columns:
        raw = raw[raw["ReserveType"].str.contains("aFRR", case=False, na=False)]

    raw["Price"] = pd.to_numeric(raw["Price"], errors="coerce").fillna(0.0)

    # Separate Up (positive) and Down (negative)
    up = raw[raw["Direction"].str.contains("Up", case=False, na=False)]["Price"]
    down = raw[raw["Direction"].str.contains("Down", case=False, na=False)]["Price"]

    # Build hourly index covering the full year
    full_index = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h", tz=tz)

    # Resample 15-min → hourly (mean), align to full year index, fill gaps with 0
    pos_hourly = up.resample("h").mean().reindex(full_index).fillna(0.0)
    neg_hourly = down.resample("h").mean().reindex(full_index).fillna(0.0)

    result = pd.DataFrame({
        "datetime": full_index,
        "pos_energy_price_eur_mwh": pos_hourly.values,
        "neg_energy_price_eur_mwh": neg_hourly.values,
    })

    logger.info(
        "aFRR energy prices: pos Ø %.1f EUR/MWh, neg Ø %.1f EUR/MWh",
        result["pos_energy_price_eur_mwh"].mean(),
        result["neg_energy_price_eur_mwh"].mean(),
    )

    result.to_parquet(cache_file, index=False)
    logger.info("Cached aFRR energy prices to %s (%d rows)", cache_file, len(result))
    return result


def _fetch_with_retry(query_fn, zone, start, end, label="data", max_retries=3):
    """Retry wrapper for ENTSO-E API calls."""
    import time
    for attempt in range(max_retries):
        try:
            return query_fn(zone, start, end)
        except Exception as e:
            if attempt < max_retries - 1 and ("429" in str(e) or "500" in str(e)):
                wait = 2 ** (attempt + 1)
                logger.warning("ENTSO-E %s request failed (%s), retrying in %ds...", label, e, wait)
                time.sleep(wait)
            else:
                raise


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """Find a column by substring match (case-insensitive)."""
    for col in df.columns:
        col_upper = col.upper()
        for cand in candidates:
            if cand.upper() in col_upper:
                return col
    raise KeyError(f"Could not find column matching {candidates} in {list(df.columns)}")
