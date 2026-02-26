from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AFRRConfig, BatteryParams, ForecastConfig, ThreeMarketConfig
from .forecast import PriceForecaster, create_forecaster
from .optimizer_3market import ThreeMarketOptimizer, ThreeMarketResult, generate_idc_prices
from .strategy import (
    CoOptDispatchResult,
    DispatchStrategy,
    LPCoOptimizedStrategy,
    LPDispatchStrategy,
)

logger = logging.getLogger(__name__)


@dataclass
class SimulationResult:
    params: BatteryParams
    forecast_config: ForecastConfig
    year: int
    hourly_log: pd.DataFrame


def run_simulation(
    prices: pd.Series,
    year: int,
    params: BatteryParams,
    forecast_config: ForecastConfig,
    forecaster: PriceForecaster | None = None,
    strategy: DispatchStrategy | None = None,
    *,
    afrr_capacity_prices: pd.DataFrame | None = None,
    afrr_energy_prices: pd.DataFrame | None = None,
    afrr_config: AFRRConfig | None = None,
    start_date=None,
    end_date=None,
) -> SimulationResult:
    """Run simulation over a date range (defaults to full year).

    When afrr_config is provided and enabled, uses LPCoOptimizedStrategy for
    co-optimised DA + aFRR dispatch.
    """
    afrr_active = afrr_config is not None and afrr_config.enabled

    if forecaster is None:
        forecaster = create_forecaster(forecast_config)

    if strategy is None:
        if afrr_active:
            strategy = LPCoOptimizedStrategy(
                afrr_config=afrr_config, require_soc_return=True,
            )
        else:
            strategy = LPDispatchStrategy(require_soc_return=True)

    if start_date is not None:
        sim_start = pd.Timestamp(start_date, tz="Europe/Berlin")
    else:
        sim_start = pd.Timestamp(f"{year}-01-01", tz="Europe/Berlin")
    if end_date is not None:
        sim_end = pd.Timestamp(end_date, tz="Europe/Berlin") + pd.Timedelta(days=1)
    else:
        sim_end = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Berlin")

    year_prices = prices[(prices.index >= sim_start) & (prices.index < sim_end)]
    daily_groups = year_prices.groupby(year_prices.index.date)

    # Pre-index aFRR data for fast daily lookup
    cap_by_date = _index_capacity_prices(afrr_capacity_prices) if afrr_active else {}
    cap_forecaster = CapacityPriceForecaster(cap_by_date) if afrr_active else None
    energy_lookup = _index_energy_prices_np(afrr_energy_prices) if afrr_active else None

    # Pre-compute aFRR constants
    if afrr_active:
        energy_bid = params.degradation_cost_eur_per_kwh * 1000 + afrr_config.energy_bid_markup_eur_mwh
        act_rate = afrr_config.fallback_activation_rate
        avg_eprice = afrr_config.avg_energy_price_eur_mwh

    # Pre-allocate arrays for the full year
    max_hours = len(year_prices)
    ts_arr = np.empty(max_hours, dtype="datetime64[ns]")
    price_arr = np.empty(max_hours)
    forecast_arr = np.empty(max_hours)
    charge_arr = np.empty(max_hours)
    discharge_arr = np.empty(max_hours)
    soc_arr = np.empty(max_hours)
    revenue_arr = np.empty(max_hours)

    if afrr_active:
        res_pos_arr = np.empty(max_hours)
        res_neg_arr = np.empty(max_hours)
        cap_rev_arr = np.empty(max_hours)
        energy_rev_arr = np.empty(max_hours)
        afrr_rev_arr = np.empty(max_hours)

    soc = params.soc_min_kwh
    offset = 0

    for day_date, day_prices in daily_groups:
        actual_prices = day_prices.values
        T = len(actual_prices)

        history = prices[prices.index < pd.Timestamp(day_date, tz="Europe/Berlin")]
        if len(history) < 24:
            logger.debug("Skipping %s: insufficient history for forecast", day_date)
            continue

        forecast = forecaster.forecast_day(day_date, history)
        if len(forecast) > T:
            forecast = forecast[:T]
        elif len(forecast) < T:
            forecast = np.pad(forecast, (0, T - len(forecast)), mode="edge")

        # Dispatch
        if afrr_active and isinstance(strategy, LPCoOptimizedStrategy):
            bid_pos, bid_neg = cap_forecaster.forecast_bids(
                day_date, afrr_config.bid_fraction,
            )
            e_pos, e_neg = _get_day_energy_np(energy_lookup, day_date, T)

            result = strategy.dispatch_day(
                forecast, params, soc,
                cap_price_pos=bid_pos,
                cap_price_neg=bid_neg,
                energy_price_pos=e_pos,
                energy_price_neg=e_neg,
            )
        else:
            result = strategy.dispatch_day(forecast, params, soc)

        is_coopt = isinstance(result, CoOptDispatchResult)
        sl = slice(offset, offset + T)

        # Vectorized base columns
        ts_arr[sl] = day_prices.index.values
        price_arr[sl] = actual_prices
        forecast_arr[sl] = forecast
        charge_arr[sl] = result.charge_kw[:T]
        discharge_arr[sl] = result.discharge_kw[:T]
        soc_arr[sl] = result.soc_kwh[:T]

        net_kw = result.discharge_kw[:T] - result.charge_kw[:T]
        da_rev = net_kw * actual_prices / 1000.0

        if afrr_active and is_coopt:
            r_pos = result.reserve_pos_kw[:T]
            r_neg = result.reserve_neg_kw[:T]

            # Block index per hour: [0,0,0,0, 1,1,1,1, ..., 5,5,5,5,...]
            blocks = np.minimum(np.arange(T) // 4, 5)

            # Capacity revenue (vectorized pay-as-bid acceptance)
            actual_cap_pos, actual_cap_neg = _get_day_capacity(cap_by_date, day_date)
            bp = bid_pos[blocks]  # bid per hour
            bn = bid_neg[blocks]
            acp = actual_cap_pos[blocks]  # actual marginal per hour
            acn = actual_cap_neg[blocks]
            pos_accepted = (bp <= acp) & (acp > 0)
            neg_accepted = (bn <= acn) & (acn > 0)
            cap_rev = (r_pos * bp * pos_accepted + r_neg * bn * neg_accepted) / 1000.0

            # Energy revenue (vectorized Merit-Order)
            e_pos_day, e_neg_day = _get_day_energy_np(energy_lookup, day_date, T)
            clearing_pos = np.maximum(e_pos_day, 0)
            clearing_neg = np.abs(e_neg_day)
            has_energy_data = np.any(e_pos_day != 0) or np.any(e_neg_day != 0)

            if has_energy_data:
                pos_in_merit = clearing_pos > energy_bid
                neg_in_merit = clearing_neg > energy_bid
                pos_spread = np.maximum(clearing_pos - actual_prices, 0) * pos_in_merit
                neg_spread = np.maximum(clearing_neg - actual_prices, 0) * neg_in_merit
                energy_rev = (r_pos * pos_spread + r_neg * neg_spread) * act_rate / 1000.0
            else:
                pos_spread = np.maximum(avg_eprice - actual_prices, 0)
                neg_spread = pos_spread
                energy_rev = (r_pos * pos_spread + r_neg * neg_spread) * act_rate / 1000.0

            afrr_rev = cap_rev + energy_rev

            res_pos_arr[sl] = r_pos
            res_neg_arr[sl] = r_neg
            cap_rev_arr[sl] = cap_rev
            energy_rev_arr[sl] = energy_rev
            afrr_rev_arr[sl] = afrr_rev
            revenue_arr[sl] = da_rev + afrr_rev
        else:
            revenue_arr[sl] = da_rev
            if afrr_active:
                res_pos_arr[sl] = 0.0
                res_neg_arr[sl] = 0.0
                cap_rev_arr[sl] = 0.0
                energy_rev_arr[sl] = 0.0
                afrr_rev_arr[sl] = 0.0

        offset += T
        soc = result.soc_kwh[-1]

    # Build DataFrame from pre-allocated arrays (single allocation)
    if offset == 0:
        hourly_log = pd.DataFrame()
    else:
        data = {
            "price_eur_mwh": price_arr[:offset],
            "forecast_eur_mwh": forecast_arr[:offset],
            "charge_kw": charge_arr[:offset],
            "discharge_kw": discharge_arr[:offset],
            "soc_kwh": soc_arr[:offset],
            "revenue_eur": revenue_arr[:offset],
        }
        if afrr_active:
            data["reserve_pos_kw"] = res_pos_arr[:offset]
            data["reserve_neg_kw"] = res_neg_arr[:offset]
            data["capacity_revenue_eur"] = cap_rev_arr[:offset]
            data["energy_revenue_eur"] = energy_rev_arr[:offset]
            data["afrr_revenue_eur"] = afrr_rev_arr[:offset]

        hourly_log = pd.DataFrame(
            data,
            index=pd.DatetimeIndex(
                ts_arr[:offset], name="timestamp",
            ).tz_localize("UTC").tz_convert("Europe/Berlin"),
        )

    return SimulationResult(
        params=params, forecast_config=forecast_config,
        year=year, hourly_log=hourly_log,
    )


def run_3market_simulation(
    da_prices: pd.Series,
    ida_prices: pd.Series | None,
    year: int,
    params: BatteryParams,
    forecast_config: ForecastConfig,
    three_market_config: ThreeMarketConfig | None = None,
    forecaster: PriceForecaster | None = None,
    *,
    start_date=None,
    end_date=None,
) -> SimulationResult:
    """Run 3-market sequential optimisation (DA → IDA → optional IDC).

    DA stage uses forecast prices for dispatch; IDA and IDC use actual/modelled
    prices since those markets clear closer to delivery.

    If ida_prices is None or empty, IDA prices are generated from DA prices
    using a configurable spread model (ida_spread_mean/std in config).

    Returns a SimulationResult whose hourly_log contains additional columns:
    da_revenue_eur, ida_revenue_eur, idc_revenue_eur.
    """
    cfg = three_market_config or ThreeMarketConfig()
    use_ida_spread = ida_prices is None or ida_prices.empty

    if use_ida_spread:
        logger.info("Keine echten IDA-Daten – verwende Spread-Modell (μ=%.1f, σ=%.1f EUR/MWh)",
                     cfg.ida_spread_mean, cfg.ida_spread_std)

    if forecaster is None:
        forecaster = create_forecaster(forecast_config)

    optimizer = ThreeMarketOptimizer(params, cfg)

    if start_date is not None:
        sim_start = pd.Timestamp(start_date, tz="Europe/Berlin")
    else:
        sim_start = pd.Timestamp(f"{year}-01-01", tz="Europe/Berlin")
    if end_date is not None:
        sim_end = pd.Timestamp(end_date, tz="Europe/Berlin") + pd.Timedelta(days=1)
    else:
        sim_end = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Berlin")

    year_da = da_prices[(da_prices.index >= sim_start) & (da_prices.index < sim_end)]
    daily_groups = year_da.groupby(year_da.index.date)

    # Pre-allocate arrays
    max_hours = len(year_da)
    ts_arr = np.empty(max_hours, dtype="datetime64[ns]")
    price_arr = np.empty(max_hours)
    forecast_arr = np.empty(max_hours)
    charge_arr = np.empty(max_hours)
    discharge_arr = np.empty(max_hours)
    soc_arr = np.empty(max_hours)
    revenue_arr = np.empty(max_hours)
    da_rev_arr = np.empty(max_hours)
    ida_rev_arr = np.empty(max_hours)
    idc_rev_arr = np.empty(max_hours)

    soc = params.soc_min_kwh
    offset = 0

    for day_date, day_da_prices in daily_groups:
        actual_da = day_da_prices.values
        T = len(actual_da)

        history = da_prices[da_prices.index < pd.Timestamp(day_date, tz="Europe/Berlin")]
        if len(history) < 24:
            logger.debug("Skipping %s: insufficient history for forecast", day_date)
            continue

        forecast = forecaster.forecast_day(day_date, history)
        if len(forecast) > T:
            forecast = forecast[:T]
        elif len(forecast) < T:
            forecast = np.pad(forecast, (0, T - len(forecast)), mode="edge")

        # Get or generate IDA prices for this day
        seed = day_date.toordinal()
        if use_ida_spread:
            ida_day_arr = generate_idc_prices(
                actual_da, cfg.ida_spread_mean, cfg.ida_spread_std, seed=seed,
            )
        else:
            day_start = pd.Timestamp(day_date, tz="Europe/Berlin")
            day_end = day_start + pd.Timedelta(hours=T)
            ida_day = ida_prices[(ida_prices.index >= day_start) & (ida_prices.index < day_end)]
            if len(ida_day) >= T:
                ida_day_arr = ida_day.values[:T]
            elif len(ida_day) > 0:
                ida_day_arr = np.pad(ida_day.values, (0, T - len(ida_day)), mode="edge")
            else:
                ida_day_arr = generate_idc_prices(
                    actual_da, cfg.ida_spread_mean, cfg.ida_spread_std, seed=seed,
                )

        # Generate IDC prices if enabled
        idc_day_arr = None
        if cfg.idc_enabled:
            idc_day_arr = generate_idc_prices(
                ida_day_arr, cfg.idc_spread_mean, cfg.idc_spread_std, seed=seed + 1,
            )

        # Run 3-market optimisation
        # DA stage uses FORECAST prices; IDA/IDC use actual/modelled prices
        result = optimizer.optimize_day(
            da_prices=forecast,
            soc_initial=soc,
            ida_prices=ida_day_arr,
            idc_prices=idc_day_arr,
        )

        # Revenue attribution using ACTUAL DA prices (not forecast)
        da_position = result.da_discharge_kw[:T] - result.da_charge_kw[:T]
        ida_position = result.ida_discharge_kw[:T] - result.ida_charge_kw[:T]
        idc_position = result.idc_discharge_kw[:T] - result.idc_charge_kw[:T]

        da_rev = da_position * actual_da / 1000.0
        ida_rev = (ida_position - da_position) * ida_day_arr / 1000.0
        idc_rev = np.zeros(T)
        if idc_day_arr is not None:
            idc_rev = (idc_position - ida_position) * idc_day_arr / 1000.0

        sl = slice(offset, offset + T)
        ts_arr[sl] = day_da_prices.index.values
        price_arr[sl] = actual_da
        forecast_arr[sl] = forecast
        charge_arr[sl] = result.charge_kw[:T]
        discharge_arr[sl] = result.discharge_kw[:T]
        soc_arr[sl] = result.soc_kwh[:T]
        da_rev_arr[sl] = da_rev
        ida_rev_arr[sl] = ida_rev
        idc_rev_arr[sl] = idc_rev
        revenue_arr[sl] = da_rev + ida_rev + idc_rev

        offset += T
        soc = result.soc_kwh[min(T - 1, len(result.soc_kwh) - 1)]

    # Build DataFrame
    if offset == 0:
        hourly_log = pd.DataFrame()
    else:
        data = {
            "price_eur_mwh": price_arr[:offset],
            "forecast_eur_mwh": forecast_arr[:offset],
            "charge_kw": charge_arr[:offset],
            "discharge_kw": discharge_arr[:offset],
            "soc_kwh": soc_arr[:offset],
            "revenue_eur": revenue_arr[:offset],
            "da_revenue_eur": da_rev_arr[:offset],
            "ida_revenue_eur": ida_rev_arr[:offset],
            "idc_revenue_eur": idc_rev_arr[:offset],
        }
        hourly_log = pd.DataFrame(
            data,
            index=pd.DatetimeIndex(
                ts_arr[:offset], name="timestamp",
            ).tz_localize("UTC").tz_convert("Europe/Berlin"),
        )

    return SimulationResult(
        params=params, forecast_config=forecast_config,
        year=year, hourly_log=hourly_log,
    )


def run_optimal_simulation(
    prices: pd.Series, year: int, params: BatteryParams,
    *,
    afrr_capacity_prices: pd.DataFrame | None = None,
    afrr_energy_prices: pd.DataFrame | None = None,
    afrr_config: AFRRConfig | None = None,
    start_date=None,
    end_date=None,
) -> SimulationResult:
    """DA-optimal (uses actual prices for dispatch). Upper bound benchmark."""
    return run_simulation(
        prices=prices, year=year, params=params,
        forecast_config=ForecastConfig(method="da_optimal"),
        forecaster=_ActualPriceForecaster(prices),
        afrr_capacity_prices=afrr_capacity_prices,
        afrr_energy_prices=afrr_energy_prices,
        afrr_config=afrr_config,
        start_date=start_date,
        end_date=end_date,
    )


class _ActualPriceForecaster:
    """Cheating forecaster that returns actual prices — for benchmarking."""

    def __init__(self, all_prices: pd.Series):
        self.all_prices = all_prices

    def forecast_day(self, target_date, history: pd.Series) -> np.ndarray:
        day_data = self.all_prices[self.all_prices.index.date == target_date]
        return day_data.values[:24]


# ---------------------------------------------------------------------------
# aFRR capacity price forecaster
# ---------------------------------------------------------------------------

class CapacityPriceForecaster:
    """Forecasts aFRR capacity bids from historical marginal prices.

    Uses weighted average of the same weekday+block over the last 4 weeks.
    More recent weeks get higher weight (linear: 4, 3, 2, 1).
    """

    def __init__(self, cap_by_date: dict, lookback_weeks: int = 4):
        self.cap_by_date = cap_by_date
        self.lookback_weeks = lookback_weeks

    def forecast_bids(
        self, day_date, bid_fraction: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return 6-element arrays of bid prices (pos, neg) for each block.

        Bid = weighted avg of same-weekday marginal prices × bid_fraction.
        """
        from datetime import timedelta

        target_weekday = day_date.weekday() if hasattr(day_date, 'weekday') else pd.Timestamp(day_date).weekday()

        pos_bids = np.zeros(6)
        neg_bids = np.zeros(6)

        for b in range(6):
            prices_pos = []
            prices_neg = []
            weights = []

            for w in range(1, self.lookback_weeks + 1):
                past_date = day_date - timedelta(days=7 * w)
                blocks = self.cap_by_date.get(past_date, {})
                if b in blocks:
                    p, n = blocks[b]
                    prices_pos.append(p)
                    prices_neg.append(n)
                    # More recent = higher weight
                    weights.append(self.lookback_weeks + 1 - w)

            if prices_pos:
                w_arr = np.array(weights, dtype=float)
                w_arr /= w_arr.sum()
                pos_bids[b] = np.dot(prices_pos, w_arr) * bid_fraction
                neg_bids[b] = np.dot(prices_neg, w_arr) * bid_fraction
            # else: stays 0 (no history → no bid)

        return pos_bids, neg_bids


# ---------------------------------------------------------------------------
# aFRR helper: index prices for fast daily lookup
# ---------------------------------------------------------------------------

def _index_capacity_prices(
    df: pd.DataFrame | None,
) -> dict:
    """Build {date: {block: (pos, neg)}} lookup from capacity DataFrame."""
    if df is None or df.empty:
        return {}
    dates = pd.to_datetime(df["date"]).dt.date.values
    blocks = df["block"].values.astype(int)
    pos_col = "pos_price_eur_mw_h"
    neg_col = "neg_price_eur_mw_h"
    pos_vals = df[pos_col].fillna(0).values.astype(float) if pos_col in df.columns else np.zeros(len(df))
    neg_vals = df[neg_col].fillna(0).values.astype(float) if neg_col in df.columns else np.zeros(len(df))

    lookup: dict = {}
    for i in range(len(dates)):
        d = dates[i]
        if d not in lookup:
            lookup[d] = {}
        lookup[d][blocks[i]] = (pos_vals[i], neg_vals[i])
    return lookup


def _index_energy_prices(
    df: pd.DataFrame | None,
) -> tuple[pd.Series | None, pd.Series | None]:
    """Return (pos_series, neg_series) indexed by datetime."""
    if df is None or df.empty:
        return None, None
    idx = pd.DatetimeIndex(df["datetime"])
    pos = pd.Series(df["pos_energy_price_eur_mwh"].values, index=idx)
    neg = pd.Series(df["neg_energy_price_eur_mwh"].values, index=idx)
    return pos, neg


def _index_energy_prices_np(
    df: pd.DataFrame | None,
) -> dict | None:
    """Build {date: (pos_arr, neg_arr)} lookup with numpy arrays for O(1) daily access."""
    if df is None or df.empty:
        return None
    idx = pd.DatetimeIndex(df["datetime"])
    pos_vals = df["pos_energy_price_eur_mwh"].values.astype(np.float64)
    neg_vals = df["neg_energy_price_eur_mwh"].values.astype(np.float64)
    dates = idx.date
    lookup: dict = {}
    unique_dates = np.unique(dates)
    for d in unique_dates:
        mask = dates == d
        lookup[d] = (pos_vals[mask], neg_vals[mask])
    return lookup


def _get_day_capacity(
    lookup: dict, day_date,
) -> tuple[np.ndarray, np.ndarray]:
    """Get 6-element arrays of capacity prices for a given date."""
    pos = np.zeros(6)
    neg = np.zeros(6)
    blocks = lookup.get(day_date, {})
    for b in range(6):
        if b in blocks:
            pos[b], neg[b] = blocks[b]
    return pos, neg


def _get_day_energy(
    energy_series: tuple[pd.Series | None, pd.Series | None],
    day_date,
    T: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Get hourly PICASSO energy prices for a given date."""
    pos_s, neg_s = energy_series
    if pos_s is None:
        return np.zeros(T), np.zeros(T)

    day_start = pd.Timestamp(day_date, tz="Europe/Berlin")
    day_end = day_start + pd.Timedelta(hours=T)

    pos_day = pos_s[(pos_s.index >= day_start) & (pos_s.index < day_end)]
    neg_day = neg_s[(neg_s.index >= day_start) & (neg_s.index < day_end)]

    pos_arr = pos_day.values if len(pos_day) > 0 else np.zeros(0)
    neg_arr = neg_day.values if len(neg_day) > 0 else np.zeros(0)

    if len(pos_arr) < T:
        pos_arr = np.pad(pos_arr, (0, T - len(pos_arr)), constant_values=0)
    else:
        pos_arr = pos_arr[:T]
    if len(neg_arr) < T:
        neg_arr = np.pad(neg_arr, (0, T - len(neg_arr)), constant_values=0)
    else:
        neg_arr = neg_arr[:T]

    return pos_arr, neg_arr


def _get_day_energy_np(
    lookup: dict | None, day_date, T: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Get hourly energy prices from pre-indexed numpy lookup (O(1) per day)."""
    if lookup is None:
        return np.zeros(T), np.zeros(T)
    pair = lookup.get(day_date)
    if pair is None:
        return np.zeros(T), np.zeros(T)
    pos_arr, neg_arr = pair
    if len(pos_arr) >= T:
        return pos_arr[:T], neg_arr[:T]
    return (
        np.pad(pos_arr, (0, T - len(pos_arr)), constant_values=0),
        np.pad(neg_arr, (0, T - len(neg_arr)), constant_values=0),
    )


