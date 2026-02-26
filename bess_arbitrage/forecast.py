from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol

import numpy as np
import pandas as pd

from .config import ForecastConfig


class PriceForecaster(Protocol):
    def forecast_day(self, target_date: date, history: pd.Series) -> np.ndarray:
        """Return 24h price forecast (EUR/MWh) for the target date.

        history contains all prices up to and including D-1.
        """
        ...


class SameWeekdayAvgForecaster:
    """Average of the same weekday over the last N weeks."""

    def __init__(self, lookback_weeks: int = 4):
        self.lookback_weeks = lookback_weeks

    def forecast_day(self, target_date: date, history: pd.Series) -> np.ndarray:
        target_weekday = target_date.weekday()
        reference_days: list[date] = []

        d = target_date - timedelta(days=7)
        while len(reference_days) < self.lookback_weeks and d >= history.index[0].date():
            if d.weekday() == target_weekday:
                reference_days.append(d)
            d -= timedelta(days=7)

        if not reference_days:
            return self._fallback(target_date, history)

        hourly_prices: list[np.ndarray] = []
        for ref_date in reference_days:
            day_data = history[history.index.date == ref_date]
            if len(day_data) >= 23:
                hourly_prices.append(day_data.values[:24])

        if not hourly_prices:
            return self._fallback(target_date, history)

        # Pad shorter arrays to 24 (DST days may have 23h)
        padded = []
        for arr in hourly_prices:
            if len(arr) < 24:
                arr = np.pad(arr, (0, 24 - len(arr)), mode="edge")
            padded.append(arr[:24])

        return np.mean(padded, axis=0)

    def _fallback(self, target_date: date, history: pd.Series) -> np.ndarray:
        """Use last available day as fallback."""
        last_day = history.index[-1].date()
        day_data = history[history.index.date == last_day]
        result = day_data.values[:24]
        if len(result) < 24:
            result = np.pad(result, (0, 24 - len(result)), mode="edge")
        return result


class RollingMeanForecaster:
    """Per-hour average over the last N days."""

    def __init__(self, lookback_days: int = 14):
        self.lookback_days = lookback_days

    def forecast_day(self, target_date: date, history: pd.Series) -> np.ndarray:
        cutoff = target_date - timedelta(days=self.lookback_days)
        window = history[
            (history.index.date >= cutoff) & (history.index.date < target_date)
        ]

        if len(window) == 0:
            return np.full(24, history.iloc[-24:].mean())

        hourly_avg = window.groupby(window.index.hour).mean()
        result = np.zeros(24)
        for h in range(24):
            result[h] = hourly_avg.get(h, window.mean())
        return result


class WeightedHistoryForecaster:
    """Weighted combination of same-weekday and rolling-mean forecasts."""

    def __init__(
        self,
        lookback_weeks: int = 4,
        lookback_days: int = 7,
        weekday_weight: float = 0.6,
    ):
        self.weekday_fc = SameWeekdayAvgForecaster(lookback_weeks)
        self.rolling_fc = RollingMeanForecaster(lookback_days)
        self.weekday_weight = weekday_weight

    def forecast_day(self, target_date: date, history: pd.Series) -> np.ndarray:
        fc_weekday = self.weekday_fc.forecast_day(target_date, history)
        fc_rolling = self.rolling_fc.forecast_day(target_date, history)
        w = self.weekday_weight
        return w * fc_weekday + (1 - w) * fc_rolling


def create_forecaster(config: ForecastConfig) -> PriceForecaster:
    if config.method == "same_weekday_avg":
        return SameWeekdayAvgForecaster(config.lookback_weeks)
    elif config.method == "rolling_mean":
        return RollingMeanForecaster(config.lookback_days)
    elif config.method == "weighted_history":
        return WeightedHistoryForecaster(
            config.lookback_weeks, config.lookback_days, config.weekday_weight
        )
    else:
        raise ValueError(f"Unknown forecast method: {config.method}")
