from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryParams:
    """Immutable parameter set for a battery storage system."""

    capacity_kwh: float
    c_rate: float = 1.0
    efficiency_roundtrip: float = 0.90
    soc_min_pct: float = 0.10
    soc_max_pct: float = 0.90
    degradation_cost_eur_per_kwh: float = 0.0
    max_daily_cycles: float | None = None

    @property
    def max_power_kw(self) -> float:
        return self.capacity_kwh * self.c_rate

    @property
    def soc_min_kwh(self) -> float:
        return self.capacity_kwh * self.soc_min_pct

    @property
    def soc_max_kwh(self) -> float:
        return self.capacity_kwh * self.soc_max_pct

    @property
    def usable_capacity_kwh(self) -> float:
        return self.soc_max_kwh - self.soc_min_kwh

    @property
    def efficiency_charge(self) -> float:
        return math.sqrt(self.efficiency_roundtrip)

    @property
    def efficiency_discharge(self) -> float:
        return math.sqrt(self.efficiency_roundtrip)


@dataclass(frozen=True)
class ForecastConfig:
    """Configuration for the price forecast model."""

    method: str = "same_weekday_avg"
    lookback_weeks: int = 4
    lookback_days: int = 14
    weekday_weight: float = 0.6  # for weighted_history method


@dataclass(frozen=True)
class AFRRConfig:
    """Configuration for aFRR (Sekundärregelleistung) co-optimisation."""

    enabled: bool = False
    bid_fraction: float = 0.95  # Anteil des Marginalpreises als Gebot (pay-as-bid)
    energy_buffer_hours: float = 1.0  # SoC-Puffer für Abrufbereitschaft (h)
    avg_energy_price_eur_mwh: float = 100.0  # Fallback ohne PICASSO-Daten
    energy_bid_markup_eur_mwh: float = 0.0  # Aufschlag auf Degradation für Energiegebot
    fallback_activation_rate: float = 0.10  # nur ohne PICASSO-Daten


@dataclass(frozen=True)
class ThreeMarketConfig:
    """Configuration for 3-market sequential optimisation (DA → IDA → IDC)."""

    enabled: bool = False
    ida_sequence: int = 1  # IDA auction sequence (1, 2, or 3)
    ida_spread_mean: float = 1.5  # EUR/MWh Fallback-Spread IDA vs DA
    ida_spread_std: float = 4.0  # EUR/MWh Fallback-Standardabweichung
    idc_enabled: bool = False
    idc_spread_mean: float = 2.0  # EUR/MWh mean spread IDC vs IDA
    idc_spread_std: float = 5.0  # EUR/MWh standard deviation
