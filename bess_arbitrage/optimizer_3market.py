"""Sequential 3-market BESS optimiser: Day-Ahead → Intraday Auction → Intraday Continuous.

Uses Pyomo + GLPK for linear programming.  Each stage re-optimises the physical
schedule against the new price signal; financial revenue is attributed to the
market where the position change occurred.

Units: kW / kWh (converted from EUR/MWh prices).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pyomo.environ as pyo

from .config import BatteryParams, ThreeMarketConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ThreeMarketResult:
    """Holds per-hour arrays for a single day's 3-market optimisation."""

    charge_kw: np.ndarray          # final physical charge schedule
    discharge_kw: np.ndarray       # final physical discharge schedule
    soc_kwh: np.ndarray            # final SoC trajectory

    da_charge_kw: np.ndarray       # DA-stage schedule
    da_discharge_kw: np.ndarray
    ida_charge_kw: np.ndarray      # IDA-stage schedule (total after IDA)
    ida_discharge_kw: np.ndarray
    idc_charge_kw: np.ndarray      # IDC-stage schedule (total after IDC)
    idc_discharge_kw: np.ndarray

    da_revenue_eur: np.ndarray     # per-hour DA revenue
    ida_revenue_eur: np.ndarray    # per-hour IDA revenue (from position delta)
    idc_revenue_eur: np.ndarray    # per-hour IDC revenue (from position delta)
    total_revenue_eur: np.ndarray  # per-hour total

    @property
    def total_da(self) -> float:
        return float(np.sum(self.da_revenue_eur))

    @property
    def total_ida(self) -> float:
        return float(np.sum(self.ida_revenue_eur))

    @property
    def total_idc(self) -> float:
        return float(np.sum(self.idc_revenue_eur))


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------

class ThreeMarketOptimizer:
    """Sequential LP optimisation over DA → IDA → IDC markets."""

    def __init__(self, params: BatteryParams, config: ThreeMarketConfig | None = None):
        self.params = params
        self.config = config or ThreeMarketConfig()

    # ----- public API -----

    def optimize_day(
        self,
        da_prices: np.ndarray,
        soc_initial: float,
        ida_prices: np.ndarray | None = None,
        idc_prices: np.ndarray | None = None,
    ) -> ThreeMarketResult:
        """Run sequential 3-market optimisation for one day.

        Parameters
        ----------
        da_prices : array of EUR/MWh, length T (typically 24)
        soc_initial : starting SoC in kWh
        ida_prices : array of EUR/MWh (same length as da_prices), or None to skip IDA
        idc_prices : array of EUR/MWh (same length as da_prices), or None to skip IDC
        """
        T = len(da_prices)
        p = self.params

        # Stage 1: DA
        da_c, da_d, da_soc = self._solve_lp(da_prices, T, soc_initial)
        da_position = da_d - da_c  # net position (kW): positive = selling

        # Stage 2: IDA
        if ida_prices is not None:
            ida_c, ida_d, ida_soc = self._solve_lp(ida_prices, T, soc_initial)
        else:
            ida_c, ida_d, ida_soc = da_c.copy(), da_d.copy(), da_soc.copy()
        ida_position = ida_d - ida_c

        # Stage 3: IDC
        if idc_prices is not None:
            idc_c, idc_d, idc_soc = self._solve_lp(idc_prices, T, soc_initial)
        else:
            idc_c, idc_d, idc_soc = ida_c.copy(), ida_d.copy(), ida_soc.copy()
        idc_position = idc_d - idc_c

        # Revenue attribution (kW × EUR/MWh / 1000 = EUR per hour)
        da_rev = da_position * da_prices / 1000.0
        ida_rev = (ida_position - da_position) * ida_prices / 1000.0 if ida_prices is not None else np.zeros(T)
        idc_rev = (idc_position - ida_position) * idc_prices / 1000.0 if idc_prices is not None else np.zeros(T)
        total_rev = da_rev + ida_rev + idc_rev

        # Final physical schedule = last stage's schedule
        final_c = idc_c
        final_d = idc_d
        final_soc = idc_soc

        return ThreeMarketResult(
            charge_kw=final_c,
            discharge_kw=final_d,
            soc_kwh=final_soc,
            da_charge_kw=da_c,
            da_discharge_kw=da_d,
            ida_charge_kw=ida_c,
            ida_discharge_kw=ida_d,
            idc_charge_kw=idc_c,
            idc_discharge_kw=idc_d,
            da_revenue_eur=da_rev,
            ida_revenue_eur=ida_rev,
            idc_revenue_eur=idc_rev,
            total_revenue_eur=total_rev,
        )

    def optimize_daa(
        self, da_prices: np.ndarray, soc_initial: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 1: Day-Ahead Auction only. Returns (charge, discharge, soc)."""
        return self._solve_lp(da_prices, len(da_prices), soc_initial)

    def optimize_ida(
        self, ida_prices: np.ndarray, soc_initial: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 2: Intraday Auction re-optimisation. Returns (charge, discharge, soc)."""
        return self._solve_lp(ida_prices, len(ida_prices), soc_initial)

    def optimize_idc(
        self, idc_prices: np.ndarray, soc_initial: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 3: Intraday Continuous re-optimisation. Returns (charge, discharge, soc)."""
        return self._solve_lp(idc_prices, len(idc_prices), soc_initial)

    # ----- internal LP solver -----

    def _solve_lp(
        self, prices: np.ndarray, T: int, soc_initial: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve a single-stage LP: maximise revenue subject to battery constraints.

        Returns (charge_kw, discharge_kw, soc_kwh) as numpy arrays of length T.
        """
        if T == 0:
            return np.array([]), np.array([]), np.array([])

        p = self.params
        eta_c = p.efficiency_charge
        eta_d = p.efficiency_discharge

        # Sanitise prices
        prices_clean = np.nan_to_num(prices[:T], nan=0.0, posinf=0.0, neginf=0.0)

        model = pyo.ConcreteModel()
        model.T = pyo.RangeSet(0, T - 1)

        model.p_charge = pyo.Var(
            model.T, within=pyo.NonNegativeReals, bounds=(0, p.max_power_kw),
        )
        model.p_discharge = pyo.Var(
            model.T, within=pyo.NonNegativeReals, bounds=(0, p.max_power_kw),
        )
        model.soc = pyo.Var(
            model.T, bounds=(p.soc_min_kwh, p.soc_max_kwh),
        )

        # SoC dynamics
        def soc_balance_rule(m, t):
            prev_soc = soc_initial if t == 0 else m.soc[t - 1]
            return m.soc[t] == prev_soc + eta_c * m.p_charge[t] - m.p_discharge[t] / eta_d

        model.soc_balance = pyo.Constraint(model.T, rule=soc_balance_rule)

        # SoC return: end ≥ start
        model.soc_return = pyo.Constraint(
            expr=model.soc[T - 1] >= soc_initial,
        )

        # Daily cycle limit
        if p.max_daily_cycles is not None:
            max_discharge_kwh = p.max_daily_cycles * p.usable_capacity_kwh
            model.cycle_limit = pyo.Constraint(
                expr=sum(model.p_discharge[t] for t in model.T) <= max_discharge_kwh,
            )

        # Objective: maximise revenue minus degradation
        def objective_rule(m):
            revenue = sum(
                (m.p_discharge[t] - m.p_charge[t]) * float(prices_clean[t])
                for t in m.T
            ) / 1000.0
            if p.degradation_cost_eur_per_kwh > 0:
                throughput = sum(m.p_charge[t] + m.p_discharge[t] for t in m.T)
                deg_cost = p.degradation_cost_eur_per_kwh * throughput / 1000.0
                return revenue - deg_cost
            return revenue

        model.obj = pyo.Objective(rule=objective_rule, sense=pyo.maximize)

        # Solve
        solver = pyo.SolverFactory("glpk")
        try:
            result = solver.solve(model, tee=False)
            if result.solver.termination_condition != pyo.TerminationCondition.optimal:
                logger.warning("GLPK non-optimal: %s", result.solver.termination_condition)
                return self._idle(T, soc_initial)
        except Exception as e:
            logger.warning("GLPK solve failed: %s", e)
            return self._idle(T, soc_initial)

        charge = np.array([max(pyo.value(model.p_charge[t]), 0) for t in model.T])
        discharge = np.array([max(pyo.value(model.p_discharge[t]), 0) for t in model.T])
        soc = np.array([pyo.value(model.soc[t]) for t in model.T])

        return charge, discharge, soc

    @staticmethod
    def _idle(T: int, soc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.zeros(T), np.zeros(T), np.full(T, soc)


# ---------------------------------------------------------------------------
# IDC spread model
# ---------------------------------------------------------------------------

def generate_idc_prices(
    ida_prices: np.ndarray,
    spread_mean: float = 2.0,
    spread_std: float = 5.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate synthetic IDC prices from IDA prices plus a normal spread.

    Parameters
    ----------
    ida_prices : IDA prices in EUR/MWh
    spread_mean : mean spread IDC - IDA in EUR/MWh
    spread_std : standard deviation of spread
    seed : random seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    spread = rng.normal(spread_mean, spread_std, size=len(ida_prices))
    return ida_prices + spread
