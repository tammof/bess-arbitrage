from __future__ import annotations

from typing import Protocol

import cvxpy as cp
import numpy as np

from .config import AFRRConfig, BatteryParams


class DispatchResult:
    __slots__ = ("charge_kw", "discharge_kw", "soc_kwh")

    def __init__(
        self, charge_kw: np.ndarray, discharge_kw: np.ndarray, soc_kwh: np.ndarray
    ):
        self.charge_kw = charge_kw
        self.discharge_kw = discharge_kw
        self.soc_kwh = soc_kwh


class DispatchStrategy(Protocol):
    def dispatch_day(
        self,
        prices_eur_mwh: np.ndarray,
        params: BatteryParams,
        soc_initial_kwh: float,
    ) -> DispatchResult:
        ...


class LPDispatchStrategy:
    """Optimal dispatch via linear programming (CVXPY).

    Dispatches based on the given prices — for realistic simulation these
    should be forecast prices, not actual prices.
    """

    def __init__(self, require_soc_return: bool = True):
        self.require_soc_return = require_soc_return

    def dispatch_day(
        self,
        prices_eur_mwh: np.ndarray,
        params: BatteryParams,
        soc_initial_kwh: float,
    ) -> DispatchResult:
        T = len(prices_eur_mwh)
        if T == 0:
            return DispatchResult(np.array([]), np.array([]), np.array([]))

        p_charge = cp.Variable(T, nonneg=True)
        p_discharge = cp.Variable(T, nonneg=True)

        eta_c = params.efficiency_charge
        eta_d = params.efficiency_discharge

        # SoC trajectory: cumulative energy balance
        # Each hour: energy_in = eta_c * P_charge (kWh stored)
        #            energy_out = P_discharge / eta_d (kWh removed from storage)
        energy_delta = eta_c * p_charge - p_discharge / eta_d
        soc = soc_initial_kwh + cp.cumsum(energy_delta)

        # Revenue: (discharge - charge) * price, in EUR
        # Power in kW, 1h timestep => kWh, price in EUR/MWh => /1000
        revenue = cp.sum(cp.multiply(p_discharge - p_charge, prices_eur_mwh)) / 1000.0

        # Degradation penalty
        if params.degradation_cost_eur_per_kwh > 0:
            throughput_kwh = cp.sum(p_charge + p_discharge)
            deg_cost = params.degradation_cost_eur_per_kwh * throughput_kwh / 1000.0
            objective = cp.Maximize(revenue - deg_cost)
        else:
            objective = cp.Maximize(revenue)

        constraints = [
            p_charge <= params.max_power_kw,
            p_discharge <= params.max_power_kw,
            soc >= params.soc_min_kwh,
            soc <= params.soc_max_kwh,
        ]

        if params.max_daily_cycles is not None:
            max_discharge_kwh = params.max_daily_cycles * params.usable_capacity_kwh
            constraints.append(cp.sum(p_discharge) <= max_discharge_kwh)

        if self.require_soc_return:
            constraints.append(soc[-1] >= soc_initial_kwh)

        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.ECOS)
        except cp.SolverError:
            try:
                problem.solve(solver=cp.SCS, max_iters=5000)
            except cp.SolverError:
                return self._idle_result(T, soc_initial_kwh)

        if problem.status not in ("optimal", "optimal_inaccurate"):
            return self._idle_result(T, soc_initial_kwh)

        charge = np.maximum(p_charge.value, 0)
        discharge = np.maximum(p_discharge.value, 0)
        soc_vals = soc.value

        return DispatchResult(charge, discharge, soc_vals)

    @staticmethod
    def _idle_result(T: int, soc: float) -> DispatchResult:
        return DispatchResult(np.zeros(T), np.zeros(T), np.full(T, soc))


class CoOptDispatchResult(DispatchResult):
    """Dispatch result extended with aFRR reserve allocation per hour."""

    __slots__ = ("reserve_pos_kw", "reserve_neg_kw")

    def __init__(
        self,
        charge_kw: np.ndarray,
        discharge_kw: np.ndarray,
        soc_kwh: np.ndarray,
        reserve_pos_kw: np.ndarray,
        reserve_neg_kw: np.ndarray,
    ):
        super().__init__(charge_kw, discharge_kw, soc_kwh)
        self.reserve_pos_kw = reserve_pos_kw
        self.reserve_neg_kw = reserve_neg_kw


class LPCoOptimizedStrategy:
    """Co-optimised DA-arbitrage + aFRR reserve allocation via LP.

    Decision variables per day:
    - p_charge[t], p_discharge[t]: hourly DA dispatch (kW)
    - reserve_pos[b], reserve_neg[b]: per 4h-block aFRR reserve (kW)
    """

    N_BLOCKS = 6

    def __init__(
        self,
        afrr_config: AFRRConfig,
        require_soc_return: bool = True,
    ):
        self.afrr_config = afrr_config
        self.require_soc_return = require_soc_return

    def dispatch_day(
        self,
        prices_eur_mwh: np.ndarray,
        params: BatteryParams,
        soc_initial_kwh: float,
        *,
        cap_price_pos: np.ndarray | None = None,
        cap_price_neg: np.ndarray | None = None,
        energy_price_pos: np.ndarray | None = None,
        energy_price_neg: np.ndarray | None = None,
    ) -> CoOptDispatchResult:
        """Solve co-optimised LP for one day.

        Extra keyword args:
        - cap_price_pos/neg: capacity prices EUR/MW/h per 4h block (len 6)
        - energy_price_pos/neg: PICASSO settlement prices EUR/MWh per hour (len T)
        """
        T = len(prices_eur_mwh)
        if T == 0:
            return self._idle_result(T, soc_initial_kwh)

        B = self.N_BLOCKS
        cfg = self.afrr_config

        # Default zero prices if not provided
        if cap_price_pos is None:
            cap_price_pos = np.zeros(B)
        if cap_price_neg is None:
            cap_price_neg = np.zeros(B)
        if energy_price_pos is None:
            energy_price_pos = np.full(T, cfg.avg_energy_price_eur_mwh)
        if energy_price_neg is None:
            energy_price_neg = np.full(T, cfg.avg_energy_price_eur_mwh)
        energy_price_pos = _pad_trim(energy_price_pos, T)
        energy_price_neg = _pad_trim(energy_price_neg, T)

        # Capacity prices are already bid prices (forecast × bid_fraction)
        cap_pos_bid = cap_price_pos
        cap_neg_bid = cap_price_neg

        p_charge = cp.Variable(T, nonneg=True)
        p_discharge = cp.Variable(T, nonneg=True)
        reserve_pos = cp.Variable(B, nonneg=True)
        reserve_neg = cp.Variable(B, nonneg=True)

        eta_c = params.efficiency_charge
        eta_d = params.efficiency_discharge
        buffer_h = cfg.energy_buffer_hours

        # SoC trajectory
        energy_delta = eta_c * p_charge - p_discharge / eta_d
        soc = soc_initial_kwh + cp.cumsum(energy_delta)

        # === Objective ===
        # DA revenue
        da_revenue = cp.sum(cp.multiply(p_discharge - p_charge, prices_eur_mwh)) / 1000.0

        # Capacity revenue: reserve (kW) → MW (/1000) * price (EUR/MW/h) * 4h per block
        capacity_revenue = cp.sum(
            cp.multiply(reserve_pos, cap_pos_bid) * 4
            + cp.multiply(reserve_neg, cap_neg_bid) * 4
        ) / 1000.0

        # Energy revenue (Merit-Order-based):
        # Energiegebot = Degradation + Markup; aktiviert wenn Clearingpreis > Gebot
        energy_bid = params.degradation_cost_eur_per_kwh * 1000 + cfg.energy_bid_markup_eur_mwh

        net_epos = np.zeros(B)
        net_eneg = np.zeros(B)
        for b in range(B):
            h_start = b * 4
            h_end = min(h_start + 4, T)
            block_len = max(h_end - h_start, 1)

            spreads_pos = []
            spreads_neg = []
            for h in range(h_start, h_end):
                # Pos: in merit wenn Clearingpreis > Gebot
                if energy_price_pos[h] > energy_bid:
                    spreads_pos.append(max(energy_price_pos[h] - prices_eur_mwh[h], 0))
                # Neg: in merit wenn |Clearingpreis| > Gebot
                neg_clearing = abs(energy_price_neg[h])
                if neg_clearing > energy_bid:
                    spreads_neg.append(max(neg_clearing - prices_eur_mwh[h], 0))

            frac_pos = len(spreads_pos) / block_len
            frac_neg = len(spreads_neg) / block_len
            net_epos[b] = np.mean(spreads_pos) * frac_pos if spreads_pos else 0
            net_eneg[b] = np.mean(spreads_neg) * frac_neg if spreads_neg else 0

        # Volumenanteil: nur ein Bruchteil der Reserveleistung wird tatsächlich abgerufen
        energy_revenue = cp.sum(
            cp.multiply(reserve_pos, net_epos) * cfg.fallback_activation_rate * 4
            + cp.multiply(reserve_neg, net_eneg) * cfg.fallback_activation_rate * 4
        ) / 1000.0

        # Degradation
        if params.degradation_cost_eur_per_kwh > 0:
            throughput_kwh = cp.sum(p_charge + p_discharge)
            deg_cost = params.degradation_cost_eur_per_kwh * throughput_kwh / 1000.0
        else:
            deg_cost = 0.0

        objective = cp.Maximize(da_revenue + capacity_revenue + energy_revenue - deg_cost)

        # === Constraints ===
        constraints = [
            p_charge <= params.max_power_kw,
            p_discharge <= params.max_power_kw,
            soc >= params.soc_min_kwh,
            soc <= params.soc_max_kwh,
        ]

        # Per-hour: power budget with reserves
        for t in range(T):
            b = min(t // 4, B - 1)
            constraints.append(p_discharge[t] + reserve_pos[b] <= params.max_power_kw)
            constraints.append(p_charge[t] + reserve_neg[b] <= params.max_power_kw)
            # SoC buffer for reserve activation readiness
            constraints.append(
                soc[t] >= params.soc_min_kwh + reserve_pos[b] / eta_d * buffer_h
            )
            constraints.append(
                soc[t] <= params.soc_max_kwh - reserve_neg[b] * eta_c * buffer_h
            )

        if params.max_daily_cycles is not None:
            max_discharge_kwh = params.max_daily_cycles * params.usable_capacity_kwh
            constraints.append(cp.sum(p_discharge) <= max_discharge_kwh)

        if self.require_soc_return:
            constraints.append(soc[-1] >= soc_initial_kwh)

        problem = cp.Problem(objective, constraints)

        try:
            problem.solve(solver=cp.ECOS)
        except cp.SolverError:
            try:
                problem.solve(solver=cp.SCS, max_iters=5000)
            except cp.SolverError:
                return self._idle_result(T, soc_initial_kwh)

        if problem.status not in ("optimal", "optimal_inaccurate"):
            return self._idle_result(T, soc_initial_kwh)

        charge = np.maximum(p_charge.value, 0)
        discharge = np.maximum(p_discharge.value, 0)
        soc_vals = soc.value

        # Expand block reserves to hourly arrays
        res_pos_hourly = np.zeros(T)
        res_neg_hourly = np.zeros(T)
        for t in range(T):
            b = min(t // 4, B - 1)
            res_pos_hourly[t] = max(reserve_pos.value[b], 0)
            res_neg_hourly[t] = max(reserve_neg.value[b], 0)

        return CoOptDispatchResult(
            charge, discharge, soc_vals, res_pos_hourly, res_neg_hourly,
        )

    @staticmethod
    def _idle_result(T: int, soc: float) -> CoOptDispatchResult:
        return CoOptDispatchResult(
            np.zeros(T), np.zeros(T), np.full(T, soc),
            np.zeros(T), np.zeros(T),
        )


def _pad_trim(arr: np.ndarray, length: int) -> np.ndarray:
    """Pad or trim an array to the given length, replacing NaN/Inf with 0."""
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if len(arr) >= length:
        return arr[:length]
    return np.pad(arr, (0, length - len(arr)), mode="edge")
