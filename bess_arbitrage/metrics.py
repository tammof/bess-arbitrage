from __future__ import annotations

import numpy as np
import pandas as pd

from .simulation import SimulationResult


def compute_annual_metrics(result: SimulationResult) -> dict:
    df = result.hourly_log
    if df.empty:
        return _empty_metrics(result)

    total_revenue = df["revenue_eur"].sum()
    total_charge_kwh = df["charge_kw"].sum()  # kW * 1h = kWh
    total_discharge_kwh = df["discharge_kw"].sum()

    # Degradation cost
    throughput = total_charge_kwh + total_discharge_kwh
    deg_cost = throughput * result.params.degradation_cost_eur_per_kwh / 1000.0
    net_revenue = total_revenue - deg_cost

    # Equivalent full cycles
    usable = result.params.usable_capacity_kwh
    equiv_cycles = total_discharge_kwh / usable if usable > 0 else 0

    # Average spread captured (weighted by power)
    charge_mask = df["charge_kw"] > 0.01
    discharge_mask = df["discharge_kw"] > 0.01

    avg_charge_price = (
        np.average(df.loc[charge_mask, "price_eur_mwh"], weights=df.loc[charge_mask, "charge_kw"])
        if charge_mask.any()
        else 0
    )
    avg_discharge_price = (
        np.average(
            df.loc[discharge_mask, "price_eur_mwh"],
            weights=df.loc[discharge_mask, "discharge_kw"],
        )
        if discharge_mask.any()
        else 0
    )
    avg_spread_ct = (avg_discharge_price - avg_charge_price) / 10.0  # EUR/MWh → ct/kWh

    metrics = {
        "year": result.year,
        "strategy": result.forecast_config.method,
        "capacity_kwh": result.params.capacity_kwh,
        "c_rate": result.params.c_rate,
        "efficiency_pct": result.params.efficiency_roundtrip * 100,
        "degradation_ct": result.params.degradation_cost_eur_per_kwh * 100,
        "total_revenue_eur": round(total_revenue, 2),
        "net_revenue_eur": round(net_revenue, 2),
        "revenue_per_kwh_eur": round(
            total_revenue / result.params.capacity_kwh, 2
        ),
        "equivalent_cycles": round(equiv_cycles, 1),
        "avg_spread_ct_kwh": round(avg_spread_ct, 2),
        "avg_charge_price": round(avg_charge_price, 2),
        "avg_discharge_price": round(avg_discharge_price, 2),
    }

    # aFRR metrics if available
    if "afrr_revenue_eur" in df.columns:
        da_rev = df["revenue_eur"].sum() - df["afrr_revenue_eur"].sum()
        cap_rev = df["capacity_revenue_eur"].sum()
        energy_rev = df["energy_revenue_eur"].sum()
        afrr_rev = df["afrr_revenue_eur"].sum()

        metrics["da_revenue_eur"] = round(da_rev, 2)
        metrics["capacity_revenue_eur"] = round(cap_rev, 2)
        metrics["energy_revenue_eur"] = round(energy_rev, 2)
        metrics["afrr_revenue_eur"] = round(afrr_rev, 2)
        metrics["afrr_share_pct"] = (
            round(afrr_rev / total_revenue * 100, 1) if total_revenue != 0 else 0
        )
        metrics["avg_reserve_pos_kw"] = round(df["reserve_pos_kw"].mean(), 2)
        metrics["avg_reserve_neg_kw"] = round(df["reserve_neg_kw"].mean(), 2)

    # 3-market metrics if available
    if "ida_revenue_eur" in df.columns:
        da_rev_3m = df["da_revenue_eur"].sum()
        ida_rev_3m = df["ida_revenue_eur"].sum()
        idc_rev_3m = df.get("idc_revenue_eur", pd.Series([0])).sum()

        metrics["da_revenue_eur"] = round(da_rev_3m, 2)
        metrics["ida_revenue_eur"] = round(ida_rev_3m, 2)
        metrics["idc_revenue_eur"] = round(idc_rev_3m, 2)
        metrics["ida_share_pct"] = (
            round(ida_rev_3m / total_revenue * 100, 1) if total_revenue != 0 else 0
        )
        metrics["idc_share_pct"] = (
            round(idc_rev_3m / total_revenue * 100, 1) if total_revenue != 0 else 0
        )

    return metrics


def compute_monthly_breakdown(result: SimulationResult) -> pd.DataFrame:
    df = result.hourly_log
    if df.empty:
        return pd.DataFrame()

    df_copy = df.copy()
    df_copy["month"] = df_copy.index.month

    agg_dict = {
        "revenue_eur": ("revenue_eur", "sum"),
        "charge_kwh": ("charge_kw", "sum"),
        "discharge_kwh": ("discharge_kw", "sum"),
        "avg_price": ("price_eur_mwh", "mean"),
        "min_price": ("price_eur_mwh", "min"),
        "max_price": ("price_eur_mwh", "max"),
    }

    if "afrr_revenue_eur" in df_copy.columns:
        agg_dict["capacity_revenue_eur"] = ("capacity_revenue_eur", "sum")
        agg_dict["energy_revenue_eur"] = ("energy_revenue_eur", "sum")
        agg_dict["afrr_revenue_eur"] = ("afrr_revenue_eur", "sum")

    if "ida_revenue_eur" in df_copy.columns:
        agg_dict["da_revenue_eur"] = ("da_revenue_eur", "sum")
        agg_dict["ida_revenue_eur"] = ("ida_revenue_eur", "sum")
    if "idc_revenue_eur" in df_copy.columns:
        agg_dict["idc_revenue_eur"] = ("idc_revenue_eur", "sum")

    monthly = df_copy.groupby("month").agg(**agg_dict).round(2)

    if "afrr_revenue_eur" in monthly.columns and "da_revenue_eur" not in monthly.columns:
        monthly["da_revenue_eur"] = (monthly["revenue_eur"] - monthly["afrr_revenue_eur"]).round(2)

    return monthly


def compute_forecast_metrics(result: SimulationResult) -> dict:
    df = result.hourly_log
    if df.empty or "forecast_eur_mwh" not in df.columns:
        return {}

    actual = df["price_eur_mwh"].values
    forecast = df["forecast_eur_mwh"].values
    error = forecast - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    correlation = np.corrcoef(actual, forecast)[0, 1] if len(actual) > 1 else 0

    return {
        "forecast_mae_eur_mwh": round(mae, 2),
        "forecast_rmse_eur_mwh": round(rmse, 2),
        "forecast_correlation": round(correlation, 4),
    }


def _empty_metrics(result: SimulationResult) -> dict:
    return {
        "year": result.year,
        "strategy": result.forecast_config.method,
        "capacity_kwh": result.params.capacity_kwh,
        "c_rate": result.params.c_rate,
        "efficiency_pct": result.params.efficiency_roundtrip * 100,
        "degradation_ct": result.params.degradation_cost_eur_per_kwh * 100,
        "total_revenue_eur": 0,
        "net_revenue_eur": 0,
        "revenue_per_kwh_eur": 0,
        "equivalent_cycles": 0,
        "avg_spread_ct_kwh": 0,
        "avg_charge_price": 0,
        "avg_discharge_price": 0,
    }
