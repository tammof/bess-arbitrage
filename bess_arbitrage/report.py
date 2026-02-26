from __future__ import annotations

from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from .metrics import (
    compute_annual_metrics,
    compute_forecast_metrics,
    compute_monthly_breakdown,
)
from .simulation import SimulationResult


def print_results(results: list[SimulationResult], console: Console | None = None):
    if not results:
        return
    if console is None:
        console = Console()

    year = results[0].year

    # Detect if any result has aFRR data
    all_metrics = [compute_annual_metrics(r) for r in results]
    has_afrr = any("afrr_revenue_eur" in m for m in all_metrics)

    # --- Main summary table ---
    table = Table(
        title=f"Batterie-Arbitrage {year}",
        expand=True,
        show_lines=True,
    )
    table.add_column("Strategie", style="cyan")
    table.add_column("kWh", justify="right")
    table.add_column("C", justify="right")
    table.add_column("Eff", justify="right")
    if has_afrr:
        table.add_column("DA", justify="right", style="green")
        table.add_column("aFRR", justify="right", style="green")
        table.add_column("LP", justify="right", style="dim green")
        table.add_column("AP", justify="right", style="dim green")
    table.add_column("Gesamt", justify="right", style="bold green")
    table.add_column("EUR/kWh", justify="right", style="green")
    table.add_column("Zykl.", justify="right")
    table.add_column("Spread", justify="right")
    table.add_column("Laden", justify="right")
    table.add_column("Entlad.", justify="right")

    for m in all_metrics:
        row = [
            m["strategy"],
            f"{m['capacity_kwh']:.0f}",
            f"{m['c_rate']}",
            f"{m['efficiency_pct']:.0f}%",
        ]
        if has_afrr:
            row.append(f"{m.get('da_revenue_eur', m['total_revenue_eur']):.1f}")
            row.append(f"{m.get('afrr_revenue_eur', 0):.1f}")
            row.append(f"{m.get('capacity_revenue_eur', 0):.1f}")
            row.append(f"{m.get('energy_revenue_eur', 0):.1f}")
        row.extend([
            f"{m['total_revenue_eur']:.1f}",
            f"{m['revenue_per_kwh_eur']:.1f}",
            f"{m['equivalent_cycles']:.0f}",
            f"{m['avg_spread_ct_kwh']:.1f}",
            f"{m['avg_charge_price']:.0f}",
            f"{m['avg_discharge_price']:.0f}",
        ])
        table.add_row(*row)

    console.print(table)

    # Forecast quality (skip aFRR and da_optimal variants)
    seen_methods = set()
    for r in results:
        fm = compute_forecast_metrics(r)
        method = r.forecast_config.method
        if fm and "da_optimal" not in method and method not in seen_methods:
            seen_methods.add(method)
            console.print(
                f"\n[bold]Forecast ({method}):[/bold] "
                f"MAE={fm['forecast_mae_eur_mwh']:.1f}, "
                f"RMSE={fm['forecast_rmse_eur_mwh']:.1f}, "
                f"r={fm['forecast_correlation']:.3f}"
            )

    # Monthly breakdown for first result
    first = results[0]
    console.print(f"\n[bold]Monatlich ({first.forecast_config.method}):[/bold]")
    monthly = compute_monthly_breakdown(first)
    if not monthly.empty:
        mt = Table(expand=True)
        mt.add_column("Mon", justify="right")
        mt.add_column("Gesamt", justify="right", style="bold green")
        if has_afrr and "afrr_revenue_eur" in monthly.columns:
            mt.add_column("DA", justify="right", style="green")
            mt.add_column("aFRR", justify="right", style="green")
            mt.add_column("LP", justify="right", style="dim green")
            mt.add_column("AP", justify="right", style="dim green")
        mt.add_column("Laden", justify="right")
        mt.add_column("Entlad.", justify="right")
        mt.add_column("Avg", justify="right")
        mt.add_column("Min", justify="right")
        mt.add_column("Max", justify="right")

        month_names = [
            "", "Jan", "Feb", "Mrz", "Apr", "Mai", "Jun",
            "Jul", "Aug", "Sep", "Okt", "Nov", "Dez",
        ]
        for month_num, row in monthly.iterrows():
            mrow = [
                month_names[int(month_num)],
                f"{row['revenue_eur']:.1f}",
            ]
            if has_afrr and "afrr_revenue_eur" in monthly.columns:
                mrow.append(f"{row.get('da_revenue_eur', 0):.1f}")
                mrow.append(f"{row['afrr_revenue_eur']:.1f}")
                mrow.append(f"{row['capacity_revenue_eur']:.1f}")
                mrow.append(f"{row['energy_revenue_eur']:.1f}")
            mrow.extend([
                f"{row['charge_kwh']:.0f}",
                f"{row['discharge_kwh']:.0f}",
                f"{row['avg_price']:.0f}",
                f"{row['min_price']:.0f}",
                f"{row['max_price']:.0f}",
            ])
            mt.add_row(*mrow)

        console.print(mt)


def export_csv(results: list[SimulationResult], output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Summary comparison
    rows = [compute_annual_metrics(r) | compute_forecast_metrics(r) for r in results]
    pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)

    # Hourly logs per config
    for i, r in enumerate(results):
        if not r.hourly_log.empty:
            label = f"{r.forecast_config.method}_{r.params.capacity_kwh}kWh"
            # Sanitize label for filename
            label = label.replace(" ", "_").replace("(", "").replace(")", "")
            r.hourly_log.to_csv(output_dir / f"hourly_{label}.csv")

            monthly = compute_monthly_breakdown(r)
            monthly.to_csv(output_dir / f"monthly_{label}.csv")
