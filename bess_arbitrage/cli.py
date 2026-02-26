from __future__ import annotations

import argparse
import itertools
import logging
import os
import sys

from dotenv import load_dotenv

from .config import AFRRConfig, BatteryParams, ForecastConfig
from .data.entsoe_client import fetch_prices
from .report import export_csv, print_results
from .simulation import (
    SimulationResult,
    run_optimal_simulation,
    run_simulation,
)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Realistische Erlösschätzung für Batterie-Arbitrage am Day-Ahead-Markt"
    )
    parser.add_argument("year", type=int, help="Simulationsjahr (2015-2025)")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="ENTSO-E API Key (oder ENTSOE_API_KEY Umgebungsvariable)",
    )
    parser.add_argument(
        "--capacity", type=float, nargs="+", default=[10.0], help="Kapazität kWh"
    )
    parser.add_argument(
        "--c-rate", type=float, nargs="+", default=[1.0], help="C-Rate"
    )
    parser.add_argument(
        "--efficiency", type=float, nargs="+", default=[0.90], help="Roundtrip-Effizienz"
    )
    parser.add_argument(
        "--soc-min", type=float, default=0.10, help="Min SoC Anteil (default 0.10)"
    )
    parser.add_argument(
        "--soc-max", type=float, default=0.90, help="Max SoC Anteil (default 0.90)"
    )
    parser.add_argument(
        "--degradation", type=float, default=0.0, help="Degradationskosten EUR/kWh"
    )
    parser.add_argument(
        "--max-daily-cycles", type=float, default=None, help="Maximale Zyklen pro Tag (z.B. 1.5)"
    )
    parser.add_argument(
        "--forecast-method",
        choices=["same_weekday_avg", "rolling_mean", "weighted_history"],
        default="same_weekday_avg",
        help="Forecast-Methode",
    )
    parser.add_argument(
        "--lookback-weeks", type=int, default=4, help="Lookback gleiche Wochentage"
    )
    parser.add_argument(
        "--lookback-days", type=int, default=14, help="Lookback Rolling Mean"
    )
    parser.add_argument(
        "--compare-with-optimal",
        action="store_true",
        help="Zusätzlich Optimal-Benchmark als Obergrenze berechnen",
    )
    parser.add_argument(
        "--force-refresh", action="store_true", help="Preisdaten neu laden"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="CSV-Ausgabeverzeichnis"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug-Logging")

    # aFRR parameters
    parser.add_argument(
        "--with-afrr",
        action="store_true",
        help="aFRR-Regelenergie-Erlöse co-optimieren",
    )
    parser.add_argument(
        "--afrr-bid-fraction",
        type=float,
        default=0.95,
        help="Anteil des Marginalpreises als Gebot (default 0.95)",
    )
    parser.add_argument(
        "--afrr-fallback-activation-rate",
        type=float,
        default=0.10,
        help="Fallback-Abrufanteil ohne PICASSO-Daten (default 0.10)",
    )
    parser.add_argument(
        "--afrr-energy-bid-markup",
        type=float,
        default=0.0,
        help="Aufschlag auf Degradation für Energiegebot EUR/MWh (default 0.0)",
    )
    parser.add_argument(
        "--afrr-buffer-hours",
        type=float,
        default=1.0,
        help="SoC-Puffer für Abrufbereitschaft in Stunden (default 1.0)",
    )
    parser.add_argument(
        "--afrr-energy-price",
        type=float,
        default=100.0,
        help="Angenommener Ø aFRR-Energiepreis EUR/MWh (default 100.0)",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    # API key
    api_key = args.api_key or os.environ.get("ENTSOE_API_KEY")
    if not api_key:
        print("Fehler: ENTSO-E API Key benötigt (--api-key oder ENTSOE_API_KEY)", file=sys.stderr)
        sys.exit(1)

    # Fetch prices
    lookback = max(args.lookback_weeks * 7 + 7, args.lookback_days + 7, 60)
    da_prices = fetch_prices(api_key, args.year, lookback_days=lookback, force_refresh=args.force_refresh)

    # aFRR config & data
    afrr_config = None
    afrr_capacity_prices = None
    afrr_energy_prices = None

    if args.with_afrr:
        from .data.regelleistung_client import (
            fetch_afrr_capacity_prices,
            fetch_afrr_energy_prices,
        )

        afrr_config = AFRRConfig(
            enabled=True,
            bid_fraction=args.afrr_bid_fraction,
            energy_buffer_hours=args.afrr_buffer_hours,
            avg_energy_price_eur_mwh=args.afrr_energy_price,
            energy_bid_markup_eur_mwh=args.afrr_energy_bid_markup,
            fallback_activation_rate=args.afrr_fallback_activation_rate,
        )
        energy_bid = args.degradation * 1000 + afrr_config.energy_bid_markup_eur_mwh
        logging.info(
            "aFRR aktiviert: bid=%.0f%%, Energiegebot=%.1f EUR/MWh, buffer=%.1fh",
            afrr_config.bid_fraction * 100, energy_bid,
            afrr_config.energy_buffer_hours,
        )
        afrr_capacity_prices = fetch_afrr_capacity_prices(
            args.year, force_refresh=args.force_refresh,
        )
        afrr_energy_prices = fetch_afrr_energy_prices(
            api_key, args.year, force_refresh=args.force_refresh,
        )

    # Build parameter sets (cartesian product)
    param_sets = [
        BatteryParams(
            capacity_kwh=cap,
            c_rate=cr,
            efficiency_roundtrip=eff,
            soc_min_pct=args.soc_min,
            soc_max_pct=args.soc_max,
            degradation_cost_eur_per_kwh=args.degradation,
            max_daily_cycles=args.max_daily_cycles,
        )
        for cap, cr, eff in itertools.product(
            args.capacity, args.c_rate, args.efficiency
        )
    ]

    forecast_config = ForecastConfig(
        method=args.forecast_method,
        lookback_weeks=args.lookback_weeks,
        lookback_days=args.lookback_days,
    )

    # Run simulations
    results: list[SimulationResult] = []
    total = len(param_sets)

    for i, params in enumerate(param_sets, 1):
        logging.info(
            "Simulation %d/%d: %s kWh, C%.1f, η=%.0f%%",
            i, total, params.capacity_kwh, params.c_rate,
            params.efficiency_roundtrip * 100,
        )

        if args.with_afrr:
            # 1) DA + aFRR co-optimiert
            logging.info("  DA + aFRR co-optimiert...")
            # Use real forecast method for the forecaster, label for display
            from .forecast import create_forecaster as _create_fc
            afrr_label = ForecastConfig(
                method=f"DA+aFRR ({forecast_config.method})",
                lookback_weeks=forecast_config.lookback_weeks,
                lookback_days=forecast_config.lookback_days,
                weekday_weight=forecast_config.weekday_weight,
            )
            result_afrr = run_simulation(
                da_prices, args.year, params, afrr_label,
                forecaster=_create_fc(forecast_config),
                afrr_capacity_prices=afrr_capacity_prices,
                afrr_energy_prices=afrr_energy_prices,
                afrr_config=afrr_config,
            )
            results.append(result_afrr)

            # 2) Nur DA (Forecast)
            logging.info("  Nur DA (Forecast)...")
            result_da = run_simulation(
                da_prices, args.year, params, forecast_config,
            )
            results.append(result_da)

            # 3) DA-Optimal (perfektes Wissen)
            logging.info("  DA-Optimal (perfektes Wissen)...")
            result_optimal = run_optimal_simulation(
                da_prices, args.year, params,
            )
            results.append(result_optimal)
        else:
            result = run_simulation(
                da_prices, args.year, params, forecast_config,
            )
            results.append(result)

            if args.compare_with_optimal:
                logging.info("  + Optimal Benchmark...")
                optimal = run_optimal_simulation(
                    da_prices, args.year, params,
                )
                results.append(optimal)

    # Output
    print_results(results)

    if args.output_dir:
        export_csv(results, args.output_dir)
        logging.info("CSV-Dateien exportiert nach %s", args.output_dir)


if __name__ == "__main__":
    main()
