"""Streamlit GUI for BESS Day-Ahead Arbitrage Simulation."""

from __future__ import annotations

import os
import time as _time
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bess_arbitrage.config import AFRRConfig, BatteryParams, ForecastConfig, ThreeMarketConfig
from bess_arbitrage.data.entsoe_client import fetch_ida_prices, fetch_prices
from bess_arbitrage.data.regelleistung_client import (
    fetch_afrr_capacity_prices,
    fetch_afrr_energy_prices,
)
from bess_arbitrage.metrics import compute_annual_metrics, compute_monthly_breakdown
from bess_arbitrage.simulation import (
    SimulationResult,
    run_3market_simulation,
    run_optimal_simulation,
    run_simulation,
)

st.set_page_config(
    page_title="BESS Arbitrage Simulation",
    page_icon="🔋",
    layout="wide",
)

_MAX_LOGIN_ATTEMPTS = 5
_LOCKOUT_SECONDS = 30


def _get_credentials() -> tuple[str, str]:
    """Load credentials from st.secrets, falling back to env vars."""
    try:
        return st.secrets["auth"]["username"], st.secrets["auth"]["password"]
    except (KeyError, FileNotFoundError):
        user = os.environ.get("BESS_AUTH_USER", "")
        pw = os.environ.get("BESS_AUTH_PASS", "")
        if not user or not pw:
            st.error("Keine Zugangsdaten konfiguriert. Bitte `.streamlit/secrets.toml` oder Umgebungsvariablen setzen.")
            st.stop()
        return user, pw


def _check_auth() -> bool:
    """Show login form and return True if authenticated."""
    if st.session_state.get("authenticated"):
        return True

    st.title("BESS Arbitrage Simulation")
    st.markdown("Bitte einloggen, um die Anwendung zu nutzen.")

    attempts = st.session_state.get("_login_attempts", 0)
    lockout_until = st.session_state.get("_lockout_until", 0.0)

    if _time.time() < lockout_until:
        remaining = int(lockout_until - _time.time()) + 1
        st.error(f"Zu viele Fehlversuche. Bitte {remaining}s warten.")
        return False

    with st.form("login_form"):
        username = st.text_input("Benutzername")
        password = st.text_input("Passwort", type="password")
        submitted = st.form_submit_button("Login", type="primary")

    if submitted:
        expected_user, expected_pass = _get_credentials()
        if username == expected_user and password == expected_pass:
            st.session_state["authenticated"] = True
            st.session_state["_login_attempts"] = 0
            st.rerun()
        else:
            attempts += 1
            st.session_state["_login_attempts"] = attempts
            if attempts >= _MAX_LOGIN_ATTEMPTS:
                st.session_state["_lockout_until"] = _time.time() + _LOCKOUT_SECONDS
                st.error(f"Zu viele Fehlversuche. Gesperrt für {_LOCKOUT_SECONDS}s.")
            else:
                remaining = _MAX_LOGIN_ATTEMPTS - attempts
                st.error(f"Benutzername oder Passwort falsch. Noch {remaining} Versuche.")

    return False


MONTH_LABELS = [
    "Jan", "Feb", "Mrz", "Apr", "Mai", "Jun",
    "Jul", "Aug", "Sep", "Okt", "Nov", "Dez",
]

SEASONS = {
    "Winter (Dez-Feb)": [12, 1, 2],
    "Frühling (Mrz-Mai)": [3, 4, 5],
    "Sommer (Jun-Aug)": [6, 7, 8],
    "Herbst (Sep-Nov)": [9, 10, 11],
}


# -- Caching for expensive data fetches --

def _cached_fetch_prices(
    api_key: str, year: int, lookback_days: int, force_refresh: bool,
    start_date: str | None = None, end_date: str | None = None,
) -> pd.Series:
    return fetch_prices(api_key, year, lookback_days, force_refresh,
                        start_date=start_date, end_date=end_date)


@st.cache_data(show_spinner=False)
def _cached_fetch_ida_prices(
    api_key: str, year: int, sequence: int, force_refresh: bool,
) -> pd.Series:
    return fetch_ida_prices(api_key, year, sequence, force_refresh)


@st.cache_data(show_spinner=False)
def _cached_fetch_afrr_capacity(year: int, force_refresh: bool) -> pd.DataFrame:
    return fetch_afrr_capacity_prices(year, force_refresh)


@st.cache_data(show_spinner=False)
def _cached_fetch_afrr_energy(
    api_key: str, year: int, force_refresh: bool,
) -> pd.DataFrame:
    return fetch_afrr_energy_prices(api_key, year, force_refresh)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar() -> dict:
    """Build sidebar controls and return collected parameters."""
    st.sidebar.title("Parameter")

    with st.sidebar.expander("Allgemein", expanded=True):
        col_s, col_e = st.columns(2)
        with col_s:
            start_date = st.date_input("Start", value=date(2025, 1, 1), min_value=date(2015, 1, 1), max_value=date(2025, 12, 31))
        with col_e:
            end_date = st.date_input("Ende", value=date(2025, 12, 31), min_value=date(2015, 1, 1), max_value=date(2025, 12, 31))
        if end_date < start_date:
            st.error("Enddatum muss nach Startdatum liegen.")
        api_key = st.text_input(
            "ENTSO-E API Key",
            value=os.environ.get("ENTSOE_API_KEY", "033c1e00-14de-4c1a-ba5f-d1a4229414d3"),
            type="password",
        )
        force_refresh = st.checkbox("Force Refresh (Cache ignorieren)", value=False)

    with st.sidebar.expander("Batterie", expanded=True):
        capacity = st.number_input("Kapazität (kWh)", 1.0, 10000.0, 1000.0, step=1.0)
        c_rate = st.number_input("C-Rate", 0.1, 10.0, 0.5, step=0.1)
        efficiency = st.slider("Roundtrip-Effizienz", 0.50, 1.00, 0.85, 0.01)
        col1, col2 = st.columns(2)
        with col1:
            soc_min = st.number_input("SoC Min (%)", 0, 50, 10, step=5) / 100
        with col2:
            soc_max = st.number_input("SoC Max (%)", 50, 100, 100, step=5) / 100
        degradation = st.number_input(
            "Degradationskosten (EUR/kWh)", 0.0, 1.0, 0.0, step=0.01, format="%.3f",
        )
        max_cycles_on = st.checkbox("Max. Tageszyklen begrenzen", value=True)
        max_cycles = (
            st.number_input("Max. Zyklen/Tag", 0.5, 10.0, 1.0, step=0.5)
            if max_cycles_on else None
        )

    with st.sidebar.expander("Forecast", expanded=False):
        method = st.selectbox(
            "Methode",
            ["same_weekday_avg", "rolling_mean", "weighted_history"],
            index=2,
        )
        if method == "same_weekday_avg":
            lookback_weeks = st.number_input("Lookback (Wochen)", 1, 52, 4, step=1)
            lookback_days = 14
        elif method == "rolling_mean":
            lookback_weeks = 4
            lookback_days = st.number_input("Lookback (Tage)", 1, 365, 14, step=1)
        else:
            lookback_weeks = st.number_input("Lookback (Wochen)", 1, 52, 4, step=1)
            lookback_days = st.number_input("Lookback (Tage)", 1, 365, 14, step=1)

    with st.sidebar.expander("aFRR Co-Optimierung", expanded=False):
        afrr_enabled = st.checkbox("aFRR aktivieren", value=False)
        if afrr_enabled:
            bid_fraction = st.slider("Bid Fraction", 0.50, 1.00, 0.95, 0.01)
            activation_rate = st.slider("Fallback Activation Rate", 0.01, 0.50, 0.10, 0.01)
            markup = st.number_input(
                "Energy Bid Markup (EUR/MWh)", 0.0, 100.0, 0.0, step=1.0,
            )
            buffer_hours = st.number_input(
                "Energy Buffer (h)", 0.0, 4.0, 1.0, step=0.5,
            )
            energy_price = st.number_input(
                "Fallback Energy Price (EUR/MWh)", 0.0, 500.0, 100.0, step=10.0,
            )
        else:
            bid_fraction = 0.95
            activation_rate = 0.10
            markup = 0.0
            buffer_hours = 1.0
            energy_price = 100.0

    with st.sidebar.expander("3-Markt Optimierung", expanded=False):
        three_market_enabled = st.checkbox("3-Markt aktivieren", value=False)
        if three_market_enabled:
            ida_sequence = st.selectbox("IDA-Sequenz", [1, 2, 3], index=0)
            st.caption("IDA-Spread (Fallback wenn ENTSO-E keine Daten liefert)")
            ida_spread_mean = st.number_input(
                "IDA Spread μ (EUR/MWh)", -20.0, 20.0, 1.5, step=0.5,
            )
            ida_spread_std = st.number_input(
                "IDA Spread σ (EUR/MWh)", 0.1, 30.0, 4.0, step=0.5,
            )
            idc_enabled = st.checkbox("IDC aktivieren (Spread-Modell)", value=False)
            if idc_enabled:
                idc_spread_mean = st.number_input(
                    "IDC Spread μ (EUR/MWh)", -20.0, 20.0, 2.0, step=0.5,
                )
                idc_spread_std = st.number_input(
                    "IDC Spread σ (EUR/MWh)", 0.1, 30.0, 5.0, step=0.5,
                )
            else:
                idc_spread_mean = 2.0
                idc_spread_std = 5.0
        else:
            ida_sequence = 1
            ida_spread_mean = 1.5
            ida_spread_std = 4.0
            idc_enabled = False
            idc_spread_mean = 2.0
            idc_spread_std = 5.0

    with st.sidebar.expander("Vergleich", expanded=False):
        compare_optimal = st.checkbox("Optimal-Benchmark berechnen", value=False)

    run_clicked = st.sidebar.button("Simulation starten", type="primary", use_container_width=True)

    return {
        "year": start_date.year,
        "start_date": start_date,
        "end_date": end_date,
        "api_key": api_key,
        "force_refresh": force_refresh,
        "battery": BatteryParams(
            capacity_kwh=capacity,
            c_rate=c_rate,
            efficiency_roundtrip=efficiency,
            soc_min_pct=soc_min,
            soc_max_pct=soc_max,
            degradation_cost_eur_per_kwh=degradation,
            max_daily_cycles=max_cycles,
        ),
        "forecast": ForecastConfig(
            method=method,
            lookback_weeks=int(lookback_weeks),
            lookback_days=int(lookback_days),
        ),
        "afrr_enabled": afrr_enabled,
        "afrr_config": AFRRConfig(
            enabled=afrr_enabled,
            bid_fraction=bid_fraction,
            fallback_activation_rate=activation_rate,
            energy_bid_markup_eur_mwh=markup,
            energy_buffer_hours=buffer_hours,
            avg_energy_price_eur_mwh=energy_price,
        ),
        "three_market_enabled": three_market_enabled,
        "three_market_config": ThreeMarketConfig(
            enabled=three_market_enabled,
            ida_sequence=int(ida_sequence),
            ida_spread_mean=ida_spread_mean,
            ida_spread_std=ida_spread_std,
            idc_enabled=idc_enabled,
            idc_spread_mean=idc_spread_mean,
            idc_spread_std=idc_spread_std,
        ),
        "compare_optimal": compare_optimal,
        "run": run_clicked,
    }


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------

def _run_pipeline(cfg: dict) -> None:
    """Execute simulation pipeline and store results in session state."""
    results: dict[str, SimulationResult] = {}
    metrics: dict[str, dict] = {}
    monthly: dict[str, pd.DataFrame] = {}

    status = st.status("Simulation läuft ...", expanded=True)
    progress = st.progress(0)
    timings: list[str] = []

    steps = 2 + (1 if cfg["afrr_enabled"] else 0) + (1 if cfg["three_market_enabled"] else 0) + (1 if cfg["compare_optimal"] else 0)
    step = 0

    # Step 1: Fetch DA prices
    status.update(label="Preisdaten laden ...")
    t0 = _time.perf_counter()
    prices = _cached_fetch_prices(
        cfg["api_key"], cfg["year"],
        lookback_days=60,
        force_refresh=cfg["force_refresh"],
        start_date=str(cfg["start_date"]),
        end_date=str(cfg["end_date"]),
    )
    timings.append(f"DA-Preise: {_time.perf_counter() - t0:.1f}s")
    step += 1
    progress.progress(step / steps)

    # Step 2 (optional): Fetch aFRR data
    afrr_cap = None
    afrr_energy = None
    if cfg["afrr_enabled"]:
        status.update(label="aFRR-Daten laden ...")
        t0 = _time.perf_counter()
        afrr_cap = _cached_fetch_afrr_capacity(cfg["year"], cfg["force_refresh"])
        timings.append(f"aFRR-Kapazität: {_time.perf_counter() - t0:.1f}s")
        t0 = _time.perf_counter()
        afrr_energy = _cached_fetch_afrr_energy(cfg["api_key"], cfg["year"], cfg["force_refresh"])
        timings.append(f"aFRR-Energie: {_time.perf_counter() - t0:.1f}s")
        step += 1
        progress.progress(step / steps)

    # Step 3: Run main simulation (only selected date range)
    n_days = (cfg["end_date"] - cfg["start_date"]).days + 1
    status.update(label=f"Simulation ({n_days} Tage) ...")
    t0 = _time.perf_counter()
    sim_kwargs = dict(
        prices=prices,
        year=cfg["year"],
        params=cfg["battery"],
        forecast_config=cfg["forecast"],
        start_date=cfg["start_date"],
        end_date=cfg["end_date"],
    )
    if cfg["afrr_enabled"]:
        sim_kwargs.update(
            afrr_capacity_prices=afrr_cap,
            afrr_energy_prices=afrr_energy,
            afrr_config=cfg["afrr_config"],
        )
    result = run_simulation(**sim_kwargs)
    timings.append(f"Simulation: {_time.perf_counter() - t0:.1f}s")
    label = f"DA+aFRR ({cfg['forecast'].method})" if cfg["afrr_enabled"] else cfg["forecast"].method
    results[label] = result
    metrics[label] = compute_annual_metrics(result)
    monthly[label] = compute_monthly_breakdown(result)
    step += 1
    progress.progress(step / steps)

    # Step 4 (optional): 3-Market simulation
    if cfg["three_market_enabled"]:
        # IDA prices via spread model (ENTSO-E has no IDA data for DE)
        ida_prices = None
        st.info("IDA-Preise: Spread-Modell (ENTSO-E liefert keine IDA-Daten für DE).")

        status.update(label=f"3-Markt Simulation ({n_days} Tage) ...")
        t0 = _time.perf_counter()
        result_3m = run_3market_simulation(
            da_prices=prices,
            ida_prices=ida_prices,
            year=cfg["year"],
            params=cfg["battery"],
            forecast_config=cfg["forecast"],
            three_market_config=cfg["three_market_config"],
            start_date=cfg["start_date"],
            end_date=cfg["end_date"],
        )
        timings.append(f"3-Markt: {_time.perf_counter() - t0:.1f}s")
        lbl_3m = "DA+IDA(Spread)"
        if cfg["three_market_config"].idc_enabled:
            lbl_3m += "+IDC"
        lbl_3m += f" ({cfg['forecast'].method})"
        results[lbl_3m] = result_3m
        metrics[lbl_3m] = compute_annual_metrics(result_3m)
        monthly[lbl_3m] = compute_monthly_breakdown(result_3m)
        step += 1
        progress.progress(step / steps)

    # Step 5 (optional): Optimal benchmark
    if cfg["compare_optimal"]:
        status.update(label=f"Optimal-Benchmark ({n_days} Tage) ...")
        t0 = _time.perf_counter()
        opt_kwargs = dict(
            prices=prices, year=cfg["year"], params=cfg["battery"],
            start_date=cfg["start_date"], end_date=cfg["end_date"],
        )
        if cfg["afrr_enabled"]:
            opt_kwargs.update(
                afrr_capacity_prices=afrr_cap,
                afrr_energy_prices=afrr_energy,
                afrr_config=cfg["afrr_config"],
            )
        opt_result = run_optimal_simulation(**opt_kwargs)
        timings.append(f"Benchmark: {_time.perf_counter() - t0:.1f}s")
        opt_label = "DA-Optimal" + (" +aFRR" if cfg["afrr_enabled"] else "")
        results[opt_label] = opt_result
        metrics[opt_label] = compute_annual_metrics(opt_result)
        monthly[opt_label] = compute_monthly_breakdown(opt_result)
        step += 1
        progress.progress(step / steps)

    progress.progress(1.0)
    status.update(label=f"Fertig — {' | '.join(timings)}", state="complete", expanded=False)

    st.session_state["results"] = results
    st.session_state["metrics"] = metrics
    st.session_state["monthly"] = monthly


# ---------------------------------------------------------------------------
# Tab 1: Ergebnisse
# ---------------------------------------------------------------------------

def _render_results_tab() -> None:
    metrics = st.session_state["metrics"]
    results = st.session_state["results"]

    for label, m in metrics.items():
        st.subheader(label)
        cols = st.columns(4)
        cols[0].metric("Gesamterlös", f"{m['total_revenue_eur']:,.2f} EUR")
        cols[1].metric("Nettoerlös", f"{m['net_revenue_eur']:,.2f} EUR")
        cols[2].metric("EUR / kWh Kapazität", f"{m['revenue_per_kwh_eur']:,.2f}")
        cols[3].metric("Äquivalente Zyklen", f"{m['equivalent_cycles']:,.1f}")

        if "afrr_revenue_eur" in m:
            st.caption("Erlös-Aufteilung (aFRR)")
            sub = st.columns(3)
            sub[0].metric("DA-Erlös", f"{m['da_revenue_eur']:,.2f} EUR")
            sub[1].metric("Leistungspreis (LP)", f"{m['capacity_revenue_eur']:,.2f} EUR")
            sub[2].metric("Arbeitspreis (AP)", f"{m['energy_revenue_eur']:,.2f} EUR")

        if "ida_revenue_eur" in m:
            st.caption("Erlös-Aufteilung (3-Markt)")
            sub = st.columns(3)
            sub[0].metric("DA-Erlös", f"{m['da_revenue_eur']:,.2f} EUR")
            sub[1].metric("IDA-Erlös", f"{m['ida_revenue_eur']:,.2f} EUR ({m.get('ida_share_pct', 0):.1f}%)")
            idc_val = m.get('idc_revenue_eur', 0)
            sub[2].metric("IDC-Erlös", f"{idc_val:,.2f} EUR ({m.get('idc_share_pct', 0):.1f}%)")

        st.divider()

    # Comparison table if multiple strategies
    if len(metrics) > 1:
        st.subheader("Strategievergleich")
        df = pd.DataFrame(metrics).T
        display_cols = [
            c for c in [
                "total_revenue_eur", "net_revenue_eur", "revenue_per_kwh_eur",
                "equivalent_cycles", "avg_spread_ct_kwh",
                "da_revenue_eur", "afrr_revenue_eur", "afrr_share_pct",
                "ida_revenue_eur", "ida_share_pct",
                "idc_revenue_eur", "idc_share_pct",
            ] if c in df.columns
        ]
        st.dataframe(df[display_cols], use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 2: Monatlich
# ---------------------------------------------------------------------------

def _render_monthly_tab() -> None:
    monthly_all = st.session_state["monthly"]
    metrics = st.session_state["metrics"]

    for label, monthly in monthly_all.items():
        if monthly.empty:
            continue

        st.subheader(label)

        has_afrr = "afrr_revenue_eur" in monthly.columns
        has_3m = "ida_revenue_eur" in monthly.columns

        fig = go.Figure()
        x = [MONTH_LABELS[m - 1] for m in monthly.index]

        if has_3m:
            fig.add_trace(go.Bar(
                name="DA", x=x, y=monthly["da_revenue_eur"],
                marker_color="#2196F3",
            ))
            fig.add_trace(go.Bar(
                name="IDA", x=x, y=monthly["ida_revenue_eur"],
                marker_color="#FF9800",
            ))
            if "idc_revenue_eur" in monthly.columns:
                fig.add_trace(go.Bar(
                    name="IDC", x=x, y=monthly["idc_revenue_eur"],
                    marker_color="#9C27B0",
                ))
            fig.update_layout(barmode="stack")
        elif has_afrr:
            fig.add_trace(go.Bar(
                name="DA", x=x, y=monthly["da_revenue_eur"],
                marker_color="#2196F3",
            ))
            fig.add_trace(go.Bar(
                name="LP (Kapazität)", x=x, y=monthly["capacity_revenue_eur"],
                marker_color="#FF9800",
            ))
            fig.add_trace(go.Bar(
                name="AP (Energie)", x=x, y=monthly["energy_revenue_eur"],
                marker_color="#4CAF50",
            ))
            fig.update_layout(barmode="stack")
        else:
            fig.add_trace(go.Bar(
                name="Erlös", x=x, y=monthly["revenue_eur"],
                marker_color="#2196F3",
            ))

        fig.update_layout(
            title=f"Monatliche Erlöse – {label}",
            yaxis_title="EUR",
            xaxis_title="Monat",
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(monthly.round(2), use_container_width=True)
        st.divider()


# ---------------------------------------------------------------------------
# Tab 3: Beste Tage
# ---------------------------------------------------------------------------

def _render_day_tab() -> None:
    results = st.session_state["results"]

    label = next(iter(results))
    result = results[label]
    df = result.hourly_log

    if df.empty:
        st.warning("Keine Daten vorhanden.")
        return

    # -- Compute daily summaries for best/worst days --
    daily = df.groupby(df.index.date)
    has_afrr = "afrr_revenue_eur" in df.columns

    if has_afrr:
        da_daily = (df["revenue_eur"] - df["afrr_revenue_eur"]).groupby(df.index.date).sum()
        afrr_daily = df["afrr_revenue_eur"].groupby(df.index.date).sum()
    else:
        da_daily = df["revenue_eur"].groupby(df.index.date).sum()

    best_da_day = da_daily.idxmax()
    worst_da_day = da_daily.idxmin()

    # -- Display best/worst day cards --
    st.markdown("##### Highlights")
    if has_afrr:
        best_afrr_day = afrr_daily.idxmax()
        worst_afrr_day = afrr_daily.idxmin()
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            if st.button(
                f"**Bester DA-Tag**\n\n{best_da_day:%a %d.%m.%Y}\n\n{da_daily[best_da_day]:+,.2f} EUR",
                use_container_width=True, key="btn_best_da",
            ):
                st.session_state["_day_select"] = best_da_day
        with c2:
            if st.button(
                f"**Schlechtester DA-Tag**\n\n{worst_da_day:%a %d.%m.%Y}\n\n{da_daily[worst_da_day]:+,.2f} EUR",
                use_container_width=True, key="btn_worst_da",
            ):
                st.session_state["_day_select"] = worst_da_day
        with c3:
            if st.button(
                f"**Bester aFRR-Tag**\n\n{best_afrr_day:%a %d.%m.%Y}\n\n{afrr_daily[best_afrr_day]:+,.2f} EUR",
                use_container_width=True, key="btn_best_afrr",
            ):
                st.session_state["_day_select"] = best_afrr_day
        with c4:
            if st.button(
                f"**Schlechtester aFRR-Tag**\n\n{worst_afrr_day:%a %d.%m.%Y}\n\n{afrr_daily[worst_afrr_day]:+,.2f} EUR",
                use_container_width=True, key="btn_worst_afrr",
            ):
                st.session_state["_day_select"] = worst_afrr_day
    else:
        c1, c2 = st.columns(2)
        with c1:
            if st.button(
                f"**Bester DA-Tag**\n\n{best_da_day:%a %d.%m.%Y}\n\n{da_daily[best_da_day]:+,.2f} EUR",
                use_container_width=True, key="btn_best_da",
            ):
                st.session_state["_day_select"] = best_da_day
        with c2:
            if st.button(
                f"**Schlechtester DA-Tag**\n\n{worst_da_day:%a %d.%m.%Y}\n\n{da_daily[worst_da_day]:+,.2f} EUR",
                use_container_width=True, key="btn_worst_da",
            ):
                st.session_state["_day_select"] = worst_da_day

    st.divider()

    # -- Day selector with pre-selection from highlight buttons --
    available_days = sorted(set(df.index.date))
    pre_selected = st.session_state.get("_day_select")
    default_idx = available_days.index(pre_selected) if pre_selected in available_days else 0
    selected_day = st.selectbox(
        "Tag auswählen",
        available_days,
        index=default_idx,
        format_func=lambda d: d.strftime("%a %d.%m.%Y"),
    )

    day_data = df[df.index.date == selected_day]
    if day_data.empty:
        return

    day_rev = day_data["revenue_eur"].sum()
    st.subheader(f"{selected_day} — {day_rev:,.2f} EUR ({label})")

    hours = list(range(len(day_data)))
    prices_arr = day_data["price_eur_mwh"].values
    forecast_arr = day_data["forecast_eur_mwh"].values
    charge_arr = day_data["charge_kw"].values
    discharge_arr = day_data["discharge_kw"].values
    soc_arr = day_data["soc_kwh"].values
    rev_arr = day_data["revenue_eur"].values

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=("Preis & Forecast", "Laden/Entladen & SoC", "Stündlicher Erlös"),
        vertical_spacing=0.08,
        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
    )

    # Row 1: Price + Forecast
    fig.add_trace(go.Scatter(
        x=hours, y=prices_arr, name="Preis",
        line=dict(color="#2196F3"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=hours, y=forecast_arr, name="Forecast",
        line=dict(color="#FF9800", dash="dash"),
    ), row=1, col=1)
    fig.update_yaxes(title_text="EUR/MWh", row=1, col=1)

    # Row 2: Charge/Discharge bars + SoC line (secondary y-axis)
    fig.add_trace(go.Bar(
        x=hours, y=charge_arr, name="Laden",
        marker_color="#4CAF50", opacity=0.7,
    ), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Bar(
        x=hours, y=[-d for d in discharge_arr], name="Entladen",
        marker_color="#F44336", opacity=0.7,
    ), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(
        x=hours, y=soc_arr, name="SoC",
        line=dict(color="#9C27B0", width=2),
    ), row=2, col=1, secondary_y=True)
    fig.update_yaxes(title_text="kW", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="kWh (SoC)", row=2, col=1, secondary_y=True, showgrid=False)

    # Row 3: Hourly revenue
    colors = ["#4CAF50" if r >= 0 else "#F44336" for r in rev_arr]
    fig.add_trace(go.Bar(
        x=hours, y=rev_arr, name="Erlös",
        marker_color=colors,
    ), row=3, col=1)
    fig.update_yaxes(title_text="EUR", row=3, col=1)
    fig.update_xaxes(title_text="Stunde", row=3, col=1)

    fig.update_layout(
        height=700, showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not _check_auth():
        return

    st.title("BESS Day-Ahead Arbitrage Simulation")

    cfg = _render_sidebar()

    if cfg["run"]:
        if not cfg["api_key"]:
            st.error("Bitte ENTSO-E API Key angeben (Sidebar oder ENV `ENTSOE_API_KEY`).")
            return
        _run_pipeline(cfg)

    if "results" not in st.session_state:
        st.info("Parameter in der Sidebar konfigurieren und 'Simulation starten' klicken.")
        return

    tab1, tab2, tab3 = st.tabs(["Ergebnisse", "Monatlich", "Tagesansicht"])
    with tab1:
        _render_results_tab()
    with tab2:
        _render_monthly_tab()
    with tab3:
        _render_day_tab()


if __name__ == "__main__":
    main()
