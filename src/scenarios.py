"""Indian state-wise CBAM export clusters, RTC Hybrid RE decarbonization IRR solver & charts."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.cbam_model import (
    PRODUCTION_ROUTES,
    STATE_GRID_EF_TCO2_PER_MWH,
    compute_cbam_exposure,
)


# Representative Indian EU-bound industrial export clusters across five states.
# Columns: state, route_id, cluster_name, annual_eu_export_kt, baseline_re_share, target_re_share,
#          avoided_marginal_power_inr_kwh (variable grid energy or captive coal fuel+O&M, excl. fixed demand),
#          open_access_wheeling_banking_inr_kwh (state CSS/wheeling/transmission/banking losses).
INDIA_EXPORT_SCENARIOS = [
    ("Gujarat", "steel_eaf_scrap", "Hazira-Kutch Coastal EAF Cluster", 380.0, 0.30, 0.85, 5.45, 2.25),
    ("Gujarat", "cement_ppc_slag", "Saurashtra Port Blended Cement", 620.0, 0.30, 0.85, 5.20, 2.25),
    ("Odisha", "steel_bf_bof", "Kalinganagar Integrated BF-BOF", 850.0, 0.10, 0.75, 4.10, 2.15),
    ("Odisha", "aluminum_coal_captive", "Angul-Jharsuguda Smelter Belt", 240.0, 0.05, 0.70, 3.65, 2.10),
    ("Maharashtra", "steel_eaf_scrap", "Pune-Raigad Auto Grade Steel", 310.0, 0.25, 0.85, 6.20, 2.65),
    ("Maharashtra", "cement_opc", "Chandrapur-Mumbai Export Cement", 410.0, 0.15, 0.80, 5.95, 2.65),
    ("Tamil Nadu", "steel_eaf_scrap", "Salem-Chennai Specialty EAF", 260.0, 0.40, 0.90, 5.85, 2.40),
    ("Tamil Nadu", "cement_ppc_slag", "Ariyalur-Tuticorin Export Cement", 540.0, 0.35, 0.90, 5.60, 2.40),
    ("Jharkhand", "steel_bf_bof", "Jamshedpur-Bokaro Integrated Steel", 720.0, 0.08, 0.75, 4.35, 2.20),
    ("Jharkhand", "aluminum_coal_captive", "Muri-Ranchi Captive Smelter", 145.0, 0.05, 0.70, 3.85, 2.15),
]


def generate_export_scenarios_csv(output_path: Path) -> pd.DataFrame:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        INDIA_EXPORT_SCENARIOS,
        columns=[
            "state",
            "route_id",
            "cluster_name",
            "annual_eu_export_kt",
            "baseline_re_share",
            "target_re_share",
            "avoided_marginal_power_inr_kwh",
            "open_access_wheeling_banking_inr_kwh",
        ],
    )
    df["state_grid_ef_tco2_per_mwh"] = df["state"].map(STATE_GRID_EF_TCO2_PER_MWH)
    df.to_csv(output_path, index=False)
    return df


def _solve_irr(cashflows: np.ndarray) -> float:
    """Compute exact internal rate of return via Brent root finding on NPV(r) = 0."""
    periods = np.arange(len(cashflows), dtype=float)

    def npv(rate: float) -> float:
        return float(np.sum(cashflows / ((1.0 + rate) ** periods)))

    if npv(-0.45) * npv(2.5) > 0:
        return float("nan")
    return float(brentq(npv, -0.45, 2.5, maxiter=200))


def evaluate_state_ppa_decarbonization(
    scenarios_df: pd.DataFrame,
    eu_ets_price_eur_per_t: float = 85.0,
    india_ccts_price_inr_per_t: float = 1200.0,
    eur_to_inr: float = 90.0,
    re_capex_inr_cr_per_mw: float = 8.4,
    rtc_hybrid_cuf: float = 0.50,
    project_life_years: int = 15,
) -> pd.DataFrame:
    """
    Evaluate group-captive RTC Solar+Wind+BESS Hybrid RE investment (2026-2040) per state cluster:
      - Capex: INR 8.4 Cr/MW installed firm RTC hybrid (solar+wind oversized + 2h BESS) at 50% CUF.
      - Operating costs: plant O&M (2.0% capex/yr) + state open-access wheeling/banking/transmission charges.
      - Cash inflows: avoided marginal energy cost + avoided EU CBAM border tariff (2026-2034 ramp, 100% post-2034).
    """
    records = []
    for _, row in scenarios_df.iterrows():
        route = PRODUCTION_ROUTES[row["route_id"]]
        export_tonnes = row["annual_eu_export_kt"] * 1000.0
        delta_re_share = max(row["target_re_share"] - row["baseline_re_share"], 0.0)
        incremental_re_mwh_yr = export_tonnes * route.electricity_mwh_per_t * delta_re_share

        required_mw = incremental_re_mwh_yr / (8760.0 * rtc_hybrid_cuf)
        capex_inr_cr = required_mw * re_capex_inr_cr_per_mw
        om_inr_cr_yr = capex_inr_cr * 0.020

        net_tariff_spread = row["avoided_marginal_power_inr_kwh"] - row["open_access_wheeling_banking_inr_kwh"]
        power_savings_inr_cr_yr = (incremental_re_mwh_yr * 1000.0 * net_tariff_spread) / 1e7

        cbam_2030_base = compute_cbam_exposure(
            row["route_id"], row["state"], 2030, eu_ets_price_eur_per_t, india_ccts_price_inr_per_t, eur_to_inr,
            re_ppa_share=row["baseline_re_share"], include_all_indirect=True,
        )
        cbam_2030_re = compute_cbam_exposure(
            row["route_id"], row["state"], 2030, eu_ets_price_eur_per_t, india_ccts_price_inr_per_t, eur_to_inr,
            re_ppa_share=row["target_re_share"], include_all_indirect=True,
        )
        cbam_2034_base = compute_cbam_exposure(
            row["route_id"], row["state"], 2034, eu_ets_price_eur_per_t, india_ccts_price_inr_per_t, eur_to_inr,
            re_ppa_share=row["baseline_re_share"], include_all_indirect=True,
        )
        cbam_2034_re = compute_cbam_exposure(
            row["route_id"], row["state"], 2034, eu_ets_price_eur_per_t, india_ccts_price_inr_per_t, eur_to_inr,
            re_ppa_share=row["target_re_share"], include_all_indirect=True,
        )

        cashflows_with_cbam = [-capex_inr_cr]
        cashflows_power_only = [-capex_inr_cr]
        total_cbam_saved_inr_cr = 0.0

        for t in range(project_life_years):
            cal_year = min(2026 + t, 2034)
            base_yr = compute_cbam_exposure(
                row["route_id"], row["state"], cal_year, eu_ets_price_eur_per_t, india_ccts_price_inr_per_t, eur_to_inr,
                re_ppa_share=row["baseline_re_share"], include_all_indirect=True,
            )
            re_yr = compute_cbam_exposure(
                row["route_id"], row["state"], cal_year, eu_ets_price_eur_per_t, india_ccts_price_inr_per_t, eur_to_inr,
                re_ppa_share=row["target_re_share"], include_all_indirect=True,
            )
            cbam_saved_inr_cr = ((base_yr["cbam_tariff_inr_per_t"] - re_yr["cbam_tariff_inr_per_t"]) * export_tonnes) / 1e7
            total_cbam_saved_inr_cr += cbam_saved_inr_cr
            cashflows_power_only.append(power_savings_inr_cr_yr - om_inr_cr_yr)
            cashflows_with_cbam.append(cbam_saved_inr_cr + power_savings_inr_cr_yr - om_inr_cr_yr)

        cf_cbam = np.array(cashflows_with_cbam, dtype=float)
        cf_power = np.array(cashflows_power_only, dtype=float)
        irr_cbam_pct = _solve_irr(cf_cbam) * 100.0
        irr_power_pct = _solve_irr(cf_power) * 100.0
        discount_rate = 0.11
        npv_inr_cr = float(np.sum(cf_cbam / ((1.0 + discount_rate) ** np.arange(len(cf_cbam)))))

        records.append(
            {
                "state": row["state"],
                "cluster_name": row["cluster_name"],
                "commodity": route.commodity,
                "route_id": row["route_id"],
                "annual_eu_export_kt": row["annual_eu_export_kt"],
                "required_hybrid_re_mw": round(required_mw, 1),
                "re_capex_inr_cr": round(capex_inr_cr, 1),
                "cbam_2030_base_eur_per_t": cbam_2030_base["cbam_tariff_eur_per_t"],
                "cbam_2030_re_eur_per_t": cbam_2030_re["cbam_tariff_eur_per_t"],
                "cbam_2034_base_eur_per_t": cbam_2034_base["cbam_tariff_eur_per_t"],
                "cbam_2034_re_eur_per_t": cbam_2034_re["cbam_tariff_eur_per_t"],
                "annual_2034_cbam_saved_inr_cr": round(
                    ((cbam_2034_base["cbam_tariff_inr_per_t"] - cbam_2034_re["cbam_tariff_inr_per_t"]) * export_tonnes) / 1e7,
                    2,
                ),
                "lifetime_15yr_cbam_saved_inr_cr": round(total_cbam_saved_inr_cr, 1),
                "npv_11pct_inr_cr": round(npv_inr_cr, 1),
                "power_only_irr_pct": round(irr_power_pct, 2),
                "ppa_decarbonization_irr_pct": round(irr_cbam_pct, 2),
            }
        )

    return pd.DataFrame(records).sort_values("ppa_decarbonization_irr_pct", ascending=False)


def plot_cbam_analysis(trajectory_df: pd.DataFrame, irr_df: pd.DataFrame, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), dpi=150)

    for _, grp in trajectory_df.groupby("route_id"):
        ax1.plot(
            grp["year"],
            grp["tariff_pct_of_fob"],
            marker="o",
            linewidth=2.0,
            label=grp["route_name"].iloc[0],
        )
    ax1.set_xlabel("CBAM Compliance Year", fontsize=9.5)
    ax1.set_ylabel("Net CBAM Tariff (% of FOB Export Price)", fontsize=9.5)
    ax1.set_title("2026-2034 CBAM Export Tariff Ramp (ETS EUR 85/t, CCTS INR 1,200/t)", fontsize=10.2, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=7.6, loc="upper left")

    ordered = irr_df.sort_values("ppa_decarbonization_irr_pct", ascending=True)
    y = np.arange(len(ordered))
    labels = [f"{r.state} - {r.commodity}\n({r.route_id.split('_', 1)[1]})" for r in ordered.itertuples()]
    h = 0.36
    ax2.barh(y - h / 2, ordered["power_only_irr_pct"], height=h, color="#8d99ae", label="Power Arbitrage Only IRR")
    bars = ax2.barh(y + h / 2, ordered["ppa_decarbonization_irr_pct"], height=h, color="#2a9d8f", label="With CBAM Savings IRR")
    ax2.axvline(11.0, color="#c1121f", linestyle="--", linewidth=1.2, label="11% WACC Hurdle")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlabel("15-Year RTC Hybrid RE Project IRR (%)", fontsize=9.5)
    ax2.set_title("EU CBAM Uplift on Indian State RE Decarbonization IRR", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=7.8, loc="lower right")
    for bar, val in zip(bars, ordered["ppa_decarbonization_irr_pct"]):
        ax2.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=7.8)
    ax2.set_xlim(left=0, right=ordered["ppa_decarbonization_irr_pct"].max() * 1.18)

    fig.suptitle("EU CBAM Impact on Indian Steel, Aluminum & Cement Exports", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
