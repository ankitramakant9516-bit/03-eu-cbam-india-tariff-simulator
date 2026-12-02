"""EU CBAM embedded emissions & border tariff model for Indian Steel, Aluminum & Cement."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


# Statutory EU ETS free allocation phase-out schedule per Regulation (EU) 2023/956 Art. 31.
# Value represents CBAM phase-in factor = (1 - remaining EU ETS free allocation share).
CBAM_PHASE_IN_FACTOR: dict[int, float] = {
    2026: 0.025,
    2027: 0.050,
    2028: 0.100,
    2029: 0.225,
    2030: 0.485,
    2031: 0.610,
    2032: 0.735,
    2033: 0.860,
    2034: 1.000,
}

# CEA CO2 Baseline Database v19.0 calibrated state grid emission factors (tCO2/MWh).
STATE_GRID_EF_TCO2_PER_MWH: dict[str, float] = {
    "Gujarat": 0.684,
    "Odisha": 0.912,
    "Maharashtra": 0.742,
    "Tamil Nadu": 0.562,
    "Jharkhand": 0.945,
}


@dataclass(frozen=True)
class ProductionRoute:
    route_id: str
    commodity: str
    route_name: str
    direct_tco2e_per_t: float
    electricity_mwh_per_t: float
    eu_ets_benchmark_tco2e_per_t: float
    default_re_ppa_share: float
    # Under EU CBAM Implementing Reg. 2023/1773, cement always counts indirect electricity,
    # and captive coal power plants physically wired to Indian smelters count as direct/chargeable emissions.
    indirect_cbam_chargeable: bool
    fob_price_eur_per_t: float
    baseline_ebitda_margin_pct: float
    captive_coal_ef_override: float | None = None


PRODUCTION_ROUTES: dict[str, ProductionRoute] = {
    "steel_bf_bof": ProductionRoute(
        route_id="steel_bf_bof",
        commodity="Steel",
        route_name="Steel (BF-BOF Integrated)",
        direct_tco2e_per_t=2.12,
        electricity_mwh_per_t=0.58,
        eu_ets_benchmark_tco2e_per_t=1.328,
        default_re_ppa_share=0.10,
        indirect_cbam_chargeable=False,
        fob_price_eur_per_t=620.0,
        baseline_ebitda_margin_pct=14.0,
    ),
    "steel_eaf_scrap": ProductionRoute(
        route_id="steel_eaf_scrap",
        commodity="Steel",
        route_name="Steel (EAF Scrap-Based)",
        direct_tco2e_per_t=0.42,
        electricity_mwh_per_t=0.65,
        eu_ets_benchmark_tco2e_per_t=0.283,
        default_re_ppa_share=0.35,
        indirect_cbam_chargeable=True,
        fob_price_eur_per_t=660.0,
        baseline_ebitda_margin_pct=15.0,
    ),
    "aluminum_coal_captive": ProductionRoute(
        route_id="aluminum_coal_captive",
        commodity="Aluminum",
        route_name="Aluminum (Coal-Captive Smelting)",
        direct_tco2e_per_t=1.68,
        electricity_mwh_per_t=14.20,
        eu_ets_benchmark_tco2e_per_t=1.464,
        default_re_ppa_share=0.05,
        indirect_cbam_chargeable=True,
        fob_price_eur_per_t=2350.0,
        baseline_ebitda_margin_pct=16.5,
        captive_coal_ef_override=0.96,
    ),
    "aluminum_re_ppa": ProductionRoute(
        route_id="aluminum_re_ppa",
        commodity="Aluminum",
        route_name="Aluminum (Renewable-PPA Smelting)",
        direct_tco2e_per_t=1.62,
        electricity_mwh_per_t=14.00,
        eu_ets_benchmark_tco2e_per_t=1.464,
        default_re_ppa_share=0.85,
        indirect_cbam_chargeable=True,
        fob_price_eur_per_t=2390.0,
        baseline_ebitda_margin_pct=17.0,
    ),
    "cement_opc": ProductionRoute(
        route_id="cement_opc",
        commodity="Cement",
        route_name="Cement (OPC Clinker-Heavy, 92%)",
        direct_tco2e_per_t=0.78,
        electricity_mwh_per_t=0.105,
        eu_ets_benchmark_tco2e_per_t=0.693,
        default_re_ppa_share=0.15,
        indirect_cbam_chargeable=True,
        fob_price_eur_per_t=92.0,
        baseline_ebitda_margin_pct=18.0,
    ),
    "cement_ppc_slag": ProductionRoute(
        route_id="cement_ppc_slag",
        commodity="Cement",
        route_name="Cement (Blended PPC / Slag, 62%)",
        direct_tco2e_per_t=0.52,
        electricity_mwh_per_t=0.095,
        eu_ets_benchmark_tco2e_per_t=0.693,
        default_re_ppa_share=0.35,
        indirect_cbam_chargeable=True,
        fob_price_eur_per_t=90.0,
        baseline_ebitda_margin_pct=19.5,
    ),
}


def compute_cbam_exposure(
    route_id: str,
    state: str,
    year: int,
    eu_ets_price_eur_per_t: float = 85.0,
    india_ccts_price_inr_per_t: float = 1200.0,
    eur_to_inr: float = 90.0,
    re_ppa_share: float | None = None,
    include_all_indirect: bool = False,
) -> dict[str, float | str | int]:
    """Calculate embedded carbon, net CBAM border tariff (EUR/t & INR/t), and export margin erosion."""
    if route_id not in PRODUCTION_ROUTES:
        raise ValueError(f"Unknown route_id: {route_id}")
    if year not in CBAM_PHASE_IN_FACTOR:
        raise ValueError(f"Year must be within 2026..2034, got {year}")
    if state not in STATE_GRID_EF_TCO2_PER_MWH:
        raise ValueError(f"Unknown Indian state: {state}")

    route = PRODUCTION_ROUTES[route_id]
    ppa = route.default_re_ppa_share if re_ppa_share is None else float(np.clip(re_ppa_share, 0.0, 1.0))

    power_ef = (
        route.captive_coal_ef_override
        if route.captive_coal_ef_override is not None
        else STATE_GRID_EF_TCO2_PER_MWH[state]
    )
    indirect_tco2e = route.electricity_mwh_per_t * power_ef * (1.0 - ppa)
    total_embedded = route.direct_tco2e_per_t + indirect_tco2e

    cbam_scope_emissions = (
        total_embedded if (route.indirect_cbam_chargeable or include_all_indirect) else route.direct_tco2e_per_t
    )

    cbam_factor = CBAM_PHASE_IN_FACTOR[year]
    free_allocation_credit = route.eu_ets_benchmark_tco2e_per_t * (1.0 - cbam_factor)
    chargeable_emissions = max(cbam_scope_emissions - free_allocation_credit, 0.0)

    ccts_eur_per_t = india_ccts_price_inr_per_t / eur_to_inr
    net_carbon_price_eur = max(eu_ets_price_eur_per_t - ccts_eur_per_t, 0.0)

    tariff_eur_per_t = chargeable_emissions * net_carbon_price_eur
    tariff_inr_per_t = tariff_eur_per_t * eur_to_inr
    tariff_pct_of_fob = (tariff_eur_per_t / route.fob_price_eur_per_t) * 100.0

    baseline_ebitda_eur = route.fob_price_eur_per_t * (route.baseline_ebitda_margin_pct / 100.0)
    post_cbam_ebitda_eur = baseline_ebitda_eur - tariff_eur_per_t
    post_cbam_margin_pct = (post_cbam_ebitda_eur / route.fob_price_eur_per_t) * 100.0

    return {
        "route_id": route.route_id,
        "commodity": route.commodity,
        "route_name": route.route_name,
        "state": state,
        "year": year,
        "cbam_phase_in_pct": round(cbam_factor * 100.0, 1),
        "re_ppa_share_pct": round(ppa * 100.0, 1),
        "direct_tco2e_per_t": round(route.direct_tco2e_per_t, 3),
        "indirect_tco2e_per_t": round(indirect_tco2e, 3),
        "total_embedded_tco2e_per_t": round(total_embedded, 3),
        "cbam_chargeable_tco2e_per_t": round(chargeable_emissions, 3),
        "eu_ets_eur_per_t": round(eu_ets_price_eur_per_t, 2),
        "india_ccts_eur_per_t": round(ccts_eur_per_t, 2),
        "net_carbon_price_eur_per_t": round(net_carbon_price_eur, 2),
        "cbam_tariff_eur_per_t": round(tariff_eur_per_t, 2),
        "cbam_tariff_inr_per_t": round(tariff_inr_per_t, 2),
        "tariff_pct_of_fob": round(tariff_pct_of_fob, 2),
        "baseline_ebitda_margin_pct": round(route.baseline_ebitda_margin_pct, 2),
        "post_cbam_ebitda_margin_pct": round(post_cbam_margin_pct, 2),
        "ebitda_erosion_pp": round(route.baseline_ebitda_margin_pct - post_cbam_margin_pct, 2),
    }


def build_route_trajectory(
    state: str = "Odisha",
    eu_ets_price_eur_per_t: float = 85.0,
    india_ccts_price_inr_per_t: float = 1200.0,
    eur_to_inr: float = 90.0,
    include_all_indirect: bool = False,
) -> pd.DataFrame:
    rows = []
    for route_id in PRODUCTION_ROUTES:
        for yr in sorted(CBAM_PHASE_IN_FACTOR):
            rows.append(
                compute_cbam_exposure(
                    route_id=route_id,
                    state=state,
                    year=yr,
                    eu_ets_price_eur_per_t=eu_ets_price_eur_per_t,
                    india_ccts_price_inr_per_t=india_ccts_price_inr_per_t,
                    eur_to_inr=eur_to_inr,
                    include_all_indirect=include_all_indirect,
                )
            )
    return pd.DataFrame(rows)


def build_ets_sensitivity_matrix(
    state: str = "Odisha",
    ets_prices: tuple[float, ...] = (60.0, 85.0, 110.0, 140.0),
    years: tuple[int, ...] = (2026, 2028, 2030, 2032, 2034),
    india_ccts_price_inr_per_t: float = 1200.0,
) -> pd.DataFrame:
    rows = []
    for route_id in PRODUCTION_ROUTES:
        for yr in years:
            for ets in ets_prices:
                res = compute_cbam_exposure(
                    route_id=route_id,
                    state=state,
                    year=yr,
                    eu_ets_price_eur_per_t=ets,
                    india_ccts_price_inr_per_t=india_ccts_price_inr_per_t,
                )
                rows.append(
                    {
                        "route_id": route_id,
                        "route_name": res["route_name"],
                        "year": yr,
                        "eu_ets_eur_per_t": ets,
                        "cbam_tariff_eur_per_t": res["cbam_tariff_eur_per_t"],
                        "cbam_tariff_inr_per_t": res["cbam_tariff_inr_per_t"],
                        "tariff_pct_of_fob": res["tariff_pct_of_fob"],
                        "post_cbam_ebitda_margin_pct": res["post_cbam_ebitda_margin_pct"],
                    }
                )
    return pd.DataFrame(rows)
