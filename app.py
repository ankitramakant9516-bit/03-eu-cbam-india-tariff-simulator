"""Streamlit Cloud EU CBAM Tariff & Decarbonization IRR Simulator for Indian Exporters."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.cbam_model import (
    CBAM_PHASE_IN_FACTOR,
    PRODUCTION_ROUTES,
    STATE_GRID_EF_TCO2_PER_MWH,
    build_route_trajectory,
    compute_cbam_exposure,
)
from src.scenarios import evaluate_state_ppa_decarbonization, generate_export_scenarios_csv


ROOT = Path(__file__).resolve().parent
SCENARIOS_CSV = ROOT / "data" / "india_export_scenarios.csv"


@st.cache_data(show_spinner=False)
def load_scenarios() -> pd.DataFrame:
    if not SCENARIOS_CSV.exists():
        return generate_export_scenarios_csv(SCENARIOS_CSV)
    return pd.read_csv(SCENARIOS_CSV)


def main() -> None:
    st.set_page_config(page_title="EU CBAM India Export Simulator", layout="wide")
    st.title("EU CBAM Embedded Emissions & Export Tariff Simulator (India)")
    st.caption(
        "Models direct + indirect embedded emissions, EU ETS 2026-2034 free-allocation phase-out, India CCTS offset deductions, and Hybrid RE PPA IRR."
    )

    st.sidebar.header("Exporter & Carbon Market Inputs")
    route_keys = list(PRODUCTION_ROUTES.keys())
    route_id = st.sidebar.selectbox(
        "Production Route",
        route_keys,
        format_func=lambda k: PRODUCTION_ROUTES[k].route_name,
    )
    state = st.sidebar.selectbox("Plant State (CEA Grid EF)", list(STATE_GRID_EF_TCO2_PER_MWH.keys()), index=1)
    year = st.sidebar.select_slider("CBAM Compliance Year", options=sorted(CBAM_PHASE_IN_FACTOR), value=2030)
    export_kt = st.sidebar.number_input("Annual EU Export Volume (kt)", min_value=10.0, max_value=2000.0, value=250.0, step=25.0)
    eu_ets = st.sidebar.slider("EU ETS Carbon Price (EUR / tCO2)", 45.0, 160.0, 85.0, step=5.0)
    ccts_inr = st.sidebar.slider("India CCTS Carbon Credit Price (INR / tCO2)", 0.0, 3500.0, 1200.0, step=100.0)
    eur_inr = st.sidebar.slider("FX Rate (INR / EUR)", 82.0, 105.0, 90.0, step=1.0)
    default_re = int(PRODUCTION_ROUTES[route_id].default_re_ppa_share * 100)
    re_share_pct = st.sidebar.slider("Facility RE PPA Share (%)", 0, 100, default_re, step=5)
    include_indirect = st.sidebar.checkbox("Include Indirect Electricity for All Routes", value=False)

    res = compute_cbam_exposure(
        route_id=route_id,
        state=state,
        year=year,
        eu_ets_price_eur_per_t=eu_ets,
        india_ccts_price_inr_per_t=ccts_inr,
        eur_to_inr=eur_inr,
        re_ppa_share=re_share_pct / 100.0,
        include_all_indirect=include_indirect,
    )

    annual_bill_eur_m = (res["cbam_tariff_eur_per_t"] * export_kt * 1000.0) / 1e6
    annual_bill_inr_cr = (res["cbam_tariff_inr_per_t"] * export_kt * 1000.0) / 1e7

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chargeable Emissions", f"{res['cbam_chargeable_tco2e_per_t']:.3f} tCO2e/t")
    c2.metric("Net CBAM Tariff", f"EUR {res['cbam_tariff_eur_per_t']:.2f}/t", delta=f"INR {res['cbam_tariff_inr_per_t']:,.0f}/t", delta_color="off")
    c3.metric("Annual Export Tariff Bill", f"INR {annual_bill_inr_cr:,.1f} Cr", delta=f"EUR {annual_bill_eur_m:.2f}M", delta_color="off")
    c4.metric(
        "Post-CBAM EBITDA Margin",
        f"{res['post_cbam_ebitda_margin_pct']:.2f}%",
        delta=f"-{res['ebitda_erosion_pp']:.2f} pp",
        delta_color="inverse",
    )

    tab_ramp, tab_states = st.tabs(["2026-2034 Route Trajectory", "Indian State RE PPA IRR"])

    with tab_ramp:
        traj = build_route_trajectory(state, eu_ets, ccts_inr, eur_inr, include_all_indirect=include_indirect)
        col_l, col_r = st.columns(2)
        with col_l:
            fig_eur = px.line(
                traj,
                x="year",
                y="cbam_tariff_eur_per_t",
                color="route_name",
                markers=True,
                labels={"cbam_tariff_eur_per_t": "CBAM Tariff (EUR / tonne)", "year": "Year"},
                title=f"CBAM Tariff Trajectory ({state} Grid | ETS EUR {eu_ets:.0f}/t)",
            )
            st.plotly_chart(fig_eur, use_container_width=True)
        with col_r:
            fig_fob = px.line(
                traj,
                x="year",
                y="tariff_pct_of_fob",
                color="route_name",
                markers=True,
                labels={"tariff_pct_of_fob": "CBAM Tariff (% of FOB Price)", "year": "Year"},
                title="Export Price Competitiveness Impact (% of FOB)",
            )
            st.plotly_chart(fig_fob, use_container_width=True)

    with tab_states:
        scenarios_df = load_scenarios()
        irr_df = evaluate_state_ppa_decarbonization(scenarios_df, eu_ets, ccts_inr, eur_inr)
        fig_irr = px.bar(
            irr_df.sort_values("ppa_decarbonization_irr_pct", ascending=True),
            x="ppa_decarbonization_irr_pct",
            y="cluster_name",
            color="state",
            orientation="h",
            hover_data=["commodity", "power_only_irr_pct", "annual_2034_cbam_saved_inr_cr", "npv_11pct_inr_cr"],
            labels={"ppa_decarbonization_irr_pct": "Hybrid RE Decarbonization IRR (%)", "cluster_name": "Industrial Cluster"},
            title="State-Wise Hybrid RE Captive PPA Decarbonization IRR (15-Yr Horizon)",
        )
        st.plotly_chart(fig_irr, use_container_width=True)
        st.dataframe(irr_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
