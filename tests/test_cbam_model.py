"""Verification suite for EU CBAM embedded carbon model and RE PPA IRR solver."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.cbam_model import CBAM_PHASE_IN_FACTOR, build_route_trajectory, compute_cbam_exposure
from src.scenarios import evaluate_state_ppa_decarbonization, generate_export_scenarios_csv


def test_statutory_phase_out_monotonicity() -> None:
    assert CBAM_PHASE_IN_FACTOR[2026] == pytest.approx(0.025)
    assert CBAM_PHASE_IN_FACTOR[2030] == pytest.approx(0.485)
    assert CBAM_PHASE_IN_FACTOR[2034] == pytest.approx(1.000)

    traj = build_route_trajectory(state="Odisha", eu_ets_price_eur_per_t=85.0, india_ccts_price_inr_per_t=1200.0)
    bf_bof = traj[traj["route_id"] == "steel_bf_bof"].sort_values("year")
    assert bf_bof["cbam_tariff_eur_per_t"].is_monotonic_increasing
    assert bf_bof["cbam_tariff_eur_per_t"].iloc[-1] > bf_bof["cbam_tariff_eur_per_t"].iloc[0]


def test_clean_route_and_ccts_offset_invariants() -> None:
    bf_bof = compute_cbam_exposure("steel_bf_bof", "Odisha", 2034, eu_ets_price_eur_per_t=90.0, india_ccts_price_inr_per_t=0.0)
    eaf = compute_cbam_exposure("steel_eaf_scrap", "Tamil Nadu", 2034, eu_ets_price_eur_per_t=90.0, india_ccts_price_inr_per_t=0.0)
    assert eaf["cbam_tariff_eur_per_t"] < bf_bof["cbam_tariff_eur_per_t"]

    al_coal = compute_cbam_exposure("aluminum_coal_captive", "Odisha", 2034, eu_ets_price_eur_per_t=85.0)
    al_re = compute_cbam_exposure("aluminum_re_ppa", "Odisha", 2034, eu_ets_price_eur_per_t=85.0)
    assert al_re["cbam_tariff_eur_per_t"] < al_coal["cbam_tariff_eur_per_t"] * 0.35

    opc = compute_cbam_exposure("cement_opc", "Gujarat", 2034, eu_ets_price_eur_per_t=85.0)
    ppc = compute_cbam_exposure("cement_ppc_slag", "Gujarat", 2034, eu_ets_price_eur_per_t=85.0)
    assert ppc["cbam_tariff_eur_per_t"] < opc["cbam_tariff_eur_per_t"]

    no_ccts = compute_cbam_exposure("steel_bf_bof", "Odisha", 2034, eu_ets_price_eur_per_t=85.0, india_ccts_price_inr_per_t=0.0)
    with_ccts = compute_cbam_exposure("steel_bf_bof", "Odisha", 2034, eu_ets_price_eur_per_t=85.0, india_ccts_price_inr_per_t=1800.0, eur_to_inr=90.0)
    # EUR 20/tCO2 CCTS deduction across 2.12 tCO2e/t saves EUR 42.40/t.
    assert (no_ccts["cbam_tariff_eur_per_t"] - with_ccts["cbam_tariff_eur_per_t"]) == pytest.approx(42.40, abs=0.05)


def test_state_ppa_irr_convergence(tmp_path: Path) -> None:
    df = generate_export_scenarios_csv(tmp_path / "india_export_scenarios.csv")
    assert len(df) == 10
    assert set(df["state"]) == {"Gujarat", "Odisha", "Maharashtra", "Tamil Nadu", "Jharkhand"}

    irr_df = evaluate_state_ppa_decarbonization(df, eu_ets_price_eur_per_t=85.0, india_ccts_price_inr_per_t=1200.0)
    assert irr_df["ppa_decarbonization_irr_pct"].notna().all()
    assert (irr_df["ppa_decarbonization_irr_pct"] > 11.0).all()
    assert (irr_df["annual_2034_cbam_saved_inr_cr"] > 0.0).all()
