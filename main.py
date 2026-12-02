"""Headless CLI runner for EU CBAM Embedded Emissions & India Export Tariff Simulator."""

from __future__ import annotations

from pathlib import Path

from src.cbam_model import build_ets_sensitivity_matrix, build_route_trajectory
from src.scenarios import (
    evaluate_state_ppa_decarbonization,
    generate_export_scenarios_csv,
    plot_cbam_analysis,
)


def run_pipeline(base_dir: Path | None = None) -> dict[str, object]:
    root = base_dir or Path(__file__).resolve().parent
    data_dir = root / "data"
    outputs_dir = root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    scenarios_df = generate_export_scenarios_csv(data_dir / "india_export_scenarios.csv")
    trajectory_df = build_route_trajectory(
        state="Odisha",
        eu_ets_price_eur_per_t=85.0,
        india_ccts_price_inr_per_t=1200.0,
        eur_to_inr=90.0,
    )
    sensitivity_df = build_ets_sensitivity_matrix(
        state="Odisha",
        ets_prices=(60.0, 85.0, 110.0, 140.0),
        years=(2026, 2028, 2030, 2032, 2034),
        india_ccts_price_inr_per_t=1200.0,
    )
    irr_df = evaluate_state_ppa_decarbonization(
        scenarios_df=scenarios_df,
        eu_ets_price_eur_per_t=85.0,
        india_ccts_price_inr_per_t=1200.0,
        eur_to_inr=90.0,
    )

    trajectory_df.to_csv(outputs_dir / "cbam_route_trajectory_2026_2034.csv", index=False)
    sensitivity_df.to_csv(outputs_dir / "cbam_ets_sensitivity.csv", index=False)
    irr_df.to_csv(outputs_dir / "state_ppa_irr_comparison.csv", index=False)
    chart_path = plot_cbam_analysis(trajectory_df, irr_df, outputs_dir / "cbam_impact_analysis.png")

    return {
        "scenarios_df": scenarios_df,
        "trajectory_df": trajectory_df,
        "sensitivity_df": sensitivity_df,
        "irr_df": irr_df,
        "chart_path": chart_path,
    }


def main() -> None:
    res = run_pipeline()
    traj = res["trajectory_df"]
    irr = res["irr_df"]

    y2034 = traj[traj["year"] == 2034][
        [
            "route_name",
            "total_embedded_tco2e_per_t",
            "cbam_chargeable_tco2e_per_t",
            "cbam_tariff_eur_per_t",
            "cbam_tariff_inr_per_t",
            "tariff_pct_of_fob",
            "post_cbam_ebitda_margin_pct",
        ]
    ]
    print("=== Full Phase-In (2034) EU CBAM Impact (Odisha Reference | ETS EUR 85/t | CCTS INR 1,200/t) ===")
    print(y2034.to_string(index=False))

    print("\n=== State Cluster RE PPA Decarbonization Economics (15-Yr Horizon, 11% WACC) ===")
    cols = [
        "state",
        "commodity",
        "route_id",
        "required_hybrid_re_mw",
        "cbam_2034_base_eur_per_t",
        "cbam_2034_re_eur_per_t",
        "annual_2034_cbam_saved_inr_cr",
        "npv_11pct_inr_cr",
        "power_only_irr_pct",
        "ppa_decarbonization_irr_pct",
    ]
    print(irr[cols].to_string(index=False))

    total_2034_savings = irr["annual_2034_cbam_saved_inr_cr"].sum()
    avg_irr = irr["ppa_decarbonization_irr_pct"].mean()
    avg_power_irr = irr["power_only_irr_pct"].mean()
    print(f"\nCombined 10-Cluster Annual 2034 CBAM Savings via Hybrid RE: INR {total_2034_savings:,.2f} Cr/yr")
    print(f"Mean Hybrid RE IRR: {avg_power_irr:.2f}% (power only) -> {avg_irr:.2f}% (including CBAM savings)")


if __name__ == "__main__":
    main()
