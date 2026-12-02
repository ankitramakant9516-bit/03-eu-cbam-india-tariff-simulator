# EU CBAM Embedded Emissions & India Export Tariff Simulator

Financial and carbon-intensity simulator quantifying European Union Carbon Border Adjustment Mechanism (Regulation (EU) 2023/956) tariff exposure, export EBITDA erosion, and Round-The-Clock (RTC) Hybrid RE decarbonization IRR for Indian Steel, Aluminum, and Cement exporters.

## Engineering Scope

- **Embedded Emissions & CBAM Tariff Engine (`src/cbam_model.py`)**:
  - Models **direct + indirect embedded emissions** (`tCO2e / t product`) across six industrial production pathways: BF-BOF Integrated Steel, EAF Scrap Steel, Coal-Captive Aluminum Smelting, Renewable-PPA Aluminum Smelting, OPC Clinker-Heavy Cement (`92%` clinker), and Blended PPC/Slag Cement (`62%` clinker).
  - Implements the exact statutory **2026–2034 EU ETS free allocation phase-out schedule** (`2.5%` in 2026 -> `48.5%` in 2030 -> `100.0%` in 2034) per Article 31 of Regulation (EU) 2023/956, EU ETS product benchmarks, and **India CCTS (Carbon Credit Trading Scheme)** domestic carbon price offset deduction.
  - Reflects Implementing Regulation (EU) 2023/1773 boundaries: Cement includes indirect grid emissions, and physically wired captive coal power at Indian aluminum smelters (`14.2 MWh/t` at `0.96 tCO2/MWh`) is treated as chargeable embedded carbon.
- **State Cluster Decarbonization Economics (`src/scenarios.py`, `data/india_export_scenarios.csv`)**:
  - Evaluates 10 representative industrial export clusters across **Gujarat, Odisha, Maharashtra, Tamil Nadu, and Jharkhand** using CEA state grid factors, avoided marginal power costs (variable grid tariff or captive coal fuel+O&M, excluding fixed demand/sunk depreciation), and state open-access wheeling/banking charges.
  - Solves exact 15-year project IRR (`scipy.optimize.brentq`) for firm RTC Solar+Wind+BESS Hybrid RE (`INR 8.4 Cr/MW` at `50%` CUF) comparing **Power-Arbitrage-Only IRR** vs. **CBAM-Inclusive Decarbonization IRR**.
- **Interactive Tariff Calculator (`app.py`)**: Streamlit + Plotly calculator for real-time EUR/INR tariff exposure, FOB margin impact, 2026–2034 trajectories, and state-wise RE PPA returns.

## Data Transparency

Statutory CBAM phase-in factors, EU ETS benchmarks, and India CEA state grid emission factors follow published EU and Government of India regulatory references. Cluster export tonnages (`data/india_export_scenarios.csv`), FOB export prices, baseline EBITDA margins, and RTC hybrid capex/wheeling assumptions represent **calibrated domain benchmarks** for Indian export clusters rather than individual company disclosures.

## Computed Simulation Results (`python main.py`)

Reference scenario: Odisha grid baseline, EU ETS = `EUR 85/tCO2`, India CCTS deduction = `INR 1,200/tCO2` (`EUR 13.33/tCO2` at `90 INR/EUR`, net border price = `EUR 71.67/tCO2`).

### Full Phase-In (2034) Route Impact (Odisha Reference)

| Production Route | Total Embedded (tCO2e/t) | CBAM Chargeable (tCO2e/t) | CBAM Tariff (EUR/t) | CBAM Tariff (INR/t) | % of FOB Price | Post-CBAM EBITDA Margin (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steel (BF-BOF Integrated) | 2.596 | 2.120 | 151.93 | 13,674.00 | 24.51 | -10.51 |
| Steel (EAF Scrap-Based) | 0.805 | 0.805 | 57.71 | 5,194.31 | 8.74 | 6.26 |
| Aluminum (Coal-Captive Smelting) | 14.630 | 14.630 | 1,048.51 | 94,366.08 | 44.62 | -28.12 |
| Aluminum (Renewable-PPA Smelting) | 3.535 | 3.535 | 253.36 | 22,802.04 | 10.60 | 6.40 |
| Cement (OPC Clinker-Heavy, 92%) | 0.861 | 0.861 | 61.73 | 5,556.00 | 67.10 | -49.10 |
| Cement (Blended PPC / Slag, 62%) | 0.576 | 0.576 | 41.30 | 3,717.24 | 45.89 | -26.39 |

### Key Strategic Findings (10 Indian Export Clusters)

- **Combined 2034 Annual CBAM Savings via RTC Hybrid RE**: `INR 2,745.73 Cr/yr` across the 10 state clusters (`Odisha Aluminum` alone avoids `INR 1,371.65 Cr/yr`, cutting tariff from `EUR 1,048.51/t` to `EUR 413.49/t`).
- **CBAM Inflection on RE Financeability**: Across all 10 clusters, RTC Hybrid RE averages **`8.11%` IRR** on power arbitrage alone (below an `11%` corporate WACC hurdle — and `-1.13%` IRR for Odisha pithead captive-coal aluminum smelters), but jumps to **`35.54%` mean IRR** (`22.61%`–`41.23%`) once avoided 2026–2040 CBAM border tariffs are internalized.

### Repository Structure

```text
03-eu-cbam-india-tariff-simulator/
|-- data/
|   `-- india_export_scenarios.csv        # 10 Indian state export cluster benchmarks
|-- src/
|   |-- cbam_model.py                     # Embedded carbon, 2026-2034 phase-out & margin model
|   `-- scenarios.py                      # State cluster RTC Hybrid RE IRR solver & charts
|-- outputs/
|   |-- cbam_route_trajectory_2026_2034.csv
|   |-- cbam_ets_sensitivity.csv
|   |-- state_ppa_irr_comparison.csv
|   `-- cbam_impact_analysis.png
|-- tests/
|   `-- test_cbam_model.py
|-- main.py
|-- app.py
|-- pytest.ini
`-- requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python main.py
pytest -q
streamlit run app.py
```

## Author

Ankit Prajapati (`ankitramakant9516-bit`) — M.Tech Sustainable Energy Engineering, IIT Kanpur.
