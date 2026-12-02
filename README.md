# National Digital Banking & Credit Risk Platform

Interactive **ATM Core Banking & Dual Credit Risk Simulation System** built with **Python, SQLite, Streamlit, Plotly, and scikit-learn**.

## Key Capabilities
1. **Private Customer ATM Portal (`ATM Portal`):**
   - Private Card Number + SHA-256 PIN authentication (3-strike card blocking).
   - Official Foreign Currency Exchange Board in **Egyptian Pounds (EGP)** (`1 USD = 54.00 EGP`) with live converter.
   - Real-time deposits (`+5` I-Score pts), dynamic risk-based withdrawals (`$10,000` / `$5,000` / `$2,000`), Low-Risk Smart Overdraft (up to `$2,000`), and active loan repayment.
2. **Dual Credit Risk Models (`Credit Risk Models`):**
   - **Method 1 — Individual Credit Scoring:** Official **Egyptian Credit Bureau "I-Score" (`300–850`)** using the 5 weighted pillars (`35%` Payment History, `30%` Credit Utilization, `15%` Credit History Length, `10%` Credit Mix, `10%` New Credit Applications) and 6 official categories (`Defaulting` to `Outstanding`), validated against a 100k-row Gradient Boosting ML classifier.
   - **Method 2 — Corporate Credit Risk:** **Altman Z-Score** (`Z = 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 0.99 X5`) with full Balance Sheet & Income Statement builder, including the *Arabic Manufacturing Ltd.* (`Z = 3.4309`, Safe Zone) benchmark case.
   - **Expected Loss (`EL = PD × LGD × EAD`):** Interactive portfolio loss calculator and sensitivity chart.
3. **Bank Management Dashboard (`Bank Dashboard`):**
   - Portfolio KPIs (USD & EGP), 6-band I-Score distribution, ATM fleet status toggle, card block/unblock, and manual score recalculation.
4. **Live Two-Way Simulator (`Live Simulator`):**
   - 5 one-click banking scenarios showing real-time **BEFORE vs. AFTER** deltas and newly inserted SQLite rows.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Demo Login Credentials (ATM Portal)
| Profile | Card Number | PIN |
|---|---|---|
| Low Risk (Outstanding) | `4000123456789010` | `1234` |
| Medium Risk (Satisfactory) | `4000234567890123` | `2345` |
| High Risk | `4000345678901234` | `3456` |
