"""
app.py
------
National Digital Banking & Credit Risk Platform (Streamlit).

Implements BOTH standard Credit Risk / Credit Scoring Methodologies:
  1. Individual Credit Scoring — Egyptian Credit Bureau "I-Score" (300–850)
     * 5 official weighted pillars: Payment History (35%), Credit Utilization (30%),
       Length of Credit History (15%), Credit Mix (10%), New Credit Applications (10%)
     * 6 official I-Score Categories: Defaulting, High Risk, Below Satisfactory,
       Satisfactory, Very Good, Outstanding
     * Two-way real-time link with ATM behavior (+5 Deposit, -10 Failed,
       Low-Risk Smart Overdraft up to $2,000, Loan Repayment boost) + AI/ML Benchmark
  2. Corporate Credit Risk — Altman Z-Score Model (2-Year Bankruptcy Prediction)
     * Z = 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 0.99 X5
     * Zones: Distress (< 1.8), Grey (1.8–3.0), Safe (> 3.0)
     * Includes Balance Sheet & Income Statement builder + Arabic Manufacturing Ltd. case
  3. Expected Loss Portfolio Model: EL = PD x LGD x EAD

Run:
    streamlit run app.py
"""

import html
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import credit_engine as ce
from atm_service import ATMService, AuthenticationError, Session, mask_card, money
from db_setup import BASE_DIR, CUSTOMERS, DB_PATH, log_audit

st.set_page_config(
    page_title="National Digital Banking & Credit Risk Platform",
    page_icon="NB",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------- #
# Executive Banking Design System (CSS)
# Palette: Deep Navy #071930 / #0B2545, Royal Teal #0E7490, Executive Gold #C9A84C
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

    :root {
        --navy-950: #071930;
        --navy-900: #0B2545;
        --navy-800: #133A63;
        --teal-600: #0E7490;
        --teal-500: #0891B2;
        --gold-500: #C9A84C;
        --gold-300: #E8C97A;
        --canvas: #F1F5F9;
        --surface: #FFFFFF;
        --border: #E2E8F0;
        --text-main: #0F172A;
        --text-muted: #64748B;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: var(--text-main);
    }

    .tabular {
        font-variant-numeric: tabular-nums;
    }
    .nowrap {
        white-space: nowrap;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, [data-testid="stDeployButton"], .stAppDeployButton,
    [data-testid="stToolbar"], [data-testid="stDecoration"] {
        display: none !important;
        visibility: hidden !important;
    }
    header[data-testid="stHeader"] {
        height: 0px !important;
        min-height: 0px !important;
        background: transparent !important;
    }
    .stApp {
        background: linear-gradient(180deg, #EEF3F8 0%, #F8FAFC 45%, #F1F5F9 100%);
    }
    /* Generous bottom clearance (108px) so Streamlit Cloud's fixed "Manage app" badge never overlaps footer/controls */
    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 108px !important;
        max-width: 1360px;
    }

    /* Executive Banking Masthead */
    .bank-hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 88% 18%, rgba(201, 168, 76, 0.22) 0%, transparent 42%),
            radial-gradient(circle at 18% 90%, rgba(14, 116, 144, 0.35) 0%, transparent 48%),
            linear-gradient(125deg, #061529 0%, #0B2545 55%, #0D3B5E 100%);
        border-radius: 20px;
        padding: 22px 28px;
        margin-bottom: 20px;
        color: #FFFFFF;
        border: 1px solid rgba(201, 168, 76, 0.32);
        box-shadow: 0 18px 40px -12px rgba(6, 21, 41, 0.28);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .bank-hero::after {
        content: "";
        position: absolute;
        left: 0; right: 0; bottom: 0;
        height: 3px;
        background: linear-gradient(90deg, #C9A84C 0%, #E8C97A 35%, #0E7490 100%);
    }
    .bank-hero-left { display: flex; align-items: center; gap: 16px; min-width: 0; }
    .bank-emblem {
        width: 54px; height: 54px; border-radius: 15px;
        background: linear-gradient(145deg, #E8C97A 0%, #C9A84C 60%, #A6832D 100%);
        color: #061529;
        font-weight: 800; font-size: 20px; letter-spacing: -0.02em;
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 8px 20px rgba(201, 168, 76, 0.35), inset 0 1px 0 rgba(255,255,255,0.45);
        flex-shrink: 0;
    }
    .bank-kicker {
        display: inline-flex; align-items: center; gap: 7px;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.11em;
        text-transform: uppercase; color: #E8C97A; margin-bottom: 4px;
    }
    .live-dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: #34D399;
        box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.25);
        display: inline-block;
    }
    .bank-hero h1 {
        margin: 0; font-size: 1.48rem; font-weight: 800;
        letter-spacing: -0.02em; color: #FFFFFF; line-height: 1.2;
    }
    .bank-hero p {
        margin: 5px 0 0; font-size: 0.84rem; color: #CBD5E1; font-weight: 400;
    }
    .hero-right {
        display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    }
    .fx-pill {
        background: rgba(201, 168, 76, 0.16);
        border: 1px solid rgba(232, 201, 122, 0.55);
        border-radius: 12px;
        padding: 8px 14px;
    }
    .fx-pill-label {
        font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #E8C97A; font-weight: 700; display: block;
    }
    .fx-pill-val {
        font-variant-numeric: tabular-nums;
        font-size: 0.94rem; font-weight: 700; color: #FFFFFF;
    }
    .model-pill {
        background: rgba(255, 255, 255, 0.09);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 12px;
        padding: 8px 13px;
    }
    .model-pill-label {
        font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #94A3B8; font-weight: 700; display: block;
    }
    .model-pill-val {
        font-size: 0.84rem; font-weight: 700; color: #F8FAFC;
    }

    /* =====================================================================
       HIGH-SPECIFICITY SEGMENTED NAVIGATION TABS
       Matches React-Aria (<div data-testid="stTab" role="tab">) AND legacy
       BaseWeb (<button data-baseweb="tab">) across all Streamlit versions
       ===================================================================== */
    .stApp .stTabs [role="tablist"],
    .stApp .stTabs [data-baseweb="tab-list"] {
        gap: 6px !important;
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        padding: 6px !important;
        border-radius: 14px !important;
        border: 1px solid #E2E8F0 !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04) !important;
        margin-bottom: 18px !important;
    }
    .stApp .stTabs [role="tablist"] [role="tab"],
    .stApp .stTabs [data-baseweb="tab-list"] [role="tab"],
    .stApp .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"] {
        height: auto !important;
        padding: 10px 20px !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: #334155 !important;
        background: transparent !important;
        background-color: transparent !important;
        border: 1px solid transparent !important;
        cursor: pointer !important;
        transition: all 0.16s ease !important;
    }
    .stApp .stTabs [role="tablist"] [role="tab"] *,
    .stApp .stTabs [data-baseweb="tab-list"] [role="tab"] *,
    .stApp .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"] * {
        color: #334155 !important;
        font-weight: 600 !important;
        margin: 0 !important;
    }
    .stApp .stTabs [role="tablist"] [role="tab"]:hover,
    .stApp .stTabs [data-baseweb="tab-list"] [role="tab"]:hover,
    .stApp .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"]:hover {
        color: #0B2545 !important;
        background: #F1F5F9 !important;
        background-color: #F1F5F9 !important;
    }
    /* Active Top-Level Tab: Strong Deep Navy Fill + Crisp White Text */
    .stApp .stTabs [role="tablist"] [role="tab"][aria-selected="true"],
    .stApp .stTabs [data-baseweb="tab-list"] [role="tab"][aria-selected="true"],
    .stApp .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"][aria-selected="true"] {
        background: #0B2545 !important;
        background-color: #0B2545 !important;
        background-image: linear-gradient(135deg, #0B2545 0%, #0E7490 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #0B2545 !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 12px rgba(11, 37, 69, 0.24) !important;
    }
    .stApp .stTabs [role="tablist"] [role="tab"][aria-selected="true"] *,
    .stApp .stTabs [data-baseweb="tab-list"] [role="tab"][aria-selected="true"] *,
    .stApp .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"][aria-selected="true"] * {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    .stApp .stTabs [data-baseweb="tab-highlight"],
    .stApp .stTabs [data-baseweb="tab-border"],
    .stApp .stTabs .react-aria-SelectionIndicator,
    .stApp .stTabs [role="tablist"] > div[aria-hidden="true"] {
        display: none !important;
        background: transparent !important;
        height: 0 !important;
    }

    /* Secondary Style for Nested Sub-Tabs (Crisp White Pill on Slate Track) */
    .stApp .stTabs [role="tabpanel"] [role="tablist"],
    .stApp .stTabs .stTabs [role="tablist"],
    .stApp .stTabs .stTabs [data-baseweb="tab-list"] {
        background: #E8EFF6 !important;
        background-color: #E8EFF6 !important;
        border: 1px solid #D5E2EE !important;
        padding: 5px !important;
        border-radius: 12px !important;
        box-shadow: none !important;
    }
    .stApp .stTabs [role="tabpanel"] [role="tablist"] [role="tab"][aria-selected="true"],
    .stApp .stTabs .stTabs [role="tablist"] [role="tab"][aria-selected="true"],
    .stApp .stTabs .stTabs [data-baseweb="tab-list"] [role="tab"][aria-selected="true"],
    .stApp .stTabs .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"][aria-selected="true"] {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        background-image: none !important;
        color: #0B2545 !important;
        border: 1px solid #CBD5E1 !important;
        box-shadow: 0 2px 8px rgba(11, 37, 69, 0.10) !important;
    }
    .stApp .stTabs [role="tabpanel"] [role="tablist"] [role="tab"][aria-selected="true"] *,
    .stApp .stTabs .stTabs [role="tablist"] [role="tab"][aria-selected="true"] *,
    .stApp .stTabs .stTabs [data-baseweb="tab-list"] [role="tab"][aria-selected="true"] *,
    .stApp .stTabs .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"][aria-selected="true"] * {
        color: #0B2545 !important;
        font-weight: 700 !important;
    }

    /* Elevated White Cards (st.container(border=True)) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        padding: 18px 20px !important;
        box-shadow: 0 6px 20px -6px rgba(15, 23, 42, 0.06) !important;
    }

    /* Custom Semantic Executive KPI Cards (Replaces misleading st.metric green up arrows) */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #0E7490;
        border-radius: 14px;
        padding: 15px 16px;
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 4px 14px -4px rgba(15, 23, 42, 0.05);
        margin-bottom: 12px;
        font-variant-numeric: tabular-nums;
    }
    .kpi-card.kpi-positive { border-top-color: #059669; }
    .kpi-card.kpi-warning  { border-top-color: #D97706; }
    .kpi-card.kpi-danger   { border-top-color: #DC2626; }
    .kpi-label {
        color: #64748B;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
        line-height: 1.3;
    }
    .kpi-value {
        color: #0B2545;
        font-weight: 800;
        font-size: 1.38rem;
        letter-spacing: -0.02em;
        line-height: 1.25;
        margin: 4px 0 6px;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.78rem;
        font-weight: 600;
        line-height: 1.35;
    }
    .kpi-sub-neutral  { color: #64748B; }
    .kpi-sub-positive { color: #059669; }
    .kpi-sub-warning  { color: #B45309; }
    .kpi-sub-danger   { color: #B91C1C; }

    /* Primary & Secondary Buttons */
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.86rem !important;
        padding: 0.56rem 1.1rem !important;
        transition: all 0.16s ease !important;
    }
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0B2545 0%, #0E7490 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 14px -4px rgba(11, 37, 69, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 20px -4px rgba(14, 116, 144, 0.42) !important;
    }
    .stButton > button[kind="secondary"], .stFormSubmitButton > button[kind="secondary"] {
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #0B2545 !important;
    }
    .stButton > button[kind="secondary"]:hover, .stFormSubmitButton > button[kind="secondary"]:hover {
        border-color: #0E7490 !important;
        color: #0E7490 !important;
        background: #F8FAFC !important;
    }

    /* Form Inputs */
    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-baseweb="select"] > div {
        border-radius: 10px !important;
        border-color: #CBD5E1 !important;
        background-color: #F8FAFC !important;
    }
    [data-testid="stTextInput"] input:focus,
    [data-testid="stNumberInput"] input:focus {
        border-color: #0E7490 !important;
        background-color: #FFFFFF !important;
        box-shadow: 0 0 0 3px rgba(14, 116, 144, 0.14) !important;
    }

    /* DataFrames */
    [data-testid="stDataFrame"] {
        border-radius: 12px !important;
        overflow: hidden;
        border: 1px solid #E2E8F0;
    }

    /* Custom HTML Section Typography */
    .section-eyebrow {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #0E7490;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .section-heading {
        font-size: 1.08rem;
        font-weight: 800;
        color: #0B2545;
        margin: 0 0 6px 0;
        letter-spacing: -0.01em;
    }
    .section-desc {
        font-size: 0.85rem;
        color: #64748B;
        line-height: 1.5;
        margin-bottom: 12px;
        font-variant-numeric: tabular-nums;
    }

    /* Realistic Platinum ATM Debit Card */
    .platinum-card {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 90% 15%, rgba(232, 201, 122, 0.25) 0%, transparent 45%),
            linear-gradient(135deg, #061529 0%, #0D2E54 55%, #0E6680 100%);
        color: #FFFFFF;
        border-radius: 18px;
        padding: 20px 22px;
        border: 1px solid rgba(232, 201, 122, 0.45);
        box-shadow: 0 16px 32px -10px rgba(6, 21, 41, 0.38);
        margin-bottom: 16px;
    }
    .platinum-top {
        display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 16px;
    }
    .platinum-brand {
        font-size: 0.69rem; font-weight: 800; letter-spacing: 0.09em; color: #E8C97A; white-space: nowrap;
    }
    .emv-row {
        display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px;
    }
    .emv-chip {
        width: 44px; height: 32px; border-radius: 7px;
        background: linear-gradient(135deg, #F3DC96 0%, #C9A84C 55%, #9B7826 100%);
        border: 1px solid rgba(255,255,255,0.35);
        box-shadow: inset 0 0 0 2px rgba(6, 21, 41, 0.18);
    }
    .card-digits {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.02rem; font-weight: 600; letter-spacing: 0.12em;
        color: #F8FAFC; margin-bottom: 16px; white-space: nowrap;
    }
    .card-footer {
        display: flex; justify-content: space-between; align-items: flex-end;
        font-size: 0.75rem; color: #CBD5E1; gap: 8px;
    }

    /* Responsive Demo Credentials Table (Zero horizontal scroll at 860px / 390px) */
    .demo-creds-list {
        display: flex;
        flex-direction: column;
        gap: 8px;
        margin-top: 6px;
    }
    .demo-cred-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px 12px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 8px 12px;
        font-size: 0.80rem;
        font-variant-numeric: tabular-nums;
    }
    .demo-cred-card {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        color: #0B2545;
        font-size: 0.80rem;
    }
    .demo-cred-pin {
        background: #E0F2FE;
        color: #0B2545;
        border: 1px solid #BAE6FD;
        border-radius: 6px;
        padding: 2px 8px;
        font-weight: 700;
        font-size: 0.76rem;
        white-space: nowrap;
    }

    /* Symmetrical FX Rate Cards: 4x1 on wide desktop, cleanly 2x2 below 1180px (never 3+1) */
    .fx-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
    }
    @media (max-width: 1180px) {
        .fx-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    .fx-tile {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 11px 12px;
        font-variant-numeric: tabular-nums;
    }
    .fx-tile-top {
        display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 5px;
    }
    .fx-code {
        font-size: 0.75rem; font-weight: 800; color: #0B2545;
        background: #E0F2FE; padding: 2px 7px; border-radius: 6px;
        letter-spacing: 0.03em;
    }
    .fx-rate-big {
        font-size: 1.08rem; font-weight: 800; color: #0B2545;
        font-variant-numeric: tabular-nums;
    }
    .fx-spread {
        font-size: 0.72rem; color: #64748B; margin-top: 3px;
        font-variant-numeric: tabular-nums;
    }

    /* Refined Private-Banking FX Conversion Banner (Clean Sans-Serif + Tabular Nums) */
    .fx-conv-banner {
        background: linear-gradient(90deg, #F0F9FF 0%, #F8FAFC 100%);
        border: 1px solid #BAE6FD;
        border-left: 4px solid #0E7490;
        border-radius: 12px;
        padding: 13px 16px;
        margin: 8px 0 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 6px 14px;
        font-variant-numeric: tabular-nums;
    }
    .fx-conv-main {
        font-size: 0.94rem;
        color: #334155;
        font-weight: 500;
        line-height: 1.45;
    }
    .fx-conv-amount {
        font-weight: 800;
        color: #0B2545;
        white-space: nowrap;
    }
    .fx-conv-result {
        font-weight: 800;
        color: #0E7490;
        font-size: 1.06rem;
        white-space: nowrap;
    }
    .fx-conv-rate {
        font-size: 0.80rem;
        font-weight: 600;
        color: #64748B;
        white-space: nowrap;
    }

    /* Financial Statement Totals Box (Altman Z-Score Clean Alignment) */
    .stmt-summary {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 12px;
        margin-top: 8px;
        font-variant-numeric: tabular-nums;
    }
    .stmt-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.81rem;
        padding: 3px 0;
        color: #475569;
    }
    .stmt-row + .stmt-row {
        border-top: 1px dashed #E2E8F0;
    }
    .stmt-row strong {
        color: #0B2545;
        font-weight: 700;
    }

    /* Authenticated Session Banner */
    .session-banner {
        background: linear-gradient(125deg, #071930 0%, #0E345A 65%, #0E7490 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 18px 22px;
        border-left: 5px solid #C9A84C;
        box-shadow: 0 10px 26px -8px rgba(7, 25, 48, 0.25);
        margin-bottom: 12px;
    }

    /* Equation Display Strip */
    .formula-strip {
        background: linear-gradient(90deg, #F0F9FF 0%, #F8FAFC 100%);
        border: 1px solid #BAE6FD;
        border-left: 4px solid #0E7490;
        border-radius: 12px;
        padding: 13px 18px;
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-variant-numeric: tabular-nums;
        font-size: 0.90rem;
        font-weight: 700;
        color: #0B2545;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px 14px;
    }

    /* Status & Category Pills */
    .pill {
        display: inline-flex; align-items: center; gap: 5px;
        padding: 4px 12px; border-radius: 999px;
        font-weight: 700; font-size: 0.76rem; letter-spacing: 0.02em;
        white-space: nowrap; flex-shrink: 0;
    }
    .pill-green { background: #DCFCE7; color: #065F46; border: 1px solid #34D399; }
    .pill-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FBBF24; }
    .pill-red { background: #FEE2E2; color: #991B1B; border: 1px solid #F87171; }
    .pill-gold { background: rgba(201, 168, 76, 0.22); color: #FDE68A; border: 1px solid rgba(232, 201, 122, 0.6); }

    /* Underwriting Decision Callout */
    .decision-card {
        border-radius: 14px;
        padding: 16px 20px;
        margin: 12px 0;
        border: 1px solid;
        display: flex;
        align-items: flex-start;
        gap: 14px;
    }
    .decision-safe { background: #ECFDF5; border-color: #10B981; color: #065F46; }
    .decision-grey { background: #FFFBEB; border-color: #F59E0B; color: #92400E; }
    .decision-distress { background: #FEF2F2; border-color: #EF4444; color: #991B1B; }
    .decision-icon {
        width: 34px; height: 34px; border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-weight: 800; font-size: 16px; flex-shrink: 0;
    }

    /* Compact Banking FX Table (All 5 columns fit cleanly at 1440px, 862px, and 390px) */
    .fx-table-wrap {
        width: 100%;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        overflow-x: auto;
        background: #FFFFFF;
    }
    .fx-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.80rem;
        font-variant-numeric: tabular-nums;
    }
    .fx-table thead th {
        background: #F8FAFC;
        color: #475569;
        font-weight: 700;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        padding: 9px 7px;
        border-bottom: 1px solid #E2E8F0;
        white-space: nowrap;
        text-align: left;
    }
    .fx-table thead th.num,
    .fx-table tbody td.num {
        text-align: right;
    }
    .fx-table tbody td {
        padding: 8px 7px;
        border-bottom: 1px solid #F1F5F9;
        color: #0F172A;
        white-space: nowrap;
    }
    .fx-table tbody tr:last-child td {
        border-bottom: none;
    }
    .fx-table tbody tr:hover td {
        background: #F8FAFC;
    }
    .fx-table td.fx-code-cell {
        font-weight: 700;
        color: #0B2545;
    }
    .fx-table td.fx-mid-cell {
        font-weight: 700;
        color: #0E7490;
    }
    @media (max-width: 1024px) {
        .fx-table { font-size: 0.75rem; }
        .fx-table thead th { font-size: 0.68rem; padding: 8px 5px; }
        .fx-table tbody td { padding: 7px 5px; }
    }
    @media (max-width: 640px) {
        .fx-table { font-size: 0.69rem; }
        .fx-table thead th { font-size: 0.61rem; padding: 6px 3px; letter-spacing: 0.01em; }
        .fx-table tbody td { padding: 6px 3px; }
    }

    /* Subtle Executive Footer (Right clearance prevents overlap with Streamlit Cloud "< Manage app" badge) */
    .bank-footer {
        margin-top: 28px;
        padding-top: 14px;
        padding-bottom: 12px;
        border-top: 1px solid #DCE4EC;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px 16px;
        font-size: 0.76rem;
        color: #64748B;
        font-variant-numeric: tabular-nums;
    }
    @media (min-width: 641px) {
        .bank-footer {
            padding-right: 156px;
        }
    }

    /* Desktop Equal-Height Cards (No Clipping / Overflow on Mobile) */
    @media (min-width: 901px) {
        .st-key-el_left_card,
        .st-key-el_right_card {
            min-height: 605px !important;
        }
    }

    /* Mobile & Tablet Responsiveness (<= 900px: prevent inner scrollbars in fixed-height desktop cards) */
    @media (max-width: 900px) {
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            height: auto !important;
            max-height: none !important;
            overflow: visible !important;
        }
    }

    /* Mobile Responsiveness (390px) */
    @media (max-width: 640px) {
        .bank-hero { padding: 18px 18px; border-radius: 16px; }
        .bank-hero h1 { font-size: 1.22rem; }
        .stApp .stTabs [role="tablist"] [role="tab"],
        .stApp .stTabs [data-baseweb="tab-list"] [role="tab"],
        .stApp .stTabs [data-baseweb="tab-list"] [data-baseweb="tab"] {
            padding: 8px 12px !important;
            font-size: 0.80rem !important;
        }
        .kpi-card { min-height: 98px; padding: 13px 14px; }
        .kpi-value { font-size: 1.24rem; }
        .card-digits { font-size: 0.90rem; letter-spacing: 0.09em; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Foreign Currency Exchange Rates in Egyptian Pounds — Central Bank of Egypt
# Official CBE Rates (Updated: Dec 9, 2026)
# --------------------------------------------------------------------------- #
FX_UPDATED_DATE = "Dec 9, 2026"
FX_RATES = [
    {"Currency": "US Dollar", "Symbol": "$", "Code": "USD", "ATM Buy (EGP)": 54.07, "ATM Sell (EGP)": 54.17, "Mid_EGP": 54.12},
    {"Currency": "Euro", "Symbol": "€", "Code": "EUR", "ATM Buy (EGP)": 58.68, "ATM Sell (EGP)": 58.90, "Mid_EGP": 58.79},
    {"Currency": "British Pound", "Symbol": "£", "Code": "GBP", "ATM Buy (EGP)": 70.30, "ATM Sell (EGP)": 70.62, "Mid_EGP": 70.46},
    {"Currency": "Saudi Riyal", "Symbol": "SR", "Code": "SAR", "ATM Buy (EGP)": 14.40, "ATM Sell (EGP)": 14.43, "Mid_EGP": 14.42},
    {"Currency": "UAE Dirham", "Symbol": "AED", "Code": "AED", "ATM Buy (EGP)": 14.72, "ATM Sell (EGP)": 14.75, "Mid_EGP": 14.74},
    {"Currency": "Kuwaiti Dinar", "Symbol": "KD", "Code": "KWD", "ATM Buy (EGP)": 174.79, "ATM Sell (EGP)": 175.06, "Mid_EGP": 174.92},
    {"Currency": "Swiss Franc", "Symbol": "Fr", "Code": "CHF", "ATM Buy (EGP)": 63.14, "ATM Sell (EGP)": 63.40, "Mid_EGP": 63.27},
    {"Currency": "Japanese Yen", "Symbol": "¥", "Code": "JPY", "ATM Buy (EGP)": 0.3352, "ATM Sell (EGP)": 0.3371, "Mid_EGP": 0.3361},
]
EGP_PER_UNIT = {"EGP": 1.0, **{r["Code"]: r["Mid_EGP"] for r in FX_RATES}}
USD_BUY_EGP = FX_RATES[0]["ATM Buy (EGP)"]
USD_SELL_EGP = FX_RATES[0]["ATM Sell (EGP)"]
USD_MID_EGP = EGP_PER_UNIT["USD"]
PLOTLY_CFG = {"displayModeBar": False}


def fmt_fx(val: float, code: str) -> str:
    return f"{val:.4f}" if code == "JPY" else f"{val:.2f}"

ALTMAN_SHORT_LABELS = {
    "Arabic Manufacturing Ltd. (Lecture Case — Safe Zone)": "Arabic Mfg. Ltd. (Safe Zone · Z=3.43)",
    "Nile Logistics & Transport Co. (Grey Zone Case)": "Nile Logistics Co. (Grey Zone)",
    "Delta Textiles Corp. (Distress Zone Case)": "Delta Textiles Corp. (Distress Zone)",
}


# --------------------------------------------------------------------------- #
# UI Helper Components
# --------------------------------------------------------------------------- #
def render_kpi_card(label, value, subtext="", tone="neutral"):
    """Semantic KPI card with tabular numbers and zero misleading arrows."""
    card_cls = f"kpi-card kpi-{tone}" if tone in ("positive", "warning", "danger") else "kpi-card"
    sub_cls = f"kpi-sub kpi-sub-{tone}" if tone in ("positive", "warning", "danger") else "kpi-sub kpi-sub-neutral"
    sub_html = f'<div class="{sub_cls}">{html.escape(str(subtext))}</div>' if subtext else '<div class="kpi-sub">&nbsp;</div>'
    st.markdown(
        f'<div class="{card_cls}">'
        f'<div class="kpi-label">{html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def tone_for_iscore_category(cat):
    if cat in ("Outstanding", "Very Good"):
        return "positive"
    if cat in ("Satisfactory", "Below Satisfactory"):
        return "warning"
    return "danger"


def tone_for_risk(risk):
    return {"Low": "positive", "Medium": "warning", "High": "danger"}.get(risk, "neutral")


def short_atm_name(location):
    """Shorten ATM locations so dropdowns stay crisp on 390px mobile viewports."""
    mapping = {
        "Main Branch - Downtown": "Downtown Branch",
        "City Mall - Level 1": "City Mall L1",
        "International Airport - Terminal 2": "Airport T2",
        "University Campus - North Gate": "Campus Gate",
    }
    return mapping.get(location, location.split(" - ")[0])


# --------------------------------------------------------------------------- #
# Database & Service Helpers
# --------------------------------------------------------------------------- #
def get_atm_service():
    """Return a fresh, thread-safe ATMService per rerun (safe for concurrent cloud users)."""
    svc_inst = ATMService(DB_PATH)
    if "failed_pin_attempts" not in st.session_state:
        st.session_state.failed_pin_attempts = {}
    svc_inst._failed_pin_attempts = st.session_state.failed_pin_attempts
    return svc_inst


def get_all_customers(conn):
    """Fetch all customers and their latest credit assessment without exposing plaintext PINs."""
    rows = conn.execute(
        """SELECT cu.ID AS customer_id,
                  cu.F_name || ' ' || cu.L_name AS customer_name,
                  a.acc_id, a.acc_number, a.acc_type, a.balance,
                  c.card_id, c.card_num, c.card_status,
                  fp.data_source, fp.dataset_label,
                  ca.credit_score, ca.risk_level
           FROM customer cu
           JOIN account a ON a.customer_id = cu.ID
           JOIN ATM_card c ON c.acc_id = a.acc_id
           LEFT JOIN financial_profile fp ON fp.customer_id = cu.ID
           LEFT JOIN credit_assessment ca ON ca.asse_id = (
               SELECT MAX(asse_id) FROM credit_assessment WHERE customer_id = cu.ID
           )
           ORDER BY cu.ID"""
    ).fetchall()

    records = []
    for r in rows:
        score = int(r["credit_score"]) if r["credit_score"] is not None else 600
        risk = r["risk_level"] if r["risk_level"] else ce.risk_level_for(score)
        records.append({
            "customer_id": r["customer_id"],
            "customer_name": r["customer_name"],
            "acc_id": r["acc_id"],
            "acc_number": r["acc_number"],
            "acc_type": r["acc_type"],
            "balance": float(r["balance"]),
            "card_id": r["card_id"],
            "card_num": r["card_num"],
            "masked_card": mask_card(r["card_num"]),
            "card_last4": r["card_num"][-4:],
            "card_status": r["card_status"],
            "credit_score": score,
            "iscore_category": ce.iscore_category(score),
            "risk_level": risk,
            "daily_limit": ce.DAILY_WITHDRAWAL_LIMITS[risk],
            "implied_pd_pct": ce.estimate_pd_from_score(score),
            "data_source": r["data_source"] or "Rule-based",
            "dataset_label": r["dataset_label"] or "-",
        })
    return records


def build_session_for_customer(conn, customer_id, atm_id):
    row = conn.execute(
        """SELECT c.card_id, c.card_num, a.acc_id, a.acc_number, a.acc_type,
                  cu.ID AS customer_id, cu.F_name || ' ' || cu.L_name AS customer_name,
                  m.ATM_ID AS atm_id, m.ATM_location AS atm_location
           FROM customer cu
           JOIN account a ON a.customer_id = cu.ID
           JOIN ATM_card c ON c.acc_id = a.acc_id,
                ATM m
           WHERE cu.ID = ? AND m.ATM_ID = ?""",
        (customer_id, atm_id),
    ).fetchone()
    return Session(**dict(row)) if row else None


def pill_class_for_risk(risk):
    return {"Low": "pill-green", "Medium": "pill-amber", "High": "pill-red"}.get(risk, "pill-amber")


def pill_class_for_iscore(cat):
    if cat in ("Outstanding", "Very Good"):
        return "pill-green"
    if cat in ("Satisfactory", "Below Satisfactory"):
        return "pill-amber"
    return "pill-red"


def show_tx_feedback(res):
    cat_after = ce.iscore_category(res.score_after) if res.score_after else ""
    delta_str = f"{res.score_before} → {res.score_after} ({res.score_delta:+d} pts)"
    if res.success:
        st.success(
            f"**{res.tran_type} Approved:** {res.message}  \n"
            f"**Balance:** `${money(res.balance)}` (`{money(res.balance * USD_MID_EGP)} EGP`)  •  "
            f"**I-Score:** `{delta_str}` — **{cat_after}** ({res.risk_after} Risk)"
        )
    else:
        st.error(
            f"**{res.tran_type} Declined:** {res.message}  \n"
            f"**Balance:** `${money(res.balance)}`  •  **I-Score Penalty:** `{delta_str}` — "
            f"**{cat_after}** ({res.risk_after} Risk)"
        )


# --------------------------------------------------------------------------- #
# Plotly Executive Charts (Clean, Modebar-Free, Overlap-Free Legends)
# --------------------------------------------------------------------------- #
def plot_iscore_gauge(score, title="Egyptian Credit Bureau I-Score"):
    cat = ce.iscore_category(score)
    bar_color = "#059669" if score >= 701 else ("#D97706" if score >= 521 else "#DC2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"font": {"size": 44, "color": "#0B2545", "family": "Plus Jakarta Sans"}},
            title={
                "text": f"<b>{title}</b><br><span style='font-size:13px;color:{bar_color};font-weight:700;'>{cat} (Scale 300–850)</span>",
                "font": {"size": 14, "color": "#475569"},
            },
            gauge={
                "axis": {"range": [300, 850], "tickwidth": 1, "tickcolor": "#64748B", "tickvals": [300, 400, 521, 626, 701, 751, 850]},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [300, 399], "color": "#FEE2E2"},
                    {"range": [399, 520], "color": "#FFEDD5"},
                    {"range": [520, 625], "color": "#FEF9C3"},
                    {"range": [625, 700], "color": "#E0F2FE"},
                    {"range": [700, 750], "color": "#DCFCE7"},
                    {"range": [750, 850], "color": "#A7F3D0"},
                ],
                "threshold": {"line": {"color": "#0B2545", "width": 3}, "thickness": 0.80, "value": score},
            },
        )
    )
    fig.update_layout(
        height=335,
        margin=dict(l=46, r=46, t=68, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


def plot_iscore_weights_donut(pillars):
    short_names = [
        "Payment History (35%)",
        "Utilization (30%)",
        "History Length (15%)",
        "Credit Mix (10%)",
        "New Credit (10%)",
    ]
    weights = [p["weight_pct"] for p in pillars]
    earned_text = [f"{p['points']:.1f} / {p['max_points']:.1f} pts ({p['score_pct']:.0f}%)" for p in pillars]
    colors = ["#065F46", "#D97706", "#EA580C", "#0284C7", "#16A34A"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=short_names,
                values=weights,
                hole=0.55,
                domain=dict(y=[0.18, 1.0]),
                textinfo="percent",
                textfont={"size": 12, "color": "#FFFFFF"},
                hovertext=earned_text,
                hovertemplate="<b>%{label}</b><br>Earned: %{hovertext}<extra></extra>",
                marker={"colors": colors, "line": {"color": "#FFFFFF", "width": 2.5}},
                sort=False,
            )
        ]
    )
    fig.update_layout(
        height=335,
        margin=dict(l=14, r=14, t=44, b=90),
        title={"text": "<b>I-Score 5-Pillar Weights (100%)</b>", "x": 0.5, "xanchor": "center", "font": {"size": 13.5, "color": "#0B2545"}},
        legend=dict(orientation="h", yanchor="top", y=-0.06, xanchor="center", x=0.5, font=dict(size=10.5)),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


def plot_iscore_pillar_bars(pillars):
    names = [p["label"] for p in pillars][::-1]
    earned = [p["points"] for p in pillars][::-1]
    remaining = [max(0.0, p["max_points"] - p["points"]) for p in pillars][::-1]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=earned, orientation="h", name="Earned Points",
        marker_color="#0E7490", text=[f"{v:.1f} pts" for v in earned], textposition="inside",
        insidetextfont=dict(color="#FFFFFF", size=11),
    ))
    fig.add_trace(go.Bar(
        y=names, x=remaining, orientation="h", name="Remaining Potential",
        marker_color="#E2E8F0",
    ))
    fig.update_layout(
        barmode="stack",
        height=275,
        margin=dict(l=12, r=18, t=58, b=22),
        title={"text": "<b>Pillar Contribution Breakdown (Earned vs. Max 550 Points)</b>", "y": 0.96, "font": {"size": 13.5, "color": "#0B2545"}},
        xaxis_title="Points Above 300 Floor",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


def plot_altman_z_zones(z_score):
    min_axis = min(0.0, round(z_score - 0.6, 1))
    max_axis = max(4.5, round(z_score + 0.8, 1))
    span = max(max_axis - min_axis, 1e-6)
    clamped_z = max(min_axis, min(max_axis, z_score))

    def norm_x(val):
        return max(0.06, min(0.94, (val - min_axis) / span))

    ticks = sorted({round(min_axis, 1), 0.0, 1.8, 3.0, round(max_axis, 1)})
    fig = go.Figure(
        go.Indicator(
            mode="number+gauge",
            value=z_score,
            number={"valueformat": ".4f", "font": {"size": 34, "color": "#0B2545", "family": "Plus Jakarta Sans"}},
            gauge={
                "shape": "bullet",
                "axis": {"range": [min_axis, max_axis], "tickvals": ticks, "tickfont": {"size": 12}},
                "threshold": {"line": {"color": "#0B2545", "width": 4}, "thickness": 0.92, "value": clamped_z},
                "bgcolor": "white",
                "steps": [
                    {"range": [min_axis, 1.8], "color": "#F97316"},
                    {"range": [1.8, 3.0], "color": "#94A3B8"},
                    {"range": [3.0, max_axis], "color": "#16A34A"},
                ],
                "bar": {"color": "#0B2545", "thickness": 0.26},
            },
        )
    )
    fig.add_annotation(x=norm_x((min_axis + 1.8) / 2.0), y=1.20, xref="paper", yref="paper", text="<b>Distress (&lt; 1.8)</b>", showarrow=False, font=dict(color="#C2410C", size=11.5))
    fig.add_annotation(x=norm_x(2.4), y=1.20, xref="paper", yref="paper", text="<b>Grey (1.8–3.0)</b>", showarrow=False, font=dict(color="#475569", size=11.5))
    fig.add_annotation(x=norm_x((3.0 + max_axis) / 2.0), y=1.20, xref="paper", yref="paper", text="<b>Safe (&gt; 3.0)</b>", showarrow=False, font=dict(color="#15803D", size=11.5))
    fig.update_layout(
        height=175,
        margin=dict(l=20, r=20, t=44, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


def plot_altman_contributions(ratios):
    labels = [f"{r['symbol']}<br>{r['measures']}" for r in ratios]
    vals = [r["weighted"] for r in ratios]
    colors = ["#0B2545" if v >= 0 else "#DC2626" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=280,
        margin=dict(l=16, r=16, t=46, b=24),
        title={"text": "<b>Weighted Ratio Contribution to Z-Score</b>", "font": {"size": 13.5, "color": "#0B2545"}},
        yaxis_title="Weighted Value",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"},
    )
    return fig


# --------------------------------------------------------------------------- #
# Bootstrap & Executive Masthead
# --------------------------------------------------------------------------- #
svc = get_atm_service()
conn = svc.conn

st.markdown(
    f"""
    <div class="bank-hero">
      <div class="bank-hero-left">
        <div class="bank-emblem">NB</div>
        <div>
          <div class="bank-kicker"><span class="live-dot"></span> CORE BANKING &amp; CREDIT RISK SUITE</div>
          <h1>National Digital Banking &amp; Credit Risk Platform</h1>
          <p>Private ATM Operations &bull; Egyptian Credit Bureau I-Score (Individual) &bull; Altman Z-Score (Corporate) &bull; Expected Loss Engine</p>
        </div>
      </div>
      <div class="hero-right">
        <div class="fx-pill">
          <span class="fx-pill-label">CBE FX Rate &bull; {FX_UPDATED_DATE}</span>
          <span class="fx-pill-val">1 USD = {USD_MID_EGP:.2f} EGP</span>
        </div>
        <div class="model-pill">
          <span class="model-pill-label">Dual Scoring Models</span>
          <span class="model-pill-val">I-Score &bull; Altman Z &bull; ML</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "ATM Portal",
    "Credit Risk Models",
    "Bank Dashboard",
    "Live Simulator",
])


# =========================================================================== #
# TAB 1: PRIVATE CUSTOMER ATM PORTAL + LIVE EGP FX BOARD
# =========================================================================== #
with tab1:
    atms = [dict(r) for r in svc.list_atms()]
    active_atm = next((a for a in atms if a["ATM_status"] == "Online"), atms[0])

    if "atm_session" not in st.session_state:
        st.session_state.atm_session = None
    if "last_tx_result" not in st.session_state:
        st.session_state.last_tx_result = None

    if st.session_state.atm_session is None:
        col_login, col_fx = st.columns([1.0, 1.38], gap="large")

        with col_login:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="platinum-card">
                      <div class="platinum-top">
                        <span class="platinum-brand">NATIONAL BANK PLATINUM ATM</span>
                        <span class="pill pill-green" style="font-size:0.68rem;padding:2px 9px;">● {html.escape(active_atm['ATM_status'])}</span>
                      </div>
                      <div class="emv-row">
                        <div class="emv-chip"></div>
                        <span style="font-size:0.74rem;letter-spacing:0.1em;color:#E8C97A;font-weight:700;">CONTACTLESS &bull; EMV</span>
                      </div>
                      <div class="card-digits">•••• &nbsp;•••• &nbsp;•••• &nbsp;••••</div>
                      <div class="card-footer">
                        <div>
                          <div style="font-size:0.62rem;text-transform:uppercase;color:#94A3B8;">ACTIVE TERMINAL</div>
                          <div style="font-weight:600;color:#FFFFFF;">{html.escape(active_atm['ATM_location'])}</div>
                        </div>
                        <div style="text-align:right;">
                          <div style="font-size:0.62rem;text-transform:uppercase;color:#94A3B8;">SECURITY</div>
                          <div style="font-weight:600;color:#E8C97A;">SHA-256 PIN</div>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div class="section-eyebrow">Cardholder Authentication</div>'
                    '<div class="section-heading">Insert Card &amp; Enter PIN</div>'
                    '<div class="section-desc">Account balances, I-Score ratings, and transaction logs remain strictly private until Card + PIN verification.</div>',
                    unsafe_allow_html=True,
                )

                with st.form("atm_login_form", border=False):
                    card_input = st.text_input("16-Digit Card Number", placeholder="4000 1234 5678 9010")
                    pin_input = st.text_input("4-Digit PIN", placeholder="••••", type="password")
                    login_btn = st.form_submit_button("Authenticate & Enter ATM", use_container_width=True, type="primary")

                    if login_btn:
                        try:
                            session = svc.authenticate(card_input, pin_input, active_atm["ATM_ID"])
                            st.session_state.atm_session = session
                            st.session_state.last_tx_result = None
                            st.rerun()
                        except AuthenticationError as exc:
                            st.error(f"Access Denied: {exc}")

                with st.expander("Demo Testing Cards (Card Number & PIN Only)", expanded=False):
                    st.caption("For testing convenience — no balances or risk levels are exposed before login:")
                    demo_rows_html = '<div class="demo-creds-list">'
                    for idx, cust in enumerate(CUSTOMERS, start=1):
                        cnum, cpin = cust["card"]
                        formatted_card = f"{cnum[0:4]} {cnum[4:8]} {cnum[8:12]} {cnum[12:16]}"
                        demo_rows_html += (
                            f'<div class="demo-cred-row">'
                            f'<span style="font-weight:700;color:#475569;">Card {idx}</span>'
                            f'<span class="demo-cred-card">{formatted_card}</span>'
                            f'<span class="demo-cred-pin">PIN: {cpin}</span>'
                            f'</div>'
                        )
                    demo_rows_html += '</div>'
                    st.markdown(demo_rows_html, unsafe_allow_html=True)

        with col_fx:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-eyebrow">Treasury &amp; Foreign Exchange</div>'
                    '<div class="section-heading">Foreign Currency Exchange Rates in Egyptian Pound (EGP)</div>'
                    f'<div class="section-desc">Central Bank of Egypt (CBE) official rates ({FX_UPDATED_DATE}) &nbsp;&middot;&nbsp; <strong style="color:#0B2545;">1 USD = {USD_MID_EGP:.2f} EGP</strong> &nbsp;&middot;&nbsp; Buy <strong style="color:#0B2545;">{USD_BUY_EGP:.2f} EGP</strong> &nbsp;/&nbsp; Sell <strong style="color:#0B2545;">{USD_SELL_EGP:.2f} EGP</strong></div>',
                    unsafe_allow_html=True,
                )

                # Symmetrical 4x1 (wide) -> 2x2 (<= 1180px) FX Highlight Tiles
                tiles_html = '<div class="fx-grid">'
                for item in FX_RATES[:4]:
                    tiles_html += (
                        f'<div class="fx-tile">'
                        f'<div class="fx-tile-top"><span class="fx-code">{item["Code"]}</span>'
                        f'<span style="font-size:0.72rem;color:#64748B;font-weight:600;">{item["Currency"]}</span></div>'
                        f'<div class="fx-rate-big">{item["Mid_EGP"]:.2f} <span style="font-size:0.72rem;color:#64748B;">EGP</span></div>'
                        f'<div class="fx-spread">Buy {item["ATM Buy (EGP)"]:.2f} &middot; Sell {item["ATM Sell (EGP)"]:.2f}</div>'
                        f'</div>'
                    )
                tiles_html += '</div>'
                st.markdown(tiles_html, unsafe_allow_html=True)

                fx_c1, fx_c2, fx_c3 = st.columns([1.15, 1, 1])
                currency_codes = ["USD", "EGP", "EUR", "GBP", "SAR", "AED", "KWD", "CHF", "JPY"]
                with fx_c1:
                    conv_amt = st.number_input("Convert Amount", min_value=1.0, value=100.0, step=50.0)
                with fx_c2:
                    from_curr = st.selectbox("From Currency", currency_codes, index=0)
                with fx_c3:
                    to_curr = st.selectbox("To Currency", currency_codes, index=1)

                rate = EGP_PER_UNIT[from_curr] / EGP_PER_UNIT[to_curr]
                converted_val = conv_amt * rate
                st.markdown(
                    f"""
                    <div class="fx-conv-banner">
                      <div class="fx-conv-main">
                        Live Conversion:
                        <span class="fx-conv-amount">{money(conv_amt)}&nbsp;{from_curr}</span>
                        &nbsp;=&nbsp;
                        <span class="fx-conv-result">{money(converted_val)}&nbsp;{to_curr}</span>
                      </div>
                      <div class="fx-conv-rate">1&nbsp;{from_curr} = {rate:.4f}&nbsp;{to_curr}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                fx_rows_html = "".join(
                    f"<tr>"
                    f"<td>{html.escape(r['Currency'])} ({html.escape(r['Symbol'])})</td>"
                    f"<td class='fx-code-cell'>{html.escape(r['Code'])}</td>"
                    f"<td class='num'>{fmt_fx(r['ATM Buy (EGP)'], r['Code'])}</td>"
                    f"<td class='num'>{fmt_fx(r['ATM Sell (EGP)'], r['Code'])}</td>"
                    f"<td class='num fx-mid-cell'>{fmt_fx(r['Mid_EGP'], r['Code'])}</td>"
                    f"</tr>"
                    for r in FX_RATES
                )
                st.markdown(
                    f"""
                    <div class="fx-table-wrap">
                      <table class="fx-table">
                        <thead>
                          <tr>
                            <th>Currency</th>
                            <th>Code</th>
                            <th class="num">Buy (EGP)</th>
                            <th class="num">Sell (EGP)</th>
                            <th class="num">Mid (EGP)</th>
                          </tr>
                        </thead>
                        <tbody>{fx_rows_html}</tbody>
                      </table>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    else:
        # Authenticated Private Cardholder Portal
        s: Session = st.session_state.atm_session
        profile = svc.credit_profile(s)
        latest = profile["latest"]
        b = profile["breakdown"]
        iscore_cat = b["iscore_category"]
        bal_usd = profile["balance"]
        bal_egp = bal_usd * EGP_PER_UNIT["USD"]

        hdr_l, hdr_r = st.columns([4.4, 1], vertical_alignment="center", gap="medium")
        with hdr_l:
            st.markdown(
                f"""
                <div class="session-banner" style="margin-bottom:0;">
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
                    <div>
                      <div style="font-size:0.72rem;letter-spacing:0.1em;color:#E8C97A;font-weight:700;">VERIFIED CARDHOLDER SESSION</div>
                      <div style="font-size:1.36rem;font-weight:800;margin-top:2px;">{html.escape(s.customer_name)}</div>
                      <div style="font-size:0.82rem;color:#CBD5E1;margin-top:4px;">
                        Account <b>{html.escape(s.acc_number)}</b> ({html.escape(s.acc_type)}) &nbsp;&bull;&nbsp; Card <b>{mask_card(s.card_num)}</b> &nbsp;&bull;&nbsp; Terminal: {html.escape(s.atm_location)}
                      </div>
                    </div>
                    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                      <span class="pill {pill_class_for_iscore(iscore_cat)}">I-Score: {iscore_cat}</span>
                      <span class="pill {pill_class_for_risk(latest['risk_level'])}">ATM {latest['risk_level']} Risk Tier</span>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with hdr_r:
            if st.button("Eject Card (Logout)", use_container_width=True, type="primary"):
                st.session_state.atm_session = None
                st.session_state.last_tx_result = None
                st.rerun()

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        if st.session_state.last_tx_result is not None:
            show_tx_feedback(st.session_state.last_tx_result)

        # Semantic KPI Cards (No misleading green up arrows)
        k1, k2, k3, k4, k5 = st.columns(5, gap="small")
        with k1:
            render_kpi_card("Available Balance", f"${money(bal_usd)}", f"{money(bal_egp)} EGP (@ {USD_MID_EGP:.2f})", tone="neutral")
        with k2:
            render_kpi_card("Egyptian I-Score", f"{latest['credit_score']} / 850", iscore_cat, tone=tone_for_iscore_category(iscore_cat))
        with k3:
            render_kpi_card("Dynamic Daily Limit", f"${money(profile['daily_limit'])}", f"{latest['risk_level']} Risk Tier", tone=tone_for_risk(latest["risk_level"]))
        with k4:
            used_tone = "warning" if profile["withdrawn_today"] > 0 else "neutral"
            render_kpi_card("Remaining Today", f"${money(profile['remaining_today'])}", f"Used today: ${money(profile['withdrawn_today'])}", tone=used_tone)
        with k5:
            if profile["overdraft_eligible"]:
                od_sub = f"In use: ${money(profile['overdraft_in_use'])}" if profile["overdraft_in_use"] > 0 else "Low Risk Facility ($2,000)"
                od_tone = "warning" if profile["overdraft_in_use"] > 0 else "positive"
                render_kpi_card("Smart Overdraft", f"${money(profile['overdraft_available'])}", od_sub, tone=od_tone)
            else:
                render_kpi_card("Smart Overdraft", "Not Eligible", "Requires Score >= 700", tone="neutral")

        used_ratio = min(1.0, profile["withdrawn_today"] / max(profile["daily_limit"], 1.0))
        st.progress(
            used_ratio,
            text=f"Daily Withdrawal Limit Usage: ${money(profile['withdrawn_today'])} / ${money(profile['daily_limit'])}  •  "
                 f"Foreign Equivalents (1 USD = {USD_MID_EGP:.2f} EGP): {money(bal_egp)} EGP | €{money(bal_egp / EGP_PER_UNIT['EUR'])} EUR | {money(bal_egp / EGP_PER_UNIT['SAR'])} SAR",
        )

        g1, g2 = st.columns([1.0, 1.15], gap="medium")
        with g1:
            with st.container(border=True):
                st.plotly_chart(plot_iscore_gauge(latest["credit_score"]), use_container_width=True, config=PLOTLY_CFG, key="atm_iscore_gauge")
        with g2:
            with st.container(border=True):
                st.plotly_chart(plot_iscore_weights_donut(b["pillars"]), use_container_width=True, config=PLOTLY_CFG, key="atm_iscore_donut")

        # 3 Equal-Height Elevated ATM Action Cards
        act1, act2, act3 = st.columns(3, gap="medium")
        with act1:
            with st.container(border=True, height=385):
                st.markdown('<div class="section-eyebrow">Cash In</div><div class="section-heading">Deposit Cash</div>', unsafe_allow_html=True)
                st.caption("Tiered I-Score bonus: **<$100 (+0)** · **$100–$499 (+2)** · **$500–$1,999 (+5)** · **$2,000+ (+8 pts)**.")
                with st.form("customer_deposit_form", border=False):
                    dep_amt = st.number_input("Deposit Amount ($)", min_value=1.0, max_value=100000.0, value=500.0, step=50.0)
                    if st.form_submit_button("Confirm Deposit", use_container_width=True):
                        try:
                            st.session_state.last_tx_result = svc.deposit(s, dep_amt)
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

        with act2:
            with st.container(border=True, height=385):
                st.markdown('<div class="section-eyebrow">Cash Out</div><div class="section-heading">Withdraw Cash</div>', unsafe_allow_html=True)
                if profile["overdraft_eligible"]:
                    st.caption(
                        f"Overdraft up to **${money(profile['overdraft_available'])}** (accessible **${money(bal_usd + profile['overdraft_available'])}**). "
                        "Score impact: **$1k+ (-2)** · **$2.5k+ (-5)** · **Bal <$500 (-5)** · **Overdraft (-15+)** · **Failed (-10)**."
                    )
                else:
                    st.caption(
                        f"Max allowed: **${money(min(bal_usd, profile['remaining_today']))}**. "
                        "Score impact: **$1k+ (-2)** · **$2.5k+ (-5)** · **Bal <$500 (-5)** · **Failed (-10 pts)**."
                    )
                with st.form("customer_withdraw_form", border=False):
                    wd_amt = st.number_input("Withdrawal Amount ($)", min_value=1.0, max_value=50000.0, value=500.0, step=100.0)
                    if st.form_submit_button("Dispense Cash", use_container_width=True, type="primary"):
                        try:
                            st.session_state.last_tx_result = svc.withdraw(s, wd_amt)
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

        with act3:
            with st.container(border=True, height=385):
                st.markdown('<div class="section-eyebrow">Credit Settlement</div><div class="section-heading">Pay Active Credit / Loan</div>', unsafe_allow_html=True)
                active_credits = [dict(r) for r in svc.get_active_credits(s)]
                if not active_credits:
                    st.info("No active credit or overdraft obligations outstanding.")
                    st.caption("Any Low-Risk Smart Overdraft used at the ATM will appear here for instant repayment.")
                else:
                    st.caption("Settling an Active loan flips its status to Paid and boosts Payment History.")
                    with st.form("customer_repay_form", border=False):
                        c_lbls = [f"#{c['history_id']} · {c['credit_type']} (${money(c['credit_acc'])})" for c in active_credits]
                        ch_lbl = st.selectbox("Active Obligation", c_lbls)
                        ch_c = active_credits[c_lbls.index(ch_lbl)]
                        repay_full = st.checkbox("Pay full outstanding amount", value=True)
                        part_amt = st.number_input("Custom amount ($)", min_value=1.0, max_value=float(max(ch_c["credit_acc"], 1.0)), value=float(ch_c["credit_acc"]), step=50.0)
                        if st.form_submit_button("Confirm Repayment", use_container_width=True):
                            try:
                                st.session_state.last_tx_result = svc.repay_credit(s, ch_c["history_id"], None if repay_full else part_amt)
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))

        # Equal-Height Bottom History Cards
        t_col1, t_col2 = st.columns([1.2, 1], gap="medium")
        with t_col1:
            with st.container(border=True, height=390):
                st.markdown('<div class="section-eyebrow">Statement</div><div class="section-heading">Personal ATM Transaction History</div>', unsafe_allow_html=True)
                tx_rows = [dict(r) for r in svc.mini_statement(s, limit=25)]
                if tx_rows:
                    st.dataframe(pd.DataFrame([
                        {
                            "ID": r["tran_id"],
                            "Date": r["tran_date"],
                            "Type": r["tran_type"],
                            "Amount": f"${money(r['amount'])}",
                            "Status": r["tran_status"],
                            "Terminal": short_atm_name(r["ATM_location"]),
                        }
                        for r in tx_rows
                    ]), use_container_width=True, hide_index=True, height=285)
                else:
                    st.info("No ATM transactions recorded yet.")

        with t_col2:
            with st.container(border=True, height=390):
                st.markdown('<div class="section-eyebrow">Credit Bureau</div><div class="section-heading">Personal Credit History</div>', unsafe_allow_html=True)
                ch_rows = [dict(r) for r in profile["credit_records"]]
                if ch_rows:
                    st.dataframe(pd.DataFrame([
                        {
                            "ID": r["history_id"],
                            "Credit Type": r["credit_type"],
                            "Amount ($)": f"${money(r['credit_acc'])}",
                            "Status": r["payment_status"],
                        }
                        for r in ch_rows
                    ]), use_container_width=True, hide_index=True, height=220)

                with st.expander("View 5-Pillar I-Score & AI Benchmark", expanded=False):
                    st.dataframe(pd.DataFrame([
                        {
                            "Pillar": p["label"],
                            "Weight": f"{p['weight_pct']}%",
                            "Earned": f"{p['points']:.1f} / {p['max_points']:.1f}",
                            "Score %": f"{p['score_pct']:.1f}%",
                        }
                        for p in b["pillars"]
                    ] + [
                        {
                            "Pillar": "ATM Behavior (Deposits / Outflow / Failed)",
                            "Weight": "Live",
                            "Earned": f"{b['behavioral_points']:+d} pts",
                            "Score %": f"Dep +{b['deposit_points']} · Out {b.get('heavy_withdrawal_points', 0)} · LowBal {b.get('low_balance_penalty', 0)} · Fail {b['failed_points']}",
                        }
                    ]), use_container_width=True, hide_index=True)
                    if b.get("ml"):
                        pr = b["ml"]["probabilities"]
                        st.info(
                            f"AI/ML Benchmark (100k Kaggle Model): **{b['ml']['label']}** "
                            f"(Good {pr.get('Good',0)*100:.1f}% · Standard {pr.get('Standard',0)*100:.1f}% · Poor {pr.get('Poor',0)*100:.1f}%)"
                        )

        with st.expander("Security Settings: Change 4-Digit ATM PIN", expanded=False):
            with st.form("customer_change_pin_form", border=False):
                pc_1, pc_2, pc_3 = st.columns(3, gap="medium")
                with pc_1:
                    cur_pin = st.text_input("Current 4-Digit PIN", type="password", max_chars=4)
                with pc_2:
                    new_pin_1 = st.text_input("New 4-Digit PIN", type="password", max_chars=4)
                with pc_3:
                    new_pin_2 = st.text_input("Confirm New PIN", type="password", max_chars=4)
                if st.form_submit_button("Update ATM PIN"):
                    if new_pin_1 != new_pin_2:
                        st.error("New PIN and confirmation do not match.")
                    else:
                        try:
                            svc.change_pin(s, cur_pin, new_pin_1)
                            st.success("Your ATM PIN has been updated securely (SHA-256 salted hash).")
                        except ValueError as exc:
                            st.error(str(exc))


# =========================================================================== #
# TAB 2: DUAL CREDIT RISK MODELS (METHOD 1: I-SCORE & METHOD 2: ALTMAN Z)
# =========================================================================== #
with tab2:
    m_tab1, m_tab2, m_tab3 = st.tabs([
        "Method 1: Egyptian I-Score",
        "Method 2: Altman Z-Score",
        "Expected Loss (EL)",
    ])

    # ----------------------------------------------------------------------- #
    # METHOD 1: INDIVIDUAL CREDIT SCORING — EGYPTIAN CREDIT BUREAU I-SCORE
    # ----------------------------------------------------------------------- #
    with m_tab1:
        st.markdown(
            """
            <div class="formula-strip">
              <span>I-Score (300–850) = 300 + 550 &times; [ 35% Payment History + 30% Credit Utilization + 15% History Length + 10% Credit Mix + 10% New Credit ] + ATM Behavior</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            mode_iscore = st.radio(
                "Assessment Mode:",
                ["Existing Bank Customer (53 Profiles)", "Interactive What-If I-Score Simulator"],
                horizontal=True,
            )
            if mode_iscore == "Existing Bank Customer (53 Profiles)":
                cust_list = get_all_customers(conn)
                cust_opts = [
                    f"#{c['customer_id']} {c['customer_name']} · I-Score {c['credit_score']} ({c['risk_level']})"
                    for c in cust_list
                ]
                chosen_idx = st.selectbox("Select Bank Customer Profile:", range(len(cust_opts)), format_func=lambda i: cust_opts[i])
                chosen_c = cust_list[chosen_idx]
                res_iscore = ce.calculate_score(conn, chosen_c["customer_id"])
                ml_bench = res_iscore.get("ml")
            else:
                ml_bench = None
                sc1, sc2, sc3 = st.columns(3, gap="medium")
                with sc1:
                    st.markdown("**A. Payment History (35%)**")
                    w_paid = st.slider("Paid Credit Accounts", 0, 8, 3)
                    w_active = st.slider("Active (Unpaid) Loans", 0, 6, 1)
                    w_late = st.slider("Late Payment Records", 0, 4, 0)
                    w_def = st.slider("Defaulted Loans", 0, 3, 0)
                    w_del = st.slider("Delayed Payments Count", 0, 25, 2)
                    w_days = st.slider("Avg Delay From Due Date (Days)", 0, 60, 4)
                with sc2:
                    st.markdown("**B. Utilization (30%) & C. History Length (15%)**")
                    w_util = st.slider("Credit Utilization Ratio (% · <30% optimal)", 0.0, 100.0, 24.0, step=1.0)
                    w_years = st.slider("Length of Credit History (Years)", 0.5, 25.0, 12.0, step=0.5)
                    st.markdown("**ATM Behavioral Activity**")
                    w_dep = st.slider("ATM Deposits ($500–$1,999 · +5 pts each)", 0, 10, 2)
                    w_hwd = st.slider("Heavy Withdrawals ($1,000+ · -2 pts each)", 0, 10, 0)
                    w_mwd = st.slider("Major Withdrawals ($2,500+ · -5 pts each)", 0, 10, 0)
                    w_fail = st.slider("Failed ATM Transactions (-10 pts each)", 0, 10, 0)
                    w_low_bal = st.checkbox("Low Account Balance (< $500 · -5 pts)", value=False)
                with sc3:
                    st.markdown("**D. Credit Mix (10%) & E. New Credit (10%)**")
                    w_mix = st.selectbox("Credit Mix Quality", ["Good", "Standard", "Bad"], index=0)
                    w_types = st.slider("Distinct Credit Types (Card, Auto, Mortgage)", 1, 5, 3)
                    w_inq = st.slider("New Hard Inquiries (Past 2 Years)", 0, 15, 2)

                res_iscore = ce.compute_iscore_from_inputs(
                    paid_count=w_paid, active_count=w_active, late_count=w_late, default_count=w_def,
                    num_delayed_payments=w_del, delay_days=w_days, credit_utilization_pct=w_util,
                    credit_history_months=w_years * 12.0, credit_mix=w_mix,
                    distinct_credit_types=w_types, num_inquiries=w_inq,
                    atm_deposits=w_dep, atm_failed=w_fail,
                    heavy_withdrawal_count=w_hwd + w_mwd,
                    heavy_withdrawal_points=w_hwd * -2 + w_mwd * -5,
                    low_balance_penalty=ce.LOW_BALANCE_PENALTY if w_low_bal else 0,
                )

        ik1, ik2, ik3, ik4, ik5 = st.columns(5, gap="small")
        cat_tone = tone_for_iscore_category(res_iscore["iscore_category"])
        r_tone = tone_for_risk(res_iscore["risk_level"])
        pd_tone = "positive" if res_iscore["implied_pd_pct"] <= 1.5 else ("warning" if res_iscore["implied_pd_pct"] <= 7.5 else "danger")
        with ik1:
            render_kpi_card("Final I-Score", f"{res_iscore['score']} / 850", f"5-Pillar Base: {res_iscore['iscore_5factor']:.0f}", tone=cat_tone)
        with ik2:
            render_kpi_card("I-Score Category", res_iscore["iscore_category"], "Egyptian Credit Bureau", tone=cat_tone)
        with ik3:
            render_kpi_card("ATM Risk Tier", f"{res_iscore['risk_level']} Risk", "Overdraft Eligible" if res_iscore["risk_level"] == "Low" else "No Overdraft", tone=r_tone)
        with ik4:
            render_kpi_card("ATM Daily Limit", f"${money(ce.DAILY_WITHDRAWAL_LIMITS[res_iscore['risk_level']])}", "Dynamic Withdrawal Cap", tone="neutral")
        with ik5:
            render_kpi_card("Implied Annual PD", f"{res_iscore['implied_pd_pct']:.1f}%", "Default Probability", tone=pd_tone)

        ic1, ic2 = st.columns([1.0, 1.15], gap="medium")
        with ic1:
            with st.container(border=True):
                st.plotly_chart(plot_iscore_gauge(res_iscore["score"]), use_container_width=True, config=PLOTLY_CFG, key="m1_iscore_gauge")
        with ic2:
            with st.container(border=True):
                st.plotly_chart(plot_iscore_weights_donut(res_iscore["pillars"]), use_container_width=True, config=PLOTLY_CFG, key="m1_iscore_donut")

        with st.container(border=True):
            st.plotly_chart(plot_iscore_pillar_bars(res_iscore["pillars"]), use_container_width=True, config=PLOTLY_CFG, key="m1_iscore_bars")

        with st.container(border=True):
            st.markdown('<div class="section-eyebrow">Scoring Audit</div><div class="section-heading">5-Pillar Egyptian I-Score Breakdown</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([
                {
                    "Pillar": p["label"],
                    "Weight": f"{p['weight_pct']}%",
                    "Earned Points": f"{p['points']:.1f} / {p['max_points']:.1f}",
                    "Score %": f"{p['score_pct']:.1f}%",
                    "Scoring Basis": p["detail"],
                }
                for p in res_iscore["pillars"]
            ] + [
                {
                    "Pillar": "ATM Behavioral Adjustment",
                    "Weight": "Live",
                    "Earned Points": f"{res_iscore['behavioral_points']:+d} pts",
                    "Score %": "-",
                    "Scoring Basis": (
                        f"{res_iscore['deposit_count']} deposits (+{res_iscore['deposit_points']} tiered), "
                        f"{res_iscore.get('heavy_withdrawal_count', 0)} heavy withdrawals ({res_iscore.get('heavy_withdrawal_points', 0)}), "
                        f"low-balance ({res_iscore.get('low_balance_penalty', 0)}), "
                        f"{res_iscore['failed_count']} failed ({res_iscore['failed_points']})"
                    ),
                }
            ]), use_container_width=True, hide_index=True)

            if ml_bench:
                probs = ml_bench["probabilities"]
                st.info(
                    f"Independent AI/ML Classifier Benchmark (Gradient Boosting on 100k Kaggle Rows): "
                    f"**{ml_bench['label']}** — Good {probs.get('Good',0)*100:.1f}% · "
                    f"Standard {probs.get('Standard',0)*100:.1f}% · Poor {probs.get('Poor',0)*100:.1f}%"
                )

        with st.container(border=True):
            st.markdown('<div class="section-eyebrow">Reference Standard</div><div class="section-heading">Official Egyptian Credit Bureau (I-Score) Scale</div>', unsafe_allow_html=True)
            tier_desc = {
                "Outstanding": "Low Risk ($10,000/day + Overdraft)",
                "Very Good": "Low Risk ($10,000/day + Overdraft)",
                "Satisfactory": "Medium (626–699) / Low (700)",
                "Below Satisfactory": "High (521–579) / Medium (580–625)",
                "High Risk": "High Risk ($2,000/day)",
                "Defaulting": "High Risk ($2,000/day)",
            }
            st.dataframe(pd.DataFrame([
                {
                    "Minimum Score": lo,
                    "Maximum Score": hi,
                    "Score Category": label,
                    "Implied Annual PD": f"{ce.estimate_pd_from_score((lo + hi) // 2):.1f}%",
                    "ATM Risk Tier": tier_desc.get(label, ce.risk_level_for((lo + hi) // 2)),
                    "Current Selection": "ACTIVE BAND" if label == res_iscore["iscore_category"] else "",
                }
                for lo, hi, label in ce.ISCORE_CATEGORIES
            ]), use_container_width=True, hide_index=True)

    # ----------------------------------------------------------------------- #
    # METHOD 2: CORPORATE CREDIT RISK — ALTMAN Z-SCORE MODEL
    # ----------------------------------------------------------------------- #
    with m_tab2:
        st.markdown(
            """
            <div class="formula-strip">
              <span>Z = 1.2 X<sub>1</sub> + 1.4 X<sub>2</sub> + 3.3 X<sub>3</sub> + 0.6 X<sub>4</sub> + 0.99 X<sub>5</sub></span>
              <span style="font-size:0.80rem;color:#475569;font-weight:600;">Safe: Z &gt; 3.0 &nbsp;&middot;&nbsp; Grey: 1.8–3.0 &nbsp;&middot;&nbsp; Distress: Z &lt; 1.8</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            ap1, ap2 = st.columns([1.4, 1], gap="medium")
            preset_keys = list(ce.ALTMAN_PRESETS.keys())
            with ap1:
                preset_name = st.selectbox(
                    "Corporate Financial Preset:",
                    preset_keys,
                    index=0,
                    format_func=lambda k: ALTMAN_SHORT_LABELS.get(k, k),
                )
                pr = ce.ALTMAN_PRESETS[preset_name]
            with ap2:
                input_mode = st.radio(
                    "Financial Input Mode:",
                    ["Full Financial Statements", "Direct 7 Summary Inputs"],
                    horizontal=True,
                )

            if input_mode == "Full Financial Statements":
                bs1, bs2, inc = st.columns(3, gap="medium")
                with bs1:
                    st.markdown('<div class="section-eyebrow">Balance Sheet</div><div class="section-heading">Assets</div>', unsafe_allow_html=True)
                    a_cash = st.number_input("Cash ($)", value=pr["cash"], step=1000.0, key=f"c_{preset_name}")
                    a_inv = st.number_input("Inventory ($)", value=pr["inventory"], step=1000.0, key=f"inv_{preset_name}")
                    a_ar = st.number_input("Accounts Receivable ($)", value=pr["accounts_receivable"], step=1000.0, key=f"ar_{preset_name}")
                    a_bld = st.number_input("Buildings ($)", value=pr["buildings"], step=1000.0, key=f"bld_{preset_name}")
                    a_eqp = st.number_input("Production Lines & Equipment ($)", value=pr["equipment"], step=1000.0, key=f"eqp_{preset_name}")
                    current_assets = a_cash + a_inv + a_ar
                    fixed_assets = a_bld + a_eqp
                    total_assets = current_assets + fixed_assets
                    st.markdown(
                        f'<div class="stmt-summary">'
                        f'<div class="stmt-row"><span>Current Assets</span><strong>${money(current_assets)}</strong></div>'
                        f'<div class="stmt-row"><span>Fixed Assets</span><strong>${money(fixed_assets)}</strong></div>'
                        f'<div class="stmt-row"><span>Total Assets</span><strong>${money(total_assets)}</strong></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                with bs2:
                    st.markdown('<div class="section-eyebrow">Balance Sheet</div><div class="section-heading">Liabilities &amp; Equity</div>', unsafe_allow_html=True)
                    l_ap = st.number_input("Accounts Payable ($)", value=pr["accounts_payable"], step=1000.0, key=f"ap_{preset_name}")
                    l_ltl = st.number_input("Long-Term Loan ($)", value=pr["long_term_loan"], step=1000.0, key=f"ltl_{preset_name}")
                    e_cs = st.number_input("Common Stock ($)", value=pr["common_stock"], step=1000.0, key=f"cs_{preset_name}")
                    e_re = st.number_input("Retained Earnings ($)", value=pr["retained_earnings"], step=1000.0, key=f"re_{preset_name}")
                    total_liabilities = l_ap + l_ltl
                    market_value_equity = e_cs + e_re
                    working_capital = current_assets - l_ap
                    retained_earnings = e_re
                    st.markdown(
                        f'<div class="stmt-summary">'
                        f'<div class="stmt-row"><span>Total Liabilities</span><strong>${money(total_liabilities)}</strong></div>'
                        f'<div class="stmt-row"><span>Total Equity</span><strong>${money(market_value_equity)}</strong></div>'
                        f'<div class="stmt-row"><span>Working Capital</span><strong>${money(working_capital)}</strong></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                with inc:
                    st.markdown('<div class="section-eyebrow">Performance</div><div class="section-heading">Income Statement</div>', unsafe_allow_html=True)
                    inc_rev = st.number_input("Revenues / Sales ($)", value=pr["revenues"], step=1000.0, key=f"rev_{preset_name}")
                    inc_cogs = st.number_input("Cost of Goods Sold ($)", value=pr["cogs"], step=1000.0, key=f"cogs_{preset_name}")
                    inc_adm = st.number_input("Administrative Expenses ($)", value=pr["admin_expenses"], step=1000.0, key=f"adm_{preset_name}")
                    inc_int = st.number_input("Loan Interest ($)", value=pr["loan_interest"], step=500.0, key=f"int_{preset_name}")
                    inc_tax = st.number_input("Taxes ($)", value=pr["taxes"], step=500.0, key=f"tax_{preset_name}")
                    gross_profit = inc_rev - inc_cogs
                    ebit = gross_profit - inc_adm
                    net_income = ebit - inc_int - inc_tax
                    sales = inc_rev
                    st.markdown(
                        f'<div class="stmt-summary">'
                        f'<div class="stmt-row"><span>Gross Profit</span><strong>${money(gross_profit)}</strong></div>'
                        f'<div class="stmt-row"><span>EBIT (Operating Profit)</span><strong>${money(ebit)}</strong></div>'
                        f'<div class="stmt-row"><span>Net Income</span><strong>${money(net_income)}</strong></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                bs_diff = round(total_assets - (total_liabilities + market_value_equity), 2)
                if abs(bs_diff) < 0.01:
                    st.caption(
                        f"✓ Balance Sheet Balanced: Total Assets (**${money(total_assets)}**) = "
                        f"Liabilities + Equity (**${money(total_liabilities + market_value_equity)}**)."
                    )
                else:
                    st.warning(
                        f"Balance Sheet Imbalance: Total Assets (${money(total_assets)}) vs. "
                        f"Liabilities + Equity (${money(total_liabilities + market_value_equity)}) — difference of ${money(abs(bs_diff))}."
                    )
            else:
                def_wc = (pr["cash"] + pr["inventory"] + pr["accounts_receivable"]) - pr["accounts_payable"]
                def_ta = pr["cash"] + pr["inventory"] + pr["accounts_receivable"] + pr["buildings"] + pr["equipment"]
                def_tl = pr["accounts_payable"] + pr["long_term_loan"]
                def_eq = pr["common_stock"] + pr["retained_earnings"]
                def_ebit = pr["revenues"] - pr["cogs"] - pr["admin_expenses"]

                d1, d2 = st.columns(2, gap="medium")
                with d1:
                    working_capital = st.number_input("1. Working Capital ($)", value=def_wc, step=1000.0, key=f"d_wc_{preset_name}")
                    retained_earnings = st.number_input("2. Retained Earnings ($)", value=pr["retained_earnings"], step=1000.0, key=f"d_re_{preset_name}")
                    total_assets = st.number_input("3. Total Assets ($)", min_value=1.0, value=def_ta, step=1000.0, key=f"d_ta_{preset_name}")
                    ebit = st.number_input("4. EBIT — Operating Profit ($)", value=def_ebit, step=1000.0, key=f"d_ebit_{preset_name}")
                with d2:
                    market_value_equity = st.number_input("5. Market Value of Equity ($)", value=def_eq, step=1000.0, key=f"d_eq_{preset_name}")
                    sales = st.number_input("6. Sales / Revenues ($)", value=pr["revenues"], step=1000.0, key=f"d_sal_{preset_name}")
                    total_liabilities = st.number_input("7. Total Liabilities ($)", min_value=1.0, value=def_tl, step=1000.0, key=f"d_tl_{preset_name}")

        try:
            z_res = ce.calculate_altman_z(
                working_capital, retained_earnings, total_assets,
                ebit, market_value_equity, sales, total_liabilities,
            )

            z_tone = "positive" if z_res["zone"] == "Safe Zone" else ("warning" if z_res["zone"] == "Grey Zone" else "danger")
            zk1, zk2, zk3, zk4 = st.columns(4, gap="small")
            with zk1:
                render_kpi_card("Altman Z-Score", f"{z_res['z_score']:.4f}", "2-Year Horizon", tone=z_tone)
            with zk2:
                render_kpi_card("Bankruptcy Zone", z_res["zone"], "Safe > 3.0 · Grey 1.8–3.0", tone=z_tone)
            with zk3:
                render_kpi_card("Liquidity Ratio (X1)", f"{z_res['ratios'][0]['value']:.4f}", "Working Capital / Assets", tone="neutral")
            with zk4:
                render_kpi_card("Solvency Ratio (X4)", f"{z_res['ratios'][3]['value']:.4f}", "Equity / Total Liabilities", tone="neutral")

            if z_res["zone"] == "Safe Zone":
                dec_cls, icon_bg, icon_sym = "decision-safe", "#10B981", "✓"
            elif z_res["zone"] == "Grey Zone":
                dec_cls, icon_bg, icon_sym = "decision-grey", "#F59E0B", "!"
            else:
                dec_cls, icon_bg, icon_sym = "decision-distress", "#EF4444", "✕"

            st.markdown(
                f"""
                <div class="decision-card {dec_cls}">
                  <div class="decision-icon" style="background:{icon_bg};color:#FFFFFF;">{icon_sym}</div>
                  <div>
                    <div style="font-size:0.98rem;font-weight:800;margin-bottom:3px;">Bank Underwriting Decision: {z_res['bank_decision']}</div>
                    <div style="font-size:0.86rem;line-height:1.5;">{z_res['mitigation']}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                st.plotly_chart(plot_altman_z_zones(z_res["z_score"]), use_container_width=True, config=PLOTLY_CFG, key="m2_altman_zones")

            with st.container(border=True):
                st.markdown('<div class="section-eyebrow">Financial Ratios</div><div class="section-heading">Altman Z-Score Components (X1 – X5)</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame([
                    {
                        "Ratio": r["symbol"],
                        "Formula": r["name"],
                        "Measures": r["measures"],
                        "Value": f"{r['value']:.6f}",
                        "Weight": f"× {r['weight']:.2f}",
                        "Weighted": f"{r['weighted']:+.4f}",
                    }
                    for r in z_res["ratios"]
                ] + [
                    {
                        "Ratio": "TOTAL",
                        "Formula": "Z = 1.2 X1 + 1.4 X2 + 3.3 X3 + 0.6 X4 + 0.99 X5",
                        "Measures": z_res["zone"],
                        "Value": "",
                        "Weight": "",
                        "Weighted": f"{z_res['z_score']:.4f}",
                    }
                ]), use_container_width=True, hide_index=True)

            with st.container(border=True):
                st.plotly_chart(plot_altman_contributions(z_res["ratios"]), use_container_width=True, config=PLOTLY_CFG, key="m2_altman_contrib")
        except ValueError as exc:
            st.error(str(exc))

    # ----------------------------------------------------------------------- #
    # EXPECTED LOSS & 7 CREDIT RISK MITIGATION TOOLS
    # ----------------------------------------------------------------------- #
    with m_tab3:
        st.markdown(
            """
            <div class="formula-strip">
              <span>Expected Loss (EL) = Probability of Default (PD) &times; Loss Given Default (LGD) &times; Exposure at Default (EAD)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        el_c1, el_c2 = st.columns([1.05, 1.25], gap="medium")
        with el_c1:
            with st.container(border=True, key="el_left_card"):
                st.markdown('<div class="section-eyebrow">Loss Quantification</div><div class="section-heading">Portfolio Expected Loss Calculator</div>', unsafe_allow_html=True)
                el_preset = st.selectbox(
                    "Industry Loan Portfolio Preset:",
                    [
                        "Hi-Tech Portfolio (1% PD · 50% LGD · $1M)",
                        "SME Commercial (3.5% PD · 45% LGD · $250k)",
                        "Retail Unsecured (14% PD · 75% LGD · $100k)",
                    ],
                )
                if "Hi-Tech" in el_preset:
                    d_pd, d_lgd, d_ead = 1.0, 50.0, 1000000.0
                elif "SME" in el_preset:
                    d_pd, d_lgd, d_ead = 3.5, 45.0, 250000.0
                else:
                    d_pd, d_lgd, d_ead = 14.0, 75.0, 100000.0

                in_pd = st.slider("Probability of Default — PD (%)", 0.1, 50.0, d_pd, step=0.1, key=f"pd_{el_preset}")
                in_lgd = st.slider("Loss Given Default — LGD (%)", 5.0, 100.0, d_lgd, step=1.0, key=f"lgd_{el_preset}")
                in_ead = st.number_input("Exposure at Default — EAD ($)", min_value=100.0, value=d_ead, step=10000.0, key=f"ead_{el_preset}")

                el_res = ce.calculate_expected_loss(in_pd, in_lgd, in_ead)
                el_tone = "positive" if el_res["expected_loss_pct"] <= 1.0 else ("warning" if el_res["expected_loss_pct"] <= 4.0 else "danger")
                ek1, ek2 = st.columns(2, gap="small")
                with ek1:
                    render_kpi_card("Expected Loss (USD)", f"${money(el_res['expected_loss'])}", f"{el_res['expected_loss_pct']:.2f}% of EAD", tone=el_tone)
                with ek2:
                    render_kpi_card("Expected Loss (EGP)", f"{money(el_res['expected_loss'] * USD_MID_EGP)} EGP", f"CBE Rate: {USD_MID_EGP:.2f} EGP/USD", tone="neutral")

        with el_c2:
            with st.container(border=True, key="el_right_card"):
                st.markdown('<div class="section-eyebrow">Stress Testing</div><div class="section-heading">Expected Loss Sensitivity vs. PD (%)</div>', unsafe_allow_html=True)
                max_pd = max(25.0, min(50.0, float(in_pd) + 5.0))
                steps = int(round(max_pd * 2))
                pd_axis = [round(x * 0.5, 1) for x in range(1, steps + 1)]
                el_axis = [(p / 100.0) * (in_lgd / 100.0) * in_ead for p in pd_axis]
                fig_el = go.Figure()
                fig_el.add_trace(go.Scatter(
                    x=pd_axis, y=el_axis, mode="lines", fill="tozeroy",
                    line=dict(color="#0E7490", width=3), fillcolor="rgba(14, 116, 144, 0.14)",
                    name="Expected Loss ($)",
                ))
                fig_el.add_trace(go.Scatter(
                    x=[in_pd], y=[el_res["expected_loss"]], mode="markers+text",
                    marker=dict(color="#DC2626", size=11),
                    text=[f"  Current: ${money(el_res['expected_loss'])}"],
                    textposition="top left" if in_pd >= max_pd * 0.72 else "middle right",
                    name="Current Selection",
                ))
                fig_el.update_layout(
                    height=465,
                    margin=dict(l=16, r=24, t=18, b=30),
                    xaxis_title="Probability of Default (PD %)",
                    yaxis_title="Expected Loss ($)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Plus Jakarta Sans"},
                )
                st.plotly_chart(fig_el, use_container_width=True, config=PLOTLY_CFG, key="m3_el_curve")

        with st.container(border=True):
            st.markdown('<div class="section-eyebrow">Credit Risk Governance</div><div class="section-heading">Seven Tools to Mitigate Asymmetric Information (Adverse Selection &amp; Behavioral Risks)</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([
                {"Mitigation Tool": "1. Collecting Data (Egyptian I-Score)", "Implementation in This Platform": "Aggregates credit history, utilization, inquiries, and credit mix into a standardized 300–850 bureau score."},
                {"Mitigation Tool": "2. Specialization in Lending", "Implementation in This Platform": "Separates Retail Individual scoring (I-Score + ML) from Corporate Manufacturing scoring (Altman Z-Score)."},
                {"Mitigation Tool": "3. Long-Term Customer Relationships (CRM)", "Implementation in This Platform": "Tracks checking/savings balances, deposit consistency (+5 pts), and historical loan settlements."},
                {"Mitigation Tool": "4. Loan Commitments", "Implementation in This Platform": "Low-Risk cardholders (I-Score >= 700) receive a standing $2,000 Smart Overdraft commitment at the ATM."},
                {"Mitigation Tool": "5. Collateral or Guarantee", "Implementation in This Platform": "Required automatically for Grey Zone corporate borrowers (1.8 <= Z <= 3.0) to lower Loss Given Default (LGD)."},
                {"Mitigation Tool": "6. Compensating Balances", "Implementation in This Platform": "Minimum deposit reserves required as liquid collateral on higher-risk commercial facilities."},
                {"Mitigation Tool": "7. Credit Rationing", "Implementation in This Platform": "High-Risk ATM clients are capped at $2,000/day with no overdraft; Distress Zone firms (Z < 1.8) are declined."},
            ]), use_container_width=True, hide_index=True)


# =========================================================================== #
# TAB 3: BANK MANAGEMENT DASHBOARD (PRIVACY-PRESERVING + FULL-WIDTH TABLES)
# =========================================================================== #
with tab3:
    customers_admin = get_all_customers(conn)
    total_customers = len(customers_admin)
    total_balance_usd = sum(c["balance"] for c in customers_admin)
    avg_score = sum(c["credit_score"] for c in customers_admin) / max(total_customers, 1)
    avg_cat = ce.iscore_category(avg_score)
    high_risk_cnt = sum(1 for c in customers_admin if c["risk_level"] == "High")
    high_risk_pct = (high_risk_cnt / max(total_customers, 1)) * 100.0
    failed_tx_cnt = conn.execute("SELECT COUNT(*) FROM ATM_transaction WHERE tran_status = 'Failed'").fetchone()[0]

    active_debt_rows = conn.execute(
        """SELECT customer_id, COALESCE(SUM(credit_acc), 0) AS exposure
           FROM credit_history WHERE payment_status = 'Active' GROUP BY customer_id"""
    ).fetchall()
    score_map = {c["customer_id"]: c["credit_score"] for c in customers_admin}
    portfolio_ead = sum(r["exposure"] for r in active_debt_rows)
    portfolio_el = sum(
        (ce.estimate_pd_from_score(score_map.get(r["customer_id"], 600)) / 100.0) * 0.50 * r["exposure"]
        for r in active_debt_rows
    )

    # 3x2 Semantic Executive KPI Grid (Zero misleading green up-arrows)
    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        render_kpi_card("Total Customers", f"{total_customers:,}", "3 Demo + 50 Kaggle Profiles", tone="neutral")
    with m2:
        render_kpi_card("Total Bank Deposits", f"${money(total_balance_usd)}", f"{money(total_balance_usd * USD_MID_EGP / 1e6)}M EGP (@ {USD_MID_EGP:.2f} EGP/USD)", tone="neutral")
    with m3:
        render_kpi_card("Average Egyptian I-Score", f"{avg_score:.1f} / 850", avg_cat, tone=tone_for_iscore_category(avg_cat))

    m4, m5, m6 = st.columns(3, gap="medium")
    with m4:
        render_kpi_card("High-Risk Clients (< 580)", f"{high_risk_cnt} Clients", f"{high_risk_pct:.1f}% of portfolio", tone="danger" if high_risk_pct >= 30 else "warning")
    with m5:
        render_kpi_card("Failed ATM Transactions", f"{failed_tx_cnt} Declined", "Behavioral Risk Alerts", tone="warning" if failed_tx_cnt > 0 else "positive")
    with m6:
        render_kpi_card("Portfolio Expected Loss (EL)", f"${money(portfolio_el)}", f"EAD: ${money(portfolio_ead)} · LGD 50%", tone="warning")

    # 3 Balanced Charts Row (Donut legend cleanly outside the chart with generous bottom margin)
    pc1, pc2, pc3 = st.columns([1.22, 0.96, 1.12], gap="medium")
    with pc1:
        with st.container(border=True):
            cat_order = ["Defaulting", "High Risk", "Below Satisfactory", "Satisfactory", "Very Good", "Outstanding"]
            cat_counts = [sum(1 for c in customers_admin if c["iscore_category"] == cat) for cat in cat_order]
            cat_colors = ["#DC2626", "#EA580C", "#D97706", "#0284C7", "#16A34A", "#065F46"]
            fig_cat = go.Figure(go.Bar(
                x=cat_order, y=cat_counts, marker_color=cat_colors,
                text=cat_counts, textposition="outside",
            ))
            fig_cat.update_layout(
                height=320,
                margin=dict(l=14, r=14, t=44, b=48),
                title={"text": "<b>Portfolio by Official I-Score Category</b>", "font": {"size": 13.5, "color": "#0B2545"}},
                yaxis_title="Customers",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Plus Jakarta Sans", "size": 11},
            )
            st.plotly_chart(fig_cat, use_container_width=True, config=PLOTLY_CFG, key="dash_iscore_cat")

    with pc2:
        with st.container(border=True):
            r_order = ["Low", "Medium", "High"]
            r_counts = [sum(1 for c in customers_admin if c["risk_level"] == r) for r in r_order]
            fig_risk = go.Figure(go.Pie(
                labels=[f"{r} Risk" for r in r_order],
                values=r_counts,
                hole=0.56,
                domain=dict(y=[0.14, 1.0]),
                textinfo="percent",
                textfont={"size": 12, "color": "#FFFFFF"},
                marker=dict(colors=["#059669", "#D97706", "#DC2626"], line=dict(color="#FFFFFF", width=2.5)),
                sort=False,
            ))
            fig_risk.update_layout(
                height=320,
                margin=dict(l=16, r=16, t=44, b=72),
                title={"text": "<b>ATM Risk Tier Split</b>", "x": 0.5, "xanchor": "center", "font": {"size": 13.5, "color": "#0B2545"}},
                legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5, font=dict(size=11)),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"family": "Plus Jakarta Sans"},
            )
            st.plotly_chart(fig_risk, use_container_width=True, config=PLOTLY_CFG, key="dash_risk_donut")

    with pc3:
        with st.container(border=True):
            atm_vol_rows = conn.execute(
                """SELECT m.ATM_location, COUNT(t.tran_id) AS cnt, COALESCE(SUM(t.amount), 0) AS vol
                   FROM ATM m LEFT JOIN ATM_transaction t ON t.ATM_ID = m.ATM_ID
                   GROUP BY m.ATM_ID, m.ATM_location ORDER BY m.ATM_ID"""
            ).fetchall()
            fig_atm = go.Figure(go.Bar(
                x=[short_atm_name(r["ATM_location"]) for r in atm_vol_rows],
                y=[r["cnt"] for r in atm_vol_rows],
                marker_color="#0B2545",
                text=[f"{r['cnt']} txns" for r in atm_vol_rows],
                textposition="outside",
            ))
            fig_atm.update_layout(
                height=320,
                margin=dict(l=14, r=14, t=44, b=48),
                title={"text": "<b>ATM Transaction Volume by Branch</b>", "font": {"size": 13.5, "color": "#0B2545"}},
                yaxis_title="Transactions",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"family": "Plus Jakarta Sans", "size": 11},
            )
            st.plotly_chart(fig_atm, use_container_width=True, config=PLOTLY_CFG, key="dash_atm_vol")

    # Admin Operations Card (Masked Card Numbers Only — Zero Plaintext PINs)
    with st.container(border=True):
        st.markdown('<div class="section-eyebrow">Administrative Controls</div><div class="section-heading">Card Security, Manual I-Score Recalculation &amp; ATM Fleet</div>', unsafe_allow_html=True)
        adm_r1a, adm_r1b = st.columns([1.8, 1.2], gap="large")

        with adm_r1a:
            cust_labels = [
                f"#{c['customer_id']} {c['customer_name']} · ••••{c['card_last4']} ({c['card_status']}) · {c['credit_score']}"
                for c in customers_admin
            ]
            sel_idx = st.selectbox("Target Customer / ATM Card:", range(len(cust_labels)), format_func=lambda i: cust_labels[i])
            target_cust = customers_admin[sel_idx]

            btn_c1, btn_c2, btn_c3 = st.columns(3, gap="small")
            new_status = "Blocked" if target_cust["card_status"] == "Active" else "Active"
            lbl = f"Block Card (••••{target_cust['card_last4']})" if new_status == "Blocked" else f"Unblock Card (••••{target_cust['card_last4']})"
            with btn_c1:
                if st.button(lbl, use_container_width=True):
                    with conn:
                        conn.execute("UPDATE ATM_card SET card_status = ? WHERE card_id = ?", (new_status, target_cust["card_id"]))
                        log_audit(
                            conn,
                            actor="Bank Admin",
                            action="CARD_BLOCKED" if new_status == "Blocked" else "CARD_UNBLOCKED",
                            target=target_cust["masked_card"],
                            details=f"Customer #{target_cust['customer_id']} ({target_cust['customer_name']}) card status set to {new_status}.",
                        )
                    svc._failed_pin_attempts.pop(target_cust["card_num"], None)
                    st.success(f"Card `{target_cust['masked_card']}` set to **{new_status}**.")
                    st.rerun()
            with btn_c2:
                if st.button("Recalculate Client", use_container_width=True, type="primary"):
                    with conn:
                        res = ce.update_credit_score(conn, target_cust["customer_id"])
                        log_audit(
                            conn,
                            actor="Bank Admin",
                            action="SCORE_RECALCULATE",
                            target=f"Customer #{target_cust['customer_id']} ({target_cust['customer_name']})",
                            details=f"Recalculated I-Score to {res['score']} ({res['iscore_category']}, {res['risk_level']} Risk).",
                        )
                    st.success(f"Updated **{target_cust['customer_name']}**: `{res['score']}` ({res['iscore_category']}).")
                    st.rerun()
            with btn_c3:
                if st.button(f"Recalculate All ({total_customers})", use_container_width=True):
                    with conn:
                        results = ce.recalculate_all(conn)
                        log_audit(
                            conn,
                            actor="Bank Admin",
                            action="SCORE_RECALCULATE_ALL",
                            target=f"All {len(results)} Customers",
                            details="Full portfolio Egyptian I-Score recalculation completed.",
                        )
                    st.success(f"Recalculated all {len(results)} customer I-Scores.")
                    st.rerun()

        with adm_r1b:
            atm_list_adm = [dict(r) for r in svc.list_atms()]
            atm_sel_lbls = [f"ATM #{a['ATM_ID']} · {short_atm_name(a['ATM_location'])} ({a['ATM_status']})" for a in atm_list_adm]
            sel_atm_i = st.selectbox("ATM Fleet Control:", range(len(atm_sel_lbls)), format_func=lambda i: atm_sel_lbls[i])
            target_atm = atm_list_adm[sel_atm_i]
            next_atm_status = "Maintenance" if target_atm["ATM_status"] == "Online" else "Online"
            if st.button(f"Switch ATM #{target_atm['ATM_ID']} → {next_atm_status}", use_container_width=True):
                with conn:
                    conn.execute("UPDATE ATM SET ATM_status = ? WHERE ATM_ID = ?", (next_atm_status, target_atm["ATM_ID"]))
                    log_audit(
                        conn,
                        actor="Bank Admin",
                        action="ATM_STATUS_CHANGE",
                        target=f"ATM #{target_atm['ATM_ID']} ({short_atm_name(target_atm['ATM_location'])})",
                        details=f"Terminal status changed to {next_atm_status}.",
                    )
                st.success(f"ATM #{target_atm['ATM_ID']} updated to **{next_atm_status}**.")
                st.rerun()

        if "last_onboarded" not in st.session_state:
            st.session_state.last_onboarded = None
        if st.session_state.last_onboarded:
            ob = st.session_state.last_onboarded
            st.success(
                f"Onboarded **{ob['customer_name']}** (`{ob['acc_number']}`) · "
                f"Issued Card: `{ob['card_num']}` (Expires `{ob['expiry_date']}`) · "
                f"Initial I-Score: **{ob['credit_score']}** ({ob['risk_level']} Risk). "
                "Record this card number now — the Customer Directory masks it automatically."
            )
            st.session_state.last_onboarded = None

        with st.expander("Onboard New Customer, Open Account & Issue ATM Card (DFD 1.0 & 2.0)", expanded=False):
            with st.form("admin_onboard_form", border=False):
                ob1, ob2, ob3 = st.columns(3, gap="medium")
                with ob1:
                    ob_fn = st.text_input("First Name", placeholder="Omar")
                    ob_ln = st.text_input("Last Name", placeholder="Hassan")
                    ob_ssn = st.text_input("National ID / SSN (Unique)", placeholder="901-22-4411")
                with ob2:
                    ob_zone = st.text_input("Residential Zone", value="Cairo Central")
                    ob_phone = st.text_input("Phone", value="+20-100-555-0199")
                    ob_email = st.text_input("Email (Optional)", placeholder="omar.hassan@example.com")
                with ob3:
                    ob_type = st.selectbox("Account Type", ["Checking", "Savings"])
                    ob_bal = st.number_input("Opening Deposit ($)", min_value=0.0, max_value=100000.0, value=1500.0, step=100.0)
                    ob_pin = st.text_input("Initial 4-Digit PIN", type="password", max_chars=4, placeholder="••••")
                if st.form_submit_button("Create Customer, Account & Issue Card", type="primary"):
                    try:
                        created = svc.onboard_customer(
                            first_name=ob_fn,
                            last_name=ob_ln,
                            ssn=ob_ssn,
                            zone=ob_zone,
                            phone=ob_phone,
                            email=ob_email,
                            acc_type=ob_type,
                            initial_balance=ob_bal,
                            pin=ob_pin,
                        )
                        st.session_state.last_onboarded = created
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

    # Full-Width Sub-Tabs for Customer Directory, ATM Audit Trail & Security Audit Log
    with st.container(border=True):
        dir_tab, audit_tab, sec_tab = st.tabs([
            f"Customer Directory ({total_customers} Profiles)",
            "ATM Audit Trail (Recent Logs)",
            "Security & Admin Audit Log",
        ])

        with dir_tab:
            st.markdown(
                '<div class="section-eyebrow">Privacy-Compliant Registry</div>'
                '<div class="section-heading">Master Customer &amp; Egyptian I-Score Directory</div>'
                '<div class="section-desc">Card numbers are masked and PIN hashes are never exposed in management views.</div>',
                unsafe_allow_html=True,
            )
            f1, f2 = st.columns([1.4, 1.2], gap="medium")
            with f1:
                search_q = st.text_input("Search Customer Name, Last 4 Digits, or Account:", placeholder="Alice, 9010, ACC-100001...")
            with f2:
                risk_filter = st.multiselect("Filter by Risk Tier:", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])

            filtered = [
                c for c in customers_admin
                if c["risk_level"] in risk_filter
                and (
                    not search_q
                    or search_q.lower() in c["customer_name"].lower()
                    or search_q in c["card_last4"]
                    or search_q.lower() in c["acc_number"].lower()
                )
            ]
            st.dataframe(pd.DataFrame([
                {
                    "ID": c["customer_id"],
                    "Customer": c["customer_name"],
                    "Account": f"{c['acc_number']} ({c['acc_type']})",
                    "Balance ($)": f"${money(c['balance'])}",
                    "Masked Card": c["masked_card"],
                    "Card Status": c["card_status"],
                    "I-Score": c["credit_score"],
                    "I-Score Category": c["iscore_category"],
                    "Risk Tier": c["risk_level"],
                    "Daily Limit": f"${money(c['daily_limit'])}",
                }
                for c in filtered
            ]), use_container_width=True, hide_index=True, height=390)

        with audit_tab:
            st.markdown(
                '<div class="section-eyebrow">Transaction Monitoring</div>'
                '<div class="section-heading">Live ATM Transaction Audit Trail</div>',
                unsafe_allow_html=True,
            )
            tf1, tf2 = st.columns([1, 1.6], gap="medium")
            with tf1:
                st_filter = st.multiselect("Transaction Status:", ["Success", "Failed"], default=["Success", "Failed"])
            with tf2:
                tp_filter = st.multiselect("Transaction Type:", ["Withdrawal", "Deposit", "Repayment", "Balance Inquiry"], default=["Withdrawal", "Deposit", "Repayment", "Balance Inquiry"])

            tx_logs = conn.execute(
                """SELECT t.tran_id, t.tran_date, cu.F_name || ' ' || cu.L_name AS customer_name,
                          c.card_num, t.tran_type, t.amount, t.tran_status, m.ATM_location
                   FROM ATM_transaction t
                   JOIN ATM_card c ON c.card_id = t.card_id
                   JOIN account a ON a.acc_id = c.acc_id
                   JOIN customer cu ON cu.ID = a.customer_id
                   JOIN ATM m ON m.ATM_ID = t.ATM_ID
                   ORDER BY t.tran_date DESC, t.tran_id DESC LIMIT 100"""
            ).fetchall()
            filt_tx = [dict(r) for r in tx_logs if r["tran_status"] in st_filter and r["tran_type"] in tp_filter]
            st.dataframe(pd.DataFrame([
                {
                    "Tx ID": r["tran_id"],
                    "Timestamp": r["tran_date"],
                    "Customer": r["customer_name"],
                    "Masked Card": mask_card(r["card_num"]),
                    "Type": r["tran_type"],
                    "Amount ($)": f"${money(r['amount'])}",
                    "Status": r["tran_status"],
                    "ATM Terminal": r["ATM_location"],
                }
                for r in filt_tx
            ]), use_container_width=True, hide_index=True, height=390)

        with sec_tab:
            st.markdown(
                '<div class="section-eyebrow">Regulatory &amp; Compliance Trail</div>'
                '<div class="section-heading">Security &amp; Administrative Audit Log (Who, What, When)</div>'
                '<div class="section-desc">Tracks onboarding, card blocks/unblocks, PIN updates, manual score recalculations, and ATM fleet status changes (CBE Law 194/2020 &amp; AML Law 80/2002).</div>',
                unsafe_allow_html=True,
            )
            audit_rows = [dict(r) for r in svc.list_audit_logs(limit=100)]
            if audit_rows:
                st.dataframe(pd.DataFrame([
                    {
                        "Audit ID": r["audit_id"],
                        "Timestamp": r["created_at"],
                        "Actor": r["actor"],
                        "Action": r["action"],
                        "Target": r["target"],
                        "Details": r["details"],
                    }
                    for r in audit_rows
                ]), use_container_width=True, hide_index=True, height=360)
            else:
                st.info("No administrative or security events recorded yet. Card changes, onboarding, PIN updates, and recalculations appear here automatically.")


# =========================================================================== #
# TAB 4: LIVE TWO-WAY ATM ↔ I-SCORE SIMULATOR
# =========================================================================== #
with tab4:
    sim_customers = get_all_customers(conn)
    sim_atms = [dict(r) for r in svc.list_atms()]
    if "sim_report" not in st.session_state:
        st.session_state.sim_report = None

    with st.container(border=True):
        st.markdown(
            '<div class="section-eyebrow">System Architecture Demo</div>'
            '<div class="section-heading">Two-Way Closed-Loop Simulator: ATM Operations &harr; Egyptian I-Score</div>'
            '<div class="section-desc">Select any customer and ATM terminal, execute one of the 5 banking scenarios, and inspect real-time BEFORE vs. AFTER deltas and newly inserted SQLite rows.</div>',
            unsafe_allow_html=True,
        )

        sc1, sc2 = st.columns([1.35, 1], gap="medium")
        with sc1:
            sim_c_lbls = [
                f"#{c['customer_id']} {c['customer_name']} · {c['credit_score']} · ${c['balance']:,.0f}"
                for c in sim_customers
            ]
            s_c_idx = st.selectbox("1. Select Customer:", range(len(sim_c_lbls)), format_func=lambda i: sim_c_lbls[i])
            sim_cust = sim_customers[s_c_idx]
        with sc2:
            sim_a_lbls = [f"ATM #{a['ATM_ID']} · {short_atm_name(a['ATM_location'])} ({a['ATM_status']})" for a in sim_atms]
            def_atm = next((i for i, a in enumerate(sim_atms) if a["ATM_status"] == "Online"), 0)
            s_a_idx = st.selectbox("2. Select ATM Terminal:", range(len(sim_a_lbls)), index=def_atm, format_func=lambda i: sim_a_lbls[i])
            sim_atm = sim_atms[s_a_idx]

        sim_session = build_session_for_customer(conn, sim_cust["customer_id"], sim_atm["ATM_ID"])
        sim_info_before = svc.withdrawal_info(sim_session)

        def capture_snapshot(cid, acc_id):
            bal = float(conn.execute("SELECT balance FROM account WHERE acc_id = ?", (acc_id,)).fetchone()["balance"])
            asse = ce.get_latest_assessment(conn, cid)
            info = svc.withdrawal_info(build_session_for_customer(conn, cid, sim_atm["ATM_ID"]))
            score = int(asse["credit_score"]) if asse and asse["credit_score"] is not None else 600
            return {
                "balance": bal,
                "credit_score": score,
                "iscore_category": ce.iscore_category(score),
                "risk_level": asse["risk_level"] if asse else ce.risk_level_for(score),
                "daily_limit": float(info["daily_limit"]),
                "remaining_today": float(info["remaining_today"]),
                "overdraft_available": float(info["overdraft_available"]),
                "overdraft_in_use": float(info["overdraft_in_use"]),
            }

        def run_scenario(title, action_fn):
            before = capture_snapshot(sim_cust["customer_id"], sim_cust["acc_id"])
            tx_res = action_fn()
            after = capture_snapshot(sim_cust["customer_id"], sim_cust["acc_id"])
            new_tx = conn.execute(
                """SELECT t.tran_id, t.tran_date, t.tran_type, t.amount, t.tran_status, m.ATM_location
                   FROM ATM_transaction t
                   JOIN ATM m ON m.ATM_ID = t.ATM_ID
                   WHERE t.card_id = ? ORDER BY t.tran_id DESC LIMIT 1""",
                (sim_cust["card_id"],),
            ).fetchone()
            new_asse = ce.get_latest_assessment(conn, sim_cust["customer_id"])
            credits = conn.execute(
                "SELECT history_id, credit_type, credit_acc, payment_status FROM credit_history WHERE customer_id = ? ORDER BY history_id DESC LIMIT 6",
                (sim_cust["customer_id"],),
            ).fetchall()
            st.session_state.sim_report = {
                "customer_name": sim_cust["customer_name"],
                "scenario": title,
                "tx_result": tx_res,
                "before": before,
                "after": after,
                "new_tx": dict(new_tx) if new_tx else None,
                "new_asse": dict(new_asse) if new_asse else None,
                "credits": [dict(r) for r in credits],
            }
            st.rerun()

        st.markdown("**3. Trigger Live Banking Scenario:**")
        sb_row1 = st.columns(3, gap="medium")
        sb_row2 = st.columns(2, gap="medium")

        with sb_row1[0]:
            norm_amt = min(200.0, max(50.0, round(sim_info_before["balance"] * 0.1, 2)))
            if st.button(f"Normal Withdrawal (${money(norm_amt)})", use_container_width=True):
                run_scenario(f"Normal Withdrawal (${money(norm_amt)})", lambda: svc.withdraw(sim_session, norm_amt))

        with sb_row1[1]:
            if sim_info_before["overdraft_eligible"] and sim_info_before["balance"] < sim_info_before["remaining_today"]:
                od_amt = min(round(sim_info_before["balance"] + 500.0, 2), round(sim_info_before["remaining_today"], 2))
            else:
                od_amt = round(sim_info_before["balance"] + 500.0, 2)
            if st.button(f"Trigger Smart Overdraft (${money(od_amt)})", use_container_width=True):
                run_scenario(f"Trigger Smart Overdraft (${money(od_amt)})", lambda: svc.withdraw(sim_session, od_amt))

        with sb_row1[2]:
            fail_amt = round(sim_info_before["daily_limit"] + 1000.0, 2)
            if st.button(f"Simulate Failed Txn (${money(fail_amt)})", use_container_width=True):
                run_scenario(f"Simulate Failed Withdrawal (${money(fail_amt)})", lambda: svc.withdraw(sim_session, fail_amt))

        with sb_row2[0]:
            if st.button("Deposit Cash ($1,000.00 · +5 pts tier)", use_container_width=True):
                run_scenario("Deposit Cash ($1,000.00)", lambda: svc.deposit(sim_session, 1000.0))

        with sb_row2[1]:
            if st.button("Repay Active Credit / Loan in Full (Boost I-Score)", use_container_width=True, type="primary"):
                def _repay():
                    active = [dict(r) for r in svc.get_active_credits(sim_session)]
                    if not active:
                        with conn:
                            cur = conn.execute(
                                "INSERT INTO credit_history (customer_id, credit_type, credit_acc, payment_status) VALUES (?, 'Overdraft', 300.0, 'Active')",
                                (sim_cust["customer_id"],),
                            )
                            hid = cur.lastrowid
                            ce.update_credit_score(conn, sim_cust["customer_id"])
                    else:
                        hid = active[0]["history_id"]
                    rec = conn.execute("SELECT * FROM credit_history WHERE history_id = ?", (hid,)).fetchone()
                    bal_now = conn.execute("SELECT balance FROM account WHERE acc_id = ?", (sim_cust["acc_id"],)).fetchone()["balance"]
                    if bal_now < rec["credit_acc"]:
                        svc.deposit(sim_session, round(rec["credit_acc"] - bal_now + 200.0, 2))
                    return svc.repay_credit(sim_session, hid, None)
                run_scenario("Repay Active Credit / Loan in Full", _repay)

    rep = st.session_state.sim_report
    if rep is None:
        st.info("Select a customer and click any of the 5 scenario buttons above to observe the real-time BEFORE vs. AFTER impact.")
    else:
        bef, aft = rep["before"], rep["after"]
        show_tx_feedback(rep["tx_result"])

        sb_l, sb_r = st.columns(2, gap="medium")
        with sb_l:
            with st.container(border=True):
                st.markdown('<div class="section-eyebrow">Snapshot 1</div><div class="section-heading">BEFORE Transaction</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame([
                    {"Metric": "Account Balance", "Value": f"${money(bef['balance'])} ({money(bef['balance'] * USD_MID_EGP)} EGP)"},
                    {"Metric": "Egyptian I-Score", "Value": f"{bef['credit_score']}"},
                    {"Metric": "I-Score Category", "Value": bef["iscore_category"]},
                    {"Metric": "ATM Risk Tier", "Value": bef["risk_level"]},
                    {"Metric": "Dynamic Daily Limit", "Value": f"${money(bef['daily_limit'])}"},
                    {"Metric": "Smart Overdraft Available", "Value": f"${money(bef['overdraft_available'])} (In use: ${money(bef['overdraft_in_use'])})"},
                ]), use_container_width=True, hide_index=True)

        with sb_r:
            with st.container(border=True):
                st.markdown('<div class="section-eyebrow">Snapshot 2</div><div class="section-heading">AFTER Transaction (Live DB)</div>', unsafe_allow_html=True)
                st.dataframe(pd.DataFrame([
                    {"Metric": "Account Balance", "Value": f"${money(aft['balance'])} ({money(aft['balance'] * USD_MID_EGP)} EGP)", "Delta": f"{aft['balance']-bef['balance']:+,.2f} USD"},
                    {"Metric": "Egyptian I-Score", "Value": f"{aft['credit_score']}", "Delta": f"{aft['credit_score']-bef['credit_score']:+d} pts"},
                    {"Metric": "I-Score Category", "Value": aft["iscore_category"], "Delta": "Unchanged" if aft["iscore_category"] == bef["iscore_category"] else f"{bef['iscore_category']} → {aft['iscore_category']}"},
                    {"Metric": "ATM Risk Tier", "Value": aft["risk_level"], "Delta": "Unchanged" if aft["risk_level"] == bef["risk_level"] else f"{bef['risk_level']} → {aft['risk_level']}"},
                    {"Metric": "Dynamic Daily Limit", "Value": f"${money(aft['daily_limit'])}", "Delta": f"{aft['daily_limit']-bef['daily_limit']:+,.2f}"},
                    {"Metric": "Smart Overdraft Available", "Value": f"${money(aft['overdraft_available'])} (In use: ${money(aft['overdraft_in_use'])})", "Delta": f"In use: {aft['overdraft_in_use']-bef['overdraft_in_use']:+,.2f}"},
                ]), use_container_width=True, hide_index=True)

        # Full-Width Tabbed SQLite Audit Records (Zero horizontal clipping at 1440px / 860px)
        with st.container(border=True):
            st.markdown('<div class="section-eyebrow">Live SQLite Database Audit</div><div class="section-heading">Newly Inserted &amp; Updated Database Records</div>', unsafe_allow_html=True)
            sql_t1, sql_t2, sql_t3 = st.tabs([
                "New ATM_transaction",
                "New credit_assessment",
                "Latest credit_history",
            ])
            with sql_t1:
                if rep["new_tx"]:
                    tx = rep["new_tx"]
                    st.dataframe(pd.DataFrame([{
                        "Transaction ID": tx["tran_id"],
                        "Timestamp": tx["tran_date"],
                        "Type": tx["tran_type"],
                        "Amount ($)": f"${money(tx['amount'])}",
                        "Status": tx["tran_status"],
                        "ATM Terminal": tx["ATM_location"],
                    }]), use_container_width=True, hide_index=True)
            with sql_t2:
                if rep["new_asse"]:
                    a = rep["new_asse"]
                    st.dataframe(pd.DataFrame([{
                        "Assessment ID": a["asse_id"],
                        "Customer ID": a["customer_id"],
                        "Egyptian I-Score": a["credit_score"],
                        "I-Score Category": ce.iscore_category(a["credit_score"]),
                        "ATM Risk Tier": a["risk_level"],
                        "Assessed At": a["asse_date"],
                    }]), use_container_width=True, hide_index=True)
            with sql_t3:
                if rep["credits"]:
                    st.dataframe(pd.DataFrame([
                        {
                            "Record ID": r["history_id"],
                            "Credit Type": r["credit_type"],
                            "Amount ($)": f"${money(r['credit_acc'])}",
                            "Payment Status": r["payment_status"],
                        }
                        for r in rep["credits"]
                    ]), use_container_width=True, hide_index=True)

# Executive Footer
st.markdown(
    f"""
    <div class="bank-footer">
      <span><strong>National Digital Banking &amp; Credit Risk Platform</strong> &bull; Integrated SQLite Core &amp; Dual Credit Risk Engine</span>
      <span>Egyptian Credit Bureau I-Score (300–850) &bull; Altman Z-Score &bull; Expected Loss (PD &times; LGD &times; EAD) &bull; CBE FX ({FX_UPDATED_DATE}): 1 USD = {USD_MID_EGP:.2f} EGP</span>
    </div>
    """,
    unsafe_allow_html=True,
)
