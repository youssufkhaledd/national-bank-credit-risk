"""
credit_engine.py
----------------
Dual Credit Scoring & Credit Risk Engine implementing both standard credit
assessment methodologies alongside AI/ML validation:

1. INDIVIDUAL / RETAIL CREDIT SCORING — Egyptian Credit Bureau "I-Score" (300–850)
   Five official weighted pillars mapped onto 300–850 (base 300 + 550 weighted pts):
     * A. Payment History          (35% -> max 192.5 pts)
     * B. Credit Utilization       (30% -> max 165.0 pts)
     * C. Length of Credit History (15% -> max  82.5 pts)
     * D. Credit Mix               (10% -> max  55.0 pts)
     * E. New Credit Applications  (10% -> max  55.0 pts)
   Plus Live ATM Behavioral Adjustments (Behavioral Risk Monitoring):
     * Successful ATM Deposit      : +5 pts each
     * Failed ATM Transaction      : -10 pts each

   Official 6 I-Score Categories:
     751–850 : Outstanding         (ATM Risk Tier: Low)
     701–750 : Very Good           (ATM Risk Tier: Low)
     626–700 : Satisfactory        (ATM Risk Tier: Medium)
     521–625 : Below Satisfactory  (ATM Risk Tier: Medium if >= 580 else High)
     400–520 : High Risk           (ATM Risk Tier: High)
     300–399 : Defaulting          (ATM Risk Tier: High)

2. CORPORATE CREDIT RISK — Altman Z-Score Model (2-Year Bankruptcy Prediction)
     Z = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 0.99*X5
     * Z > 3.0       : Safe Zone     (Bank Acceptance)
     * 1.8 <= Z <= 3 : Grey Zone     (Caution / Collateral & Compensating Balances)
     * Z < 1.8       : Distress Zone (High Bankruptcy Risk / Credit Rationing)

3. CREDIT RISK EXPECTED LOSS MODEL
     Expected Loss (EL) = Probability of Default (PD) x Loss Given Default (LGD) x Exposure at Default (EAD)

Also preserves AI/ML classifier predictions (models/credit_model.joblib) as an
independent validation benchmark alongside the I-Score calculation.
"""

from datetime import datetime

from db_setup import DATETIME_FMT, get_connection

MIN_SCORE = 300
MAX_SCORE = 850
SCORE_SPAN = MAX_SCORE - MIN_SCORE  # 550 points above the 300 floor
BASE_SCORE = 600

# Credit history record weights (used in Payment History pillar & display)
HISTORY_WEIGHTS = {"Paid": 25, "Active": -15, "Late": -40, "Default": -80}
DEPOSIT_BONUS = 5
FAILED_TXN_PENALTY = -10
MAX_DEPOSIT_BONUS_TOTAL = 80
LOW_BALANCE_THRESHOLD = 500.0
LOW_BALANCE_PENALTY = -5


def deposit_points_for_amount(amount):
    """Tiered I-Score bonus based on deposit size (prevents +5 pts for tiny $1 deposits)."""
    amt = float(amount or 0.0)
    if amt < 100.0:
        return 0
    if amt < 500.0:
        return 2
    if amt < 2000.0:
        return 5
    return 8


def withdrawal_penalty_for_amount(amount):
    """Liquidity outflow adjustment for heavy single cash withdrawals (routine <$1,000 is neutral)."""
    amt = float(amount or 0.0)
    if amt >= 2500.0:
        return -5
    if amt >= 1000.0:
        return -2
    return 0

# ML class -> baseline anchor
ML_ANCHORS = {"Poor": 500, "Standard": 600, "Good": 700}

# ATM Risk Tier cutoffs
LOW_RISK_MIN = 700
MEDIUM_RISK_MIN = 580

# Official Egyptian Credit Bureau "I-Score" 5-Factor Weights
ISCORE_WEIGHTS = {
    "payment_history": 0.35,        # 35% -> 192.5 pts max
    "credit_utilization": 0.30,     # 30% -> 165.0 pts max
    "credit_history_length": 0.15,  # 15% ->  82.5 pts max
    "credit_mix": 0.10,             # 10% ->  55.0 pts max
    "new_credit_inquiries": 0.10,   # 10% ->  55.0 pts max
}

# Official Egyptian Credit Bureau "I-Score" 6 Categories
ISCORE_CATEGORIES = [
    (751, 850, "Outstanding"),
    (701, 750, "Very Good"),
    (626, 700, "Satisfactory"),
    (521, 625, "Below Satisfactory"),
    (400, 520, "High Risk"),
    (300, 399, "Defaulting"),
]

# Credit Score -> ATM privileges
DAILY_WITHDRAWAL_LIMITS = {"Low": 10000.00, "Medium": 5000.00, "High": 2000.00}
OVERDRAFT_LIMIT = 2000.00
OVERDRAFT_ELIGIBLE_RISK = {"Low"}

# Corporate Altman Z-Score Presets (including the exact lecture case)
ALTMAN_PRESETS = {
    "Arabic Manufacturing Ltd. (Lecture Case — Safe Zone)": {
        "cash": 20000.0,
        "inventory": 35000.0,
        "accounts_receivable": 15000.0,
        "buildings": 40000.0,
        "equipment": 55000.0,
        "accounts_payable": 20000.0,
        "long_term_loan": 35000.0,
        "common_stock": 95000.0,
        "retained_earnings": 15000.0,
        "revenues": 180000.0,
        "cogs": 135000.0,
        "admin_expenses": 12000.0,
        "loan_interest": 3500.0,
        "taxes": 9500.0,
    },
    "Nile Logistics & Transport Co. (Grey Zone Case)": {
        "cash": 14000.0,
        "inventory": 18000.0,
        "accounts_receivable": 22000.0,
        "buildings": 68000.0,
        "equipment": 78000.0,
        "accounts_payable": 32000.0,
        "long_term_loan": 68000.0,
        "common_stock": 88000.0,
        "retained_earnings": 12000.0,
        "revenues": 175000.0,
        "cogs": 138000.0,
        "admin_expenses": 17000.0,
        "loan_interest": 6500.0,
        "taxes": 4000.0,
    },
    "Delta Textiles Corp. (Distress Zone Case)": {
        "cash": 6000.0,
        "inventory": 12000.0,
        "accounts_receivable": 10000.0,
        "buildings": 72000.0,
        "equipment": 100000.0,
        "accounts_payable": 48000.0,
        "long_term_loan": 112000.0,
        "common_stock": 45000.0,
        "retained_earnings": -5000.0,
        "revenues": 110000.0,
        "cogs": 94000.0,
        "admin_expenses": 12000.0,
        "loan_interest": 11000.0,
        "taxes": 0.0,
    },
}


# --------------------------------------------------------------------------- #
# Classifications & Risk Tiers
# --------------------------------------------------------------------------- #
def risk_level_for(score):
    """Map 300–850 score to ATM Risk Tier (Low / Medium / High)."""
    if score >= LOW_RISK_MIN:
        return "Low"
    if score >= MEDIUM_RISK_MIN:
        return "Medium"
    return "High"


def iscore_category(score):
    """Map 300–850 score to the official Egyptian Credit Bureau I-Score Category."""
    s = max(MIN_SCORE, min(MAX_SCORE, int(round(score))))
    for lo, hi, label in ISCORE_CATEGORIES:
        if lo <= s <= hi:
            return label
    return "Defaulting"


def estimate_pd_from_score(score):
    """Illustrative annualized Probability of Default (PD %) implied by I-Score."""
    s = max(MIN_SCORE, min(MAX_SCORE, float(score)))
    if s >= 751:
        return 0.5
    if s >= 701:
        return 1.2
    if s >= 626:
        return 3.0
    if s >= 521:
        return 7.5
    if s >= 400:
        return 16.0
    return 32.0


# --------------------------------------------------------------------------- #
# Method 1: Individual Credit Scoring — Egyptian Credit Bureau "I-Score"
# --------------------------------------------------------------------------- #
def compute_iscore_from_inputs(
    paid_count=0,
    active_count=0,
    late_count=0,
    default_count=0,
    num_delayed_payments=0,
    delay_days=0,
    credit_utilization_pct=25.0,
    credit_history_months=120.0,
    credit_mix="Standard",
    distinct_credit_types=2,
    num_inquiries=2,
    atm_deposits=0,
    atm_failed=0,
    active_overdraft_amount=0.0,
    deposit_points_override=None,
    heavy_withdrawal_count=0,
    heavy_withdrawal_points=0,
    low_balance_penalty=0,
):
    """
    Pure I-Score 5-pillar calculation (works both for DB customers and custom
    interactive what-if scenarios in the web calculator).

    Returns a detailed dictionary with each of the 5 official I-Score factors,
    their normalized 0–100% performance, exact point contributions, ATM
    behavioral adjustment, final 300–850 score, I-Score category, and ATM risk tier.
    """
    # A. Payment History (35% -> max 192.5 pts)
    # Combines credit bureau delinquency profile + live credit_history records
    delay_penalty = min(85.0, max(0.0, float(num_delayed_payments)) * 2.8 + max(0.0, float(delay_days)) * 1.1)
    record_delta = (
        paid_count * 14.0
        - active_count * 15.0
        - late_count * 38.0
        - default_count * 72.0
    )
    pay_raw_pts = 132.0 - delay_penalty + record_delta
    pay_max = SCORE_SPAN * ISCORE_WEIGHTS["payment_history"]  # 192.5
    pay_pts = max(0.0, min(pay_max, pay_raw_pts))
    pay_ratio = pay_pts / pay_max

    # B. Credit Utilization (30% -> max 165.0 pts)
    # Keeping utilization below 30% is optimal; active overdraft adds pressure
    eff_util = max(0.0, min(100.0, float(credit_utilization_pct) + (float(active_overdraft_amount) / OVERDRAFT_LIMIT) * 18.0))
    if eff_util <= 20.0:
        util_ratio = 1.0
    elif eff_util <= 30.0:
        util_ratio = 1.0 - ((eff_util - 20.0) / 10.0) * 0.14  # 1.00 -> 0.86
    else:
        util_ratio = max(0.10, 0.86 - ((eff_util - 30.0) / 70.0) * 0.76)
    util_max = SCORE_SPAN * ISCORE_WEIGHTS["credit_utilization"]  # 165.0
    util_pts = util_ratio * util_max

    # C. Length of Credit History (15% -> max 82.5 pts)
    # 20+ years (240 months) reaches 100%
    months = max(0.0, float(credit_history_months))
    age_ratio = min(1.0, months / 240.0)
    age_max = SCORE_SPAN * ISCORE_WEIGHTS["credit_history_length"]  # 82.5
    age_pts = age_ratio * age_max

    # D. Credit Mix (10% -> max 55.0 pts)
    mix_map = {"Good": 0.90, "Standard": 0.58, "Bad": 0.20}
    mix_base = mix_map.get(str(credit_mix), 0.55)
    diversity_bonus = min(0.10, max(0, int(distinct_credit_types) - 1) * 0.04)
    mix_ratio = min(1.0, mix_base + diversity_bonus)
    mix_max = SCORE_SPAN * ISCORE_WEIGHTS["credit_mix"]  # 55.0
    mix_pts = mix_ratio * mix_max

    # E. New Credit Applications / Hard Inquiries (10% -> max 55.0 pts)
    inq = max(0.0, float(num_inquiries))
    if inq <= 1:
        inq_ratio = 1.0
    else:
        inq_ratio = max(0.05, 1.0 - (inq - 1.0) * 0.085)
    inq_max = SCORE_SPAN * ISCORE_WEIGHTS["new_credit_inquiries"]  # 55.0
    inq_pts = inq_ratio * inq_max

    iscore_5factor = MIN_SCORE + pay_pts + util_pts + age_pts + mix_pts + inq_pts

    # Live ATM Behavioral Risk Adjustment:
    #   - Tiered Deposits (<$100: +0, $100-$499: +2, $500-$1,999: +5, $2,000+: +8; capped at +80)
    #   - Heavy Cash Withdrawals ($1,000-$2,499: -2, $2,500+: -5) & Low-Balance (<$500: -5)
    #   - Failed ATM Transactions (-10 each)
    if deposit_points_override is not None:
        deposit_points = min(MAX_DEPOSIT_BONUS_TOTAL, int(deposit_points_override))
    else:
        deposit_points = min(MAX_DEPOSIT_BONUS_TOTAL, int(atm_deposits) * DEPOSIT_BONUS)
    heavy_wd_pts = int(heavy_withdrawal_points)
    low_bal_pts = int(low_balance_penalty)
    failed_points = int(atm_failed) * FAILED_TXN_PENALTY
    behavioral_points = deposit_points + heavy_wd_pts + low_bal_pts + failed_points

    raw_score = round(iscore_5factor + behavioral_points)
    final_score = max(MIN_SCORE, min(MAX_SCORE, int(raw_score)))

    pillars = [
        {
            "key": "payment_history",
            "label": "A. Payment History",
            "weight_pct": 35,
            "score_pct": round(pay_ratio * 100, 1),
            "points": round(pay_pts, 1),
            "max_points": round(pay_max, 1),
            "detail": f"Paid: {paid_count}, Active: {active_count}, Late: {late_count}, Default: {default_count} | Delays: {int(num_delayed_payments)} ({int(delay_days)}d)",
        },
        {
            "key": "credit_utilization",
            "label": "B. Credit Utilization",
            "weight_pct": 30,
            "score_pct": round(util_ratio * 100, 1),
            "points": round(util_pts, 1),
            "max_points": round(util_max, 1),
            "detail": f"Effective utilization: {eff_util:.1f}% (recommended < 30%)",
        },
        {
            "key": "credit_history_length",
            "label": "C. Length of Credit History",
            "weight_pct": 15,
            "score_pct": round(age_ratio * 100, 1),
            "points": round(age_pts, 1),
            "max_points": round(age_max, 1),
            "detail": f"{months / 12.0:.1f} years ({int(months)} months)",
        },
        {
            "key": "credit_mix",
            "label": "D. Credit Mix",
            "weight_pct": 10,
            "score_pct": round(mix_ratio * 100, 1),
            "points": round(mix_pts, 1),
            "max_points": round(mix_max, 1),
            "detail": f"Mix: {credit_mix} ({int(distinct_credit_types)} distinct credit types)",
        },
        {
            "key": "new_credit_inquiries",
            "label": "E. New Credit Applications",
            "weight_pct": 10,
            "score_pct": round(inq_ratio * 100, 1),
            "points": round(inq_pts, 1),
            "max_points": round(inq_max, 1),
            "detail": f"{int(inq)} recent hard credit inquiries",
        },
    ]

    return {
        "score": final_score,
        "raw_score": int(raw_score),
        "iscore_5factor": round(iscore_5factor, 1),
        "iscore_category": iscore_category(final_score),
        "risk_level": risk_level_for(final_score),
        "pillars": pillars,
        "deposit_count": int(atm_deposits),
        "deposit_points": deposit_points,
        "heavy_withdrawal_count": int(heavy_withdrawal_count),
        "heavy_withdrawal_points": heavy_wd_pts,
        "low_balance_penalty": low_bal_pts,
        "failed_count": int(atm_failed),
        "failed_points": failed_points,
        "behavioral_points": behavioral_points,
        "implied_pd_pct": estimate_pd_from_score(final_score),
    }


# --------------------------------------------------------------------------- #
# Method 2: Corporate Credit Risk — Altman Z-Score Model
# --------------------------------------------------------------------------- #
def calculate_altman_z(
    working_capital,
    retained_earnings,
    total_assets,
    ebit,
    market_value_equity,
    sales,
    total_liabilities,
):
    """
    Altman Z-Score Model for Corporate Bankruptcy Prediction (2-year horizon):
        Z = 1.2*X1 + 1.4*X2 + 3.3*X3 + 0.6*X4 + 0.99*X5
    """
    ta = float(total_assets)
    tl = float(total_liabilities)
    if ta <= 0:
        raise ValueError("Total Assets must be greater than zero.")
    if tl <= 0:
        raise ValueError("Total Liabilities must be greater than zero.")

    x1 = float(working_capital) / ta
    x2 = float(retained_earnings) / ta
    x3 = float(ebit) / ta
    x4 = float(market_value_equity) / tl
    x5 = float(sales) / ta

    c1 = 1.2 * x1
    c2 = 1.4 * x2
    c3 = 3.3 * x3
    c4 = 0.6 * x4
    c5 = 0.99 * x5
    z = c1 + c2 + c3 + c4 + c5

    if z > 3.0:
        zone = "Safe Zone"
        bank_decision = "APPROVED — Bank Acceptance Recommended"
        mitigation = (
            "Company is financially stable and highly unlikely to go bankrupt in the next 2 years. "
            "Eligible for standard commercial credit lines and Loan Commitments."
        )
        risk_color = "#059669"
    elif z >= 1.8:
        zone = "Grey Zone"
        bank_decision = "CONDITIONAL REVIEW — Mitigate Asymmetric Information"
        mitigation = (
            "Uncertain bankruptcy outlook (1.8 <= Z <= 3.0). Require Collateral / Guarantees "
            "(secured loan), Compensating Balances as reserves, and ongoing relationship monitoring."
        )
        risk_color = "#d97706"
    else:
        zone = "Distress Zone"
        bank_decision = "DECLINED — Apply Credit Rationing"
        mitigation = (
            "High probability of financial distress / bankruptcy in the near future (Z < 1.8). "
            "Apply Credit Rationing: refuse unsecured lending or require majority equity financing."
        )
        risk_color = "#dc2626"

    ratios = [
        {"symbol": "X1", "name": "Working Capital / Total Assets", "measures": "Liquidity", "weight": 1.20, "value": x1, "weighted": c1},
        {"symbol": "X2", "name": "Retained Earnings / Total Assets", "measures": "Leverage", "weight": 1.40, "value": x2, "weighted": c2},
        {"symbol": "X3", "name": "EBIT / Total Assets", "measures": "Productivity", "weight": 3.30, "value": x3, "weighted": c3},
        {"symbol": "X4", "name": "Market Value of Equity / Total Liabilities", "measures": "Market Solvency", "weight": 0.60, "value": x4, "weighted": c4},
        {"symbol": "X5", "name": "Sales / Total Assets", "measures": "Asset Efficiency", "weight": 0.99, "value": x5, "weighted": c5},
    ]

    return {
        "z_score": round(z, 4),
        "zone": zone,
        "bank_decision": bank_decision,
        "mitigation": mitigation,
        "risk_color": risk_color,
        "ratios": ratios,
        "inputs": {
            "working_capital": float(working_capital),
            "retained_earnings": float(retained_earnings),
            "total_assets": ta,
            "ebit": float(ebit),
            "market_value_equity": float(market_value_equity),
            "sales": float(sales),
            "total_liabilities": tl,
        },
    }


# --------------------------------------------------------------------------- #
# Expected Loss (EL = PD x LGD x EAD)
# --------------------------------------------------------------------------- #
def calculate_expected_loss(pd_pct, lgd_pct, ead):
    """Expected Loss = Probability of Default x Loss Given Default x Exposure at Default."""
    pd_dec = max(0.0, min(1.0, float(pd_pct) / 100.0))
    lgd_dec = max(0.0, min(1.0, float(lgd_pct) / 100.0))
    ead_val = max(0.0, float(ead))
    el = pd_dec * lgd_dec * ead_val
    return {
        "pd_pct": float(pd_pct),
        "lgd_pct": float(lgd_pct),
        "ead": ead_val,
        "expected_loss": round(el, 2),
        "expected_loss_pct": round(pd_dec * lgd_dec * 100.0, 3),
    }


# --------------------------------------------------------------------------- #
# ML Validation Benchmark + Database-Connected Scoring
# --------------------------------------------------------------------------- #
def ml_assessment(conn, customer_id):
    """ML prediction + baseline for a customer, or None (no profile / no model)."""
    profile = conn.execute(
        "SELECT * FROM financial_profile WHERE customer_id = ?", (customer_id,)
    ).fetchone()
    if profile is None:
        return None
    try:
        import ml_model
        prediction = ml_model.predict_profile(dict(profile))
    except ImportError:
        return None
    if prediction is None:
        return None
    prediction["baseline"] = round(sum(
        p * ML_ANCHORS[c] for c, p in prediction["probabilities"].items()))
    prediction["dataset_label"] = profile["dataset_label"]
    prediction["data_source"] = profile["data_source"]
    return prediction


def calculate_score(conn, customer_id):
    """
    Compute (without saving) the customer's official Egyptian I-Score (300–850)
    with full 5-pillar breakdown, live ATM behavioral adjustments, and AI/ML
    validation benchmark.
    """
    history_counts = {status: 0 for status in HISTORY_WEIGHTS}
    for row in conn.execute(
        """SELECT payment_status, COUNT(*) AS n FROM credit_history
           WHERE customer_id = ? GROUP BY payment_status""",
        (customer_id,),
    ):
        history_counts[row["payment_status"]] = row["n"]

    distinct_types = conn.execute(
        "SELECT COUNT(DISTINCT credit_type) FROM credit_history WHERE customer_id = ?",
        (customer_id,),
    ).fetchone()[0]

    active_overdraft = conn.execute(
        """SELECT COALESCE(SUM(credit_acc), 0) FROM credit_history
           WHERE customer_id = ? AND credit_type = 'Overdraft' AND payment_status = 'Active'""",
        (customer_id,),
    ).fetchone()[0]

    atm_rows = conn.execute(
        """SELECT t.tran_type, t.amount, t.tran_status
           FROM ATM_transaction t
           JOIN ATM_card c ON c.card_id = t.card_id
           JOIN account a  ON a.acc_id  = c.acc_id
           WHERE a.customer_id = ?""",
        (customer_id,),
    ).fetchall()

    dep_count = 0
    dep_pts_raw = 0
    heavy_wd_count = 0
    heavy_wd_pts = 0
    failed_count = 0
    for tr in atm_rows:
        st_val = tr["tran_status"]
        tp_val = tr["tran_type"]
        amt_val = float(tr["amount"] or 0.0)
        if st_val == "Failed":
            failed_count += 1
        elif st_val == "Success" and tp_val == "Deposit":
            dep_count += 1
            dep_pts_raw += deposit_points_for_amount(amt_val)
        elif st_val == "Success" and tp_val == "Withdrawal":
            pen = withdrawal_penalty_for_amount(amt_val)
            if pen < 0:
                heavy_wd_count += 1
                heavy_wd_pts += pen

    bal_row = conn.execute(
        "SELECT COALESCE(SUM(balance), 0) AS total_bal FROM account WHERE customer_id = ?",
        (customer_id,),
    ).fetchone()
    current_balance = float(bal_row["total_bal"]) if bal_row else 0.0
    low_bal_pen = LOW_BALANCE_PENALTY if current_balance < LOW_BALANCE_THRESHOLD else 0

    fp = conn.execute(
        "SELECT * FROM financial_profile WHERE customer_id = ?", (customer_id,)
    ).fetchone()

    if fp is not None:
        num_delayed = fp["num_of_delayed_payment"] or 0
        delay_days = fp["delay_from_due_date"] or 0
        util_pct = fp["credit_utilization_ratio"] if fp["credit_utilization_ratio"] is not None else 28.0
        hist_months = fp["credit_history_age_months"] if fp["credit_history_age_months"] is not None else 120.0
        c_mix = fp["credit_mix"] or "Standard"
        inquiries = fp["num_credit_inquiries"] if fp["num_credit_inquiries"] is not None else 2
    else:
        # Fallback if a customer has no financial_profile row
        acc_row = conn.execute(
            "SELECT opening_date FROM account WHERE customer_id = ? ORDER BY acc_id LIMIT 1",
            (customer_id,),
        ).fetchone()
        hist_months = 72.0
        if acc_row and acc_row["opening_date"]:
            try:
                opened = datetime.strptime(acc_row["opening_date"], "%Y-%m-%d")
                hist_months = max(12.0, (datetime.now() - opened).days / 30.4)
            except ValueError:
                pass
        num_delayed = history_counts["Late"] * 3 + history_counts["Default"] * 8
        delay_days = history_counts["Late"] * 10 + history_counts["Default"] * 30
        util_pct = 28.0
        c_mix = "Good" if distinct_types >= 3 else "Standard"
        inquiries = 2

    iscore = compute_iscore_from_inputs(
        paid_count=history_counts["Paid"],
        active_count=history_counts["Active"],
        late_count=history_counts["Late"],
        default_count=history_counts["Default"],
        num_delayed_payments=num_delayed,
        delay_days=delay_days,
        credit_utilization_pct=util_pct,
        credit_history_months=hist_months,
        credit_mix=c_mix,
        distinct_credit_types=distinct_types,
        num_inquiries=inquiries,
        atm_deposits=dep_count,
        atm_failed=failed_count,
        active_overdraft_amount=active_overdraft,
        deposit_points_override=dep_pts_raw,
        heavy_withdrawal_count=heavy_wd_count,
        heavy_withdrawal_points=heavy_wd_pts,
        low_balance_penalty=low_bal_pen,
    )

    ml = ml_assessment(conn, customer_id)
    history_points = {s: HISTORY_WEIGHTS[s] * n for s, n in history_counts.items()}

    return {
        "customer_id": customer_id,
        "score": iscore["score"],
        "risk_level": iscore["risk_level"],
        "iscore_category": iscore["iscore_category"],
        "iscore_5factor": iscore["iscore_5factor"],
        "pillars": iscore["pillars"],
        "raw_score": iscore["raw_score"],
        "base_score": MIN_SCORE,
        "ml": ml,
        "scoring_mode": "Egyptian I-Score (5-Pillar) + ATM Behavior + ML Benchmark" if ml else "Egyptian I-Score (5-Pillar) + ATM Behavior",
        "history_counts": history_counts,
        "history_points": history_points,
        "deposit_count": iscore["deposit_count"],
        "deposit_points": iscore["deposit_points"],
        "heavy_withdrawal_count": iscore["heavy_withdrawal_count"],
        "heavy_withdrawal_points": iscore["heavy_withdrawal_points"],
        "low_balance_penalty": iscore["low_balance_penalty"],
        "failed_count": iscore["failed_count"],
        "failed_points": iscore["failed_points"],
        "behavioral_points": iscore["behavioral_points"],
        "implied_pd_pct": iscore["implied_pd_pct"],
        "profile_inputs": {
            "num_delayed_payments": num_delayed,
            "delay_days": delay_days,
            "credit_utilization_pct": util_pct,
            "credit_history_months": hist_months,
            "credit_mix": c_mix,
            "distinct_credit_types": distinct_types,
            "num_inquiries": inquiries,
        },
    }


def update_credit_score(conn, customer_id):
    """Recalculate the I-Score and insert a new credit_assessment row."""
    result = calculate_score(conn, customer_id)
    asse_date = datetime.now().strftime(DATETIME_FMT)
    cur = conn.execute(
        """INSERT INTO credit_assessment (customer_id, credit_score, risk_level, asse_date)
           VALUES (?, ?, ?, ?)""",
        (customer_id, result["score"], result["risk_level"], asse_date),
    )
    result["asse_id"] = cur.lastrowid
    result["asse_date"] = asse_date
    return result


def get_latest_assessment(conn, customer_id):
    return conn.execute(
        """SELECT * FROM credit_assessment WHERE customer_id = ?
           ORDER BY asse_id DESC LIMIT 1""",
        (customer_id,),
    ).fetchone()


def get_assessment_history(conn, customer_id, limit=5):
    return conn.execute(
        """SELECT * FROM credit_assessment WHERE customer_id = ?
           ORDER BY asse_id DESC LIMIT ?""",
        (customer_id, limit),
    ).fetchall()


def recalculate_all(conn):
    ids = [r["ID"] for r in conn.execute("SELECT ID FROM customer ORDER BY ID")]
    return [update_credit_score(conn, cid) for cid in ids]


def main():
    conn = get_connection()
    try:
        with conn:
            results = recalculate_all(conn)
        names = {r["ID"]: f"{r['F_name']} {r['L_name']}"
                 for r in conn.execute("SELECT ID, F_name, L_name FROM customer")}
        print(f"{'ID':<4}{'Customer':<20}{'I-Score':>7}  {'I-Score Category':<20}{'ATM Risk':<8}{'Daily Limit':>12}")
        print("-" * 73)
        for r in results[:12]:
            print(f"{r['customer_id']:<4}{names[r['customer_id']][:19]:<20}{r['score']:>7}  "
                  f"{r['iscore_category']:<20}{r['risk_level']:<8}"
                  f"{DAILY_WITHDRAWAL_LIMITS[r['risk_level']]:>12,.2f}")
        print(f"... ({len(results)} customers recalculated)")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
