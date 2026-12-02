"""
ml_model.py
-----------
Machine-learning credit classifier trained on the Kaggle "Credit Score
Classification" dataset (data/train.csv: 100,000 rows = 12,500 customers x 8
months).  It predicts Good / Standard / Poor from a customer's financial
profile, and credit_engine.py turns the predicted probabilities into the
baseline of the hybrid credit score.

    python ml_model.py            # clean data, train, evaluate, save model

The dataset is deliberately dirty (Age = -500, "_" placeholders, garbage
tokens, "22 Years and 1 Months" ...).  `clean_raw()` repairs it using each
customer's own 8 monthly records (median / mode imputation), and
`build_features()` is shared by training and live inference so the model
always sees identically engineered features.

Evaluation uses a GroupShuffleSplit on Customer_ID: no customer appears in
both train and test, which gives an honest (leak-free) accuracy.
"""

import os
import re
import sys
from datetime import datetime

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "train.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "credit_model.joblib")
REPORT_PATH = os.path.join(MODEL_DIR, "model_report.txt")

CLASSES = ["Poor", "Standard", "Good"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

LOAN_TYPES = ["Auto Loan", "Credit-Builder Loan", "Personal Loan", "Home Equity Loan",
              "Mortgage Loan", "Student Loan", "Debt Consolidation Loan", "Payday Loan",
              "Not Specified"]

# Raw CSV column -> profile column
COLUMN_MAP = {
    "Customer_ID": "source_customer_id", "Month": "month", "Name": "name",
    "Age": "age", "SSN": "ssn", "Occupation": "occupation",
    "Annual_Income": "annual_income", "Monthly_Inhand_Salary": "monthly_inhand_salary",
    "Num_Bank_Accounts": "num_bank_accounts", "Num_Credit_Card": "num_credit_card",
    "Interest_Rate": "interest_rate", "Num_of_Loan": "num_of_loan",
    "Type_of_Loan": "type_of_loan", "Delay_from_due_date": "delay_from_due_date",
    "Num_of_Delayed_Payment": "num_of_delayed_payment",
    "Changed_Credit_Limit": "changed_credit_limit",
    "Num_Credit_Inquiries": "num_credit_inquiries", "Credit_Mix": "credit_mix",
    "Outstanding_Debt": "outstanding_debt",
    "Credit_Utilization_Ratio": "credit_utilization_ratio",
    "Credit_History_Age": "credit_history_age_months",
    "Payment_of_Min_Amount": "payment_of_min_amount",
    "Total_EMI_per_month": "total_emi_per_month",
    "Amount_invested_monthly": "amount_invested_monthly",
    "Payment_Behaviour": "payment_behaviour", "Monthly_Balance": "monthly_balance",
    "Credit_Score": "credit_score",
}

# Fields that are (near-)constant per customer: replaced by the customer's
# median after invalid values are removed (kills outliers such as Age=-500).
STATIC_NUMERIC = {
    "age": (14, 100), "annual_income": (1000, 250000),
    "monthly_inhand_salary": (100, 25000), "num_bank_accounts": (0, 11),
    "num_credit_card": (0, 11), "interest_rate": (1, 34), "num_of_loan": (0, 9),
    "num_of_delayed_payment": (0, 28), "num_credit_inquiries": (0, 17),
    "outstanding_debt": (0, 5000), "total_emi_per_month": (0, 2000),
}
# Fields that genuinely vary month to month: only missing/invalid values are filled.
DYNAMIC_NUMERIC = {
    "delay_from_due_date": (-5, 70), "changed_credit_limit": (-10, 40),
    "credit_utilization_ratio": (0, 100), "amount_invested_monthly": (0, 5000),
    "monthly_balance": (0, 2000),
}
CATEGORICAL_VALID = {
    "occupation": None,  # anything except the "_______" placeholder
    "credit_mix": {"Good", "Standard", "Bad"},
    "payment_of_min_amount": {"Yes", "No", "NM"},
    "payment_behaviour": {"High_spent_Small_value_payments", "High_spent_Medium_value_payments",
                          "High_spent_Large_value_payments", "Low_spent_Small_value_payments",
                          "Low_spent_Medium_value_payments", "Low_spent_Large_value_payments"},
}

PROFILE_FIELDS = (["occupation", "type_of_loan", "credit_mix", "payment_of_min_amount",
                   "payment_behaviour", "credit_history_age_months"]
                  + list(STATIC_NUMERIC) + list(DYNAMIC_NUMERIC))


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _to_number(series):
    import pandas as pd
    return pd.to_numeric(series.astype(str).str.strip().str.strip("_"), errors="coerce")


def _history_age_to_months(value):
    if not isinstance(value, str):
        return np.nan
    m = re.match(r"\s*(\d+)\s+Years?\s+and\s+(\d+)\s+Months?", value)
    return int(m.group(1)) * 12 + int(m.group(2)) if m else np.nan


def _mode(series):
    s = series.dropna()
    return s.mode().iloc[0] if not s.empty else np.nan


def parse_loan_types(text):
    """'Auto Loan, Payday Loan, and Student Loan' -> ['Auto Loan', 'Payday Loan', 'Student Loan']"""
    if not isinstance(text, str) or not text.strip():
        return []
    parts = [p.strip() for p in text.split(",")]
    return [re.sub(r"^and\s+", "", p) for p in parts if p]


def clean_raw(raw):
    """Repair the raw Kaggle dataframe; returns one cleaned row per customer-month."""
    import pandas as pd

    df = raw.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())].copy()
    df["month_num"] = df["month"].map({m: i for i, m in enumerate(MONTHS)})
    df = df.sort_values(["source_customer_id", "month_num"]).reset_index(drop=True)
    g = df.groupby("source_customer_id", sort=False)

    for col, (lo, hi) in {**STATIC_NUMERIC, **DYNAMIC_NUMERIC}.items():
        values = _to_number(df[col])
        df[col] = values.where(values.between(lo, hi))

    for col in STATIC_NUMERIC:
        df[col] = g[col].transform("median")
    for col in DYNAMIC_NUMERIC:
        df[col] = df[col].fillna(g[col].transform("median"))

    df["credit_history_age_months"] = df["credit_history_age_months"].map(_history_age_to_months)
    df["credit_history_age_months"] = g["credit_history_age_months"].transform(
        lambda s: s.interpolate(limit_direction="both"))

    for col, valid in CATEGORICAL_VALID.items():
        s = df[col].where(df[col].notna(), None)
        bad = s.isna() | s.astype(str).str.fullmatch(r"_+") if valid is None \
            else ~s.isin(valid)
        df[col] = s.mask(bad)
    for col in ("occupation", "credit_mix"):                 # static -> customer mode
        df[col] = g[col].transform(_mode)
    df["payment_behaviour"] = df["payment_behaviour"].fillna(g["payment_behaviour"].transform(_mode))

    valid_ssn = df["ssn"].where(df["ssn"].astype(str).str.fullmatch(r"\d{3}-\d{2}-\d{4}"))
    df["ssn"] = valid_ssn.groupby(df["source_customer_id"]).transform(_mode)
    clean_name = (df["name"].where(df["name"].notna(), None)
                  .astype(str).str.strip().str.strip('"\'_'))
    clean_name = clean_name.mask(clean_name.isin({"", "None", "nan"}) | clean_name.str.fullmatch(r"_+"))
    df["name"] = clean_name.groupby(df["source_customer_id"]).transform(_mode)
    df["type_of_loan"] = g["type_of_loan"].transform(_mode).fillna("")

    # Anything still missing (customer had no valid value at all) -> global fallback
    for col in list(STATIC_NUMERIC) + list(DYNAMIC_NUMERIC) + ["credit_history_age_months"]:
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_VALID:
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    df["occupation"] = df["occupation"].astype(str)
    return df


# --------------------------------------------------------------------------- #
# Features (shared by training and inference)
# --------------------------------------------------------------------------- #
def build_features(df):
    import pandas as pd

    X = pd.DataFrame(index=df.index)
    for col in list(STATIC_NUMERIC) + list(DYNAMIC_NUMERIC) + ["credit_history_age_months"]:
        X[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    X["credit_mix"] = df["credit_mix"].map({"Bad": 0, "Standard": 1, "Good": 2}).astype(float)
    for v in ("Yes", "No", "NM"):
        X[f"min_payment_{v}"] = (df["payment_of_min_amount"] == v).astype(float)
    behaviour = df["payment_behaviour"].astype(str)
    X["spend_high"] = behaviour.str.startswith("High").astype(float)
    X["payment_value"] = behaviour.map(
        lambda b: 0.0 if "Small" in b else 1.0 if "Medium" in b else 2.0 if "Large" in b else np.nan)

    loans = df["type_of_loan"].map(parse_loan_types)
    for lt in LOAN_TYPES:
        X["loan_" + lt.lower().replace(" ", "_").replace("-", "_")] = \
            loans.map(lambda ls, lt=lt: float(ls.count(lt)))

    income = X["annual_income"].replace(0, np.nan)
    salary = X["monthly_inhand_salary"].replace(0, np.nan)
    X["debt_to_income"] = X["outstanding_debt"] / income
    X["emi_to_salary"] = X["total_emi_per_month"] / salary
    X["invest_to_salary"] = X["amount_invested_monthly"] / salary
    return X


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train(csv_path=DATA_PATH, model_path=MODEL_PATH, report_path=REPORT_PATH):
    import joblib
    import pandas as pd
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    from sklearn.model_selection import GroupShuffleSplit

    print(f"Loading {csv_path} ...")
    raw = pd.read_csv(csv_path, low_memory=False)
    print(f"  {len(raw):,} rows x {raw.shape[1]} columns, "
          f"{raw['Customer_ID'].nunique():,} customers")
    df = clean_raw(raw)
    X, y, groups = build_features(df), df["credit_score"], df["source_customer_id"]
    print(f"  cleaned -> {X.shape[1]} engineered features")

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                  .split(X, y, groups))

    def make_model():
        return HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, class_weight="balanced", early_stopping=False,
            random_state=42)

    print("Training on 80% of customers, evaluating on the unseen 20% ...")
    model = make_model().fit(X.iloc[tr], y.iloc[tr])
    pred = model.predict(X.iloc[te])
    acc = accuracy_score(y.iloc[te], pred)
    f1 = f1_score(y.iloc[te], pred, average="macro")
    baseline = (y.iloc[te] == y.iloc[tr].mode().iloc[0]).mean()
    report = classification_report(y.iloc[te], pred, labels=CLASSES, digits=3)
    cm = confusion_matrix(y.iloc[te], pred, labels=CLASSES)

    sample = np.random.RandomState(0).choice(len(te), size=min(6000, len(te)), replace=False)
    imp = permutation_importance(model, X.iloc[te].iloc[sample], y.iloc[te].iloc[sample],
                                 n_repeats=3, random_state=0, scoring="accuracy")
    top = sorted(zip(X.columns, imp.importances_mean), key=lambda t: -t[1])[:12]

    print("Refitting final model on all customers ...")
    final = make_model().fit(X, y)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    meta = {
        "model": final, "features": list(X.columns), "classes": list(final.classes_),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sklearn_version": sklearn.__version__, "n_rows": len(X),
        "n_customers": int(groups.nunique()),
        "metrics": {"accuracy": acc, "macro_f1": f1, "majority_baseline": baseline},
    }
    joblib.dump(meta, model_path, compress=3)

    lines = [
        "CREDIT SCORE CLASSIFIER - EVALUATION REPORT",
        "=" * 60,
        f"Trained       : {meta['trained_at']}  (scikit-learn {sklearn.__version__})",
        f"Data          : {len(X):,} rows, {meta['n_customers']:,} customers, {X.shape[1]} features",
        "Model         : HistGradientBoostingClassifier (class_weight='balanced')",
        "Validation    : GroupShuffleSplit by Customer_ID (80/20, no customer leakage)",
        "",
        f"Accuracy      : {acc:.3f}",
        f"Macro F1      : {f1:.3f}",
        f"Majority-class baseline accuracy: {baseline:.3f}",
        "",
        report,
        "Confusion matrix (rows = actual, cols = predicted): " + " / ".join(CLASSES),
    ]
    lines += [f"  {c:<9}" + "".join(f"{v:>8}" for v in row) for c, row in zip(CLASSES, cm)]
    lines += ["", "Top features (permutation importance, accuracy drop):"]
    lines += [f"  {name:<32}{val:+.4f}" for name, val in top]
    text = "\n".join(lines)
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text)
    print(f"\nModel saved  : {model_path}\nReport saved : {report_path}")
    return meta


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
_MODEL_CACHE = {}


def load_model(model_path=MODEL_PATH):
    """Return the saved model bundle, or None if unavailable (rule-only fallback)."""
    if model_path in _MODEL_CACHE:
        return _MODEL_CACHE[model_path]
    bundle = None
    if os.path.exists(model_path):
        try:
            import joblib
            bundle = joblib.load(model_path)
        except Exception as exc:  # missing packages / incompatible pickle
            print(f"[ml_model] Could not load model ({exc}); using rule-only scoring.",
                  file=sys.stderr)
    _MODEL_CACHE[model_path] = bundle
    return bundle


def predict_profile(profile):
    """profile: mapping with PROFILE_FIELDS -> {'label', 'probabilities'} or None."""
    bundle = load_model()
    if bundle is None or profile is None:
        return None
    import pandas as pd
    row = pd.DataFrame([{f: profile[f] for f in PROFILE_FIELDS}])
    X = build_features(row)[bundle["features"]]
    probs = bundle["model"].predict_proba(X)[0]
    probabilities = {c: float(p) for c, p in zip(bundle["classes"], probs)}
    return {"label": max(probabilities, key=probabilities.get), "probabilities": probabilities}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    if not os.path.exists(path):
        sys.exit(f"Dataset not found: {path}")
    train(path)
