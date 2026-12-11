"""
db_setup.py
-----------
Creates the SQLite database `banking_system.db` and seeds it with realistic
sample data: customers with Low / Medium / High risk profiles, their accounts,
ATM cards (PINs stored as salted SHA-256 hashes), ATMs, ATM transaction
history and credit history.  An initial credit assessment is then calculated
for every customer by the credit engine.

Run:  python db_setup.py      (re-running resets the database)
"""

import hashlib
import os
import sqlite3
import sys
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "banking_system.db")

DATE_FMT = "%Y-%m-%d"
DATETIME_FMT = "%Y-%m-%d %H:%M:%S"


# --------------------------------------------------------------------------- #
# Shared helpers (used by the other modules)
# --------------------------------------------------------------------------- #
def get_connection(db_path=DB_PATH):
    """Open a connection with dict-like rows, busy timeout, and foreign keys enforced."""
    conn = sqlite3.connect(db_path, timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def hash_pin(card_num, pin):
    """Salted SHA-256 hash of a PIN (the card number acts as the salt)."""
    return hashlib.sha256(f"{card_num}:{pin}".encode("utf-8")).hexdigest()


def ensure_audit_table(conn):
    """Ensure the security/admin audit_log table exists on any existing DB."""
    conn.execute(
        """CREATE TABLE IF NOT EXISTS audit_log (
               audit_id   INTEGER PRIMARY KEY AUTOINCREMENT,
               actor      TEXT    NOT NULL,
               action     TEXT    NOT NULL,
               target     TEXT    NOT NULL,
               details    TEXT,
               created_at TEXT    NOT NULL
           )"""
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at DESC, audit_id DESC)"
    )


def log_audit(conn, actor, action, target, details=""):
    """Insert a structured compliance audit entry (Who, What, Target, Details, When)."""
    ensure_audit_table(conn)
    conn.execute(
        """INSERT INTO audit_log (actor, action, target, details, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (str(actor), str(action), str(target), str(details), datetime.now().strftime(DATETIME_FMT)),
    )


PROFILE_COLUMNS = [
    "occupation", "age", "annual_income", "monthly_inhand_salary", "num_bank_accounts",
    "num_credit_card", "interest_rate", "num_of_loan", "type_of_loan",
    "delay_from_due_date", "num_of_delayed_payment", "changed_credit_limit",
    "num_credit_inquiries", "credit_mix", "outstanding_debt", "credit_utilization_ratio",
    "credit_history_age_months", "payment_of_min_amount", "total_emi_per_month",
    "amount_invested_monthly", "payment_behaviour", "monthly_balance",
]


def insert_financial_profile(conn, customer_id, profile, data_source,
                             source_customer_id=None, dataset_label=None):
    cols = ["customer_id", "data_source", "source_customer_id", "dataset_label"] + PROFILE_COLUMNS
    values = [customer_id, data_source, source_customer_id, dataset_label]
    for c in PROFILE_COLUMNS:
        v = profile[c]
        values.append(v.item() if hasattr(v, "item") else v)  # numpy -> python scalar
    conn.execute(
        f"INSERT INTO financial_profile ({', '.join(cols)}) "
        f"VALUES ({', '.join('?' * len(cols))})",
        values,
    )


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE customer (
    ID          INTEGER PRIMARY KEY AUTOINCREMENT,
    SSN         TEXT    NOT NULL UNIQUE,
    F_name      TEXT    NOT NULL,
    L_name      TEXT    NOT NULL,
    DOB         TEXT    NOT NULL,
    street      TEXT,
    zone        TEXT,
    phone       TEXT,
    email       TEXT
);

CREATE TABLE account (
    acc_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  INTEGER NOT NULL REFERENCES customer(ID) ON DELETE CASCADE,
    acc_number   TEXT    NOT NULL UNIQUE,
    acc_type     TEXT    NOT NULL CHECK (acc_type IN ('Savings', 'Checking')),
    balance      REAL    NOT NULL DEFAULT 0 CHECK (balance >= 0),
    acc_status   TEXT    NOT NULL DEFAULT 'Active'
                         CHECK (acc_status IN ('Active', 'Frozen', 'Closed')),
    opening_date TEXT    NOT NULL
);

CREATE TABLE ATM_card (
    card_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    acc_id       INTEGER NOT NULL REFERENCES account(acc_id) ON DELETE CASCADE,
    card_num     TEXT    NOT NULL UNIQUE,
    pin          TEXT    NOT NULL,
    card_status  TEXT    NOT NULL DEFAULT 'Active'
                         CHECK (card_status IN ('Active', 'Blocked', 'Expired')),
    issue_date   TEXT    NOT NULL,
    expiry_date  TEXT    NOT NULL
);

CREATE TABLE ATM (
    ATM_ID       INTEGER PRIMARY KEY AUTOINCREMENT,
    ATM_location TEXT    NOT NULL,
    ATM_status   TEXT    NOT NULL DEFAULT 'Online'
                         CHECK (ATM_status IN ('Online', 'Offline', 'Maintenance'))
);

CREATE TABLE ATM_transaction (
    tran_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id      INTEGER NOT NULL REFERENCES ATM_card(card_id),
    ATM_ID       INTEGER NOT NULL REFERENCES ATM(ATM_ID),
    tran_type    TEXT    NOT NULL
                         CHECK (tran_type IN ('Withdrawal', 'Deposit',
                                              'Balance Inquiry', 'Repayment')),
    amount       REAL    NOT NULL DEFAULT 0 CHECK (amount >= 0),
    tran_date    TEXT    NOT NULL,
    tran_status  TEXT    NOT NULL CHECK (tran_status IN ('Success', 'Failed'))
);

-- credit_acc holds the credit amount: the outstanding balance while a record
-- is 'Active', and the settled/recorded amount once 'Paid', 'Late' or 'Default'.
CREATE TABLE credit_history (
    history_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id    INTEGER NOT NULL REFERENCES customer(ID) ON DELETE CASCADE,
    credit_type    TEXT    NOT NULL,
    credit_acc     REAL    NOT NULL CHECK (credit_acc >= 0),
    payment_status TEXT    NOT NULL
                           CHECK (payment_status IN ('Active', 'Paid', 'Late', 'Default'))
);

CREATE TABLE credit_assessment (
    asse_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id  INTEGER NOT NULL REFERENCES customer(ID) ON DELETE CASCADE,
    credit_score INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
    risk_level   TEXT    NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
    asse_date    TEXT    NOT NULL
);

-- Extension table (not part of the core schema): the financial features the
-- ML model scores.  One row per customer; customers without a row are scored
-- by the rule-based engine only.
CREATE TABLE financial_profile (
    customer_id              INTEGER PRIMARY KEY REFERENCES customer(ID) ON DELETE CASCADE,
    data_source              TEXT NOT NULL,
    source_customer_id       TEXT UNIQUE,
    dataset_label            TEXT CHECK (dataset_label IN ('Good', 'Standard', 'Poor')),
    occupation               TEXT,
    age                      REAL,
    annual_income            REAL,
    monthly_inhand_salary    REAL,
    num_bank_accounts        REAL,
    num_credit_card          REAL,
    interest_rate            REAL,
    num_of_loan              REAL,
    type_of_loan             TEXT,
    delay_from_due_date      REAL,
    num_of_delayed_payment   REAL,
    changed_credit_limit     REAL,
    num_credit_inquiries     REAL,
    credit_mix               TEXT,
    outstanding_debt         REAL,
    credit_utilization_ratio REAL,
    credit_history_age_months REAL,
    payment_of_min_amount    TEXT,
    total_emi_per_month      REAL,
    amount_invested_monthly  REAL,
    payment_behaviour        TEXT,
    monthly_balance          REAL
);

CREATE TABLE audit_log (
    audit_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    actor      TEXT    NOT NULL,
    action     TEXT    NOT NULL,
    target     TEXT    NOT NULL,
    details    TEXT,
    created_at TEXT    NOT NULL
);

CREATE INDEX idx_account_customer   ON account(customer_id);
CREATE INDEX idx_card_account       ON ATM_card(acc_id);
CREATE INDEX idx_tran_card_date     ON ATM_transaction(card_id, tran_date);
CREATE INDEX idx_history_customer   ON credit_history(customer_id, payment_status);
CREATE INDEX idx_assessment_cust    ON credit_assessment(customer_id, asse_id);
CREATE INDEX idx_audit_created      ON audit_log(created_at DESC, audit_id DESC);
"""


# --------------------------------------------------------------------------- #
# Seed data
# --------------------------------------------------------------------------- #
ATMS = [
    ("Main Branch - Downtown", "Online"),
    ("City Mall - Level 1", "Online"),
    ("International Airport - Terminal 2", "Online"),
    ("University Campus - North Gate", "Maintenance"),
]

# Transactions: (days_ago, ATM_ID, tran_type, amount, tran_status)
CUSTOMERS = [
    {
        "expected_risk": "Low",
        "profile": ("123-45-6789", "Alice", "Johnson", "1985-04-12",
                    "12 Maple Avenue", "North Zone", "+1-555-0101",
                    "alice.johnson@example.com"),
        "account": ("ACC-100001", "Checking", 6250.00, "2016-03-15"),
        "card": ("4000123456789010", "1234"),
        "financial": {
            "occupation": "Engineer", "age": 41, "annual_income": 98000.0,
            "monthly_inhand_salary": 8100.0, "num_bank_accounts": 2, "num_credit_card": 3,
            "interest_rate": 6, "num_of_loan": 1, "type_of_loan": "Mortgage Loan",
            "delay_from_due_date": 2, "num_of_delayed_payment": 1,
            "changed_credit_limit": 4.5, "num_credit_inquiries": 1, "credit_mix": "Good",
            "outstanding_debt": 600.0, "credit_utilization_ratio": 28.0,
            "credit_history_age_months": 260, "payment_of_min_amount": "No",
            "total_emi_per_month": 120.0, "amount_invested_monthly": 400.0,
            "payment_behaviour": "High_spent_Large_value_payments", "monthly_balance": 900.0,
        },
        "history": [
            ("Mortgage", 150000.00, "Paid"),
            ("Car Loan", 25000.00, "Paid"),
            ("Credit Card", 5000.00, "Paid"),
            ("Personal Loan", 10000.00, "Paid"),
        ],
        "transactions": [
            (30, 1, "Deposit", 5000.00, "Success"),
            (24, 2, "Withdrawal", 1500.00, "Success"),
            (18, 1, "Deposit", 3200.00, "Success"),
            (12, 3, "Withdrawal", 2500.00, "Success"),
            (9, 1, "Balance Inquiry", 0.00, "Success"),
            (6, 2, "Deposit", 4100.00, "Success"),
            (3, 1, "Withdrawal", 800.00, "Success"),
            (2, 1, "Deposit", 2750.00, "Success"),
        ],
    },
    {
        "expected_risk": "Medium",
        "profile": ("234-56-7890", "Bob", "Smith", "1990-09-23",
                    "48 Oak Street", "East Zone", "+1-555-0202",
                    "bob.smith@example.com"),
        "account": ("ACC-100002", "Savings", 8500.00, "2019-07-01"),
        "card": ("4000234567890123", "2345"),
        "financial": {
            "occupation": "Teacher", "age": 36, "annual_income": 56000.0,
            "monthly_inhand_salary": 4500.0, "num_bank_accounts": 4, "num_credit_card": 4,
            "interest_rate": 10, "num_of_loan": 2,
            "type_of_loan": "Personal Loan, and Student Loan",
            "delay_from_due_date": 8, "num_of_delayed_payment": 7,
            "changed_credit_limit": 7.5, "num_credit_inquiries": 3, "credit_mix": "Standard",
            "outstanding_debt": 1150.0, "credit_utilization_ratio": 30.0,
            "credit_history_age_months": 180, "payment_of_min_amount": "No",
            "total_emi_per_month": 130.0, "amount_invested_monthly": 210.0,
            "payment_behaviour": "Low_spent_Medium_value_payments", "monthly_balance": 420.0,
        },
        "history": [
            ("Credit Card", 3000.00, "Paid"),
            ("Student Loan", 12000.00, "Paid"),
            ("Personal Loan", 1500.00, "Active"),
            ("Credit Card", 2000.00, "Late"),
        ],
        "transactions": [
            (28, 2, "Deposit", 1800.00, "Success"),
            (21, 1, "Withdrawal", 600.00, "Success"),
            (15, 2, "Withdrawal", 6000.00, "Failed"),
            (10, 3, "Deposit", 1200.00, "Success"),
            (4, 2, "Withdrawal", 400.00, "Success"),
        ],
    },
    {
        "expected_risk": "High",
        "profile": ("345-67-8901", "Carol", "Davis", "1996-01-30",
                    "7 Pine Road, Apt 3B", "South Zone", "+1-555-0303",
                    "carol.davis@example.com"),
        "account": ("ACC-100003", "Checking", 1200.00, "2022-11-20"),
        "card": ("4000345678901234", "3456"),
        "financial": {
            "occupation": "Musician", "age": 30, "annual_income": 21000.0,
            "monthly_inhand_salary": 1700.0, "num_bank_accounts": 8, "num_credit_card": 8,
            "interest_rate": 28, "num_of_loan": 6,
            "type_of_loan": "Payday Loan, Personal Loan, Credit-Builder Loan, Payday Loan, "
                            "Debt Consolidation Loan, and Personal Loan",
            "delay_from_due_date": 40, "num_of_delayed_payment": 20,
            "changed_credit_limit": 18.0, "num_credit_inquiries": 12, "credit_mix": "Bad",
            "outstanding_debt": 4200.0, "credit_utilization_ratio": 38.0,
            "credit_history_age_months": 50, "payment_of_min_amount": "Yes",
            "total_emi_per_month": 210.0, "amount_invested_monthly": 60.0,
            "payment_behaviour": "High_spent_Small_value_payments", "monthly_balance": 150.0,
        },
        "history": [
            ("Personal Loan", 2000.00, "Paid"),
            ("Credit Card", 800.00, "Active"),
            ("Payday Loan", 500.00, "Late"),
            ("Personal Loan", 4000.00, "Default"),
        ],
        "transactions": [
            (27, 3, "Withdrawal", 300.00, "Success"),
            (20, 3, "Withdrawal", 2500.00, "Failed"),
            (14, 1, "Deposit", 450.00, "Success"),
            (8, 2, "Withdrawal", 1800.00, "Failed"),
            (5, 3, "Withdrawal", 200.00, "Success"),
            (1, 3, "Withdrawal", 1500.00, "Failed"),
        ],
    },
]


def create_schema(conn):
    conn.executescript(SCHEMA)


def seed(conn):
    now = datetime.now()
    issue_date = (now - timedelta(days=2 * 365)).strftime(DATE_FMT)
    expiry_date = (now + timedelta(days=3 * 365)).strftime(DATE_FMT)

    with conn:
        conn.executemany(
            "INSERT INTO ATM (ATM_location, ATM_status) VALUES (?, ?)", ATMS
        )

        for c in CUSTOMERS:
            cur = conn.execute(
                """INSERT INTO customer
                   (SSN, F_name, L_name, DOB, street, zone, phone, email)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                c["profile"],
            )
            customer_id = cur.lastrowid

            acc_number, acc_type, balance, opened = c["account"]
            cur = conn.execute(
                """INSERT INTO account
                   (customer_id, acc_number, acc_type, balance, acc_status, opening_date)
                   VALUES (?, ?, ?, ?, 'Active', ?)""",
                (customer_id, acc_number, acc_type, balance, opened),
            )
            acc_id = cur.lastrowid

            card_num, pin = c["card"]
            cur = conn.execute(
                """INSERT INTO ATM_card
                   (acc_id, card_num, pin, card_status, issue_date, expiry_date)
                   VALUES (?, ?, ?, 'Active', ?, ?)""",
                (acc_id, card_num, hash_pin(card_num, pin), issue_date, expiry_date),
            )
            card_id = cur.lastrowid

            conn.executemany(
                """INSERT INTO credit_history
                   (customer_id, credit_type, credit_acc, payment_status)
                   VALUES (?, ?, ?, ?)""",
                [(customer_id, t, amt, s) for t, amt, s in c["history"]],
            )
            insert_financial_profile(conn, customer_id, c["financial"], "Demo")

            for i, (days_ago, atm_id, ttype, amount, status) in enumerate(c["transactions"]):
                when = (now - timedelta(days=days_ago)).replace(
                    hour=9 + (i * 2) % 10, minute=(i * 17) % 60, second=0
                )
                conn.execute(
                    """INSERT INTO ATM_transaction
                       (card_id, ATM_ID, tran_type, amount, tran_date, tran_status)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (card_id, atm_id, ttype, amount, when.strftime(DATETIME_FMT), status),
                )


def print_credentials(conn, imported=None):
    import credit_engine as ce

    rows = conn.execute(
        """SELECT cu.ID, cu.F_name || ' ' || cu.L_name AS name, a.acc_number,
                  a.balance, c.card_num
           FROM customer cu
           JOIN account a  ON a.customer_id = cu.ID
           JOIN ATM_card c ON c.acc_id = a.acc_id
           WHERE cu.ID <= ?
           ORDER BY cu.ID""",
        (len(CUSTOMERS),),
    ).fetchall()
    pins = {c["card"][0]: c["card"][1] for c in CUSTOMERS}

    line = "+" + "-" * 16 + "+" + "-" * 21 + "+" + "-" * 6 + "+" + "-" * 7 + "+" \
           + "-" * 8 + "+" + "-" * 13 + "+" + "-" * 13 + "+"
    print("\nDEMO LOGIN CREDENTIALS (Hybrid ML + Rule Scoring)")
    print(line)
    print(f"| {'Customer':<14} | {'Card Number':<19} | {'PIN':<4} | {'Score':<5} | "
          f"{'Risk':<6} | {'Balance':>11} | {'Daily Limit':>11} |")
    print(line)
    for r in rows:
        a = ce.get_latest_assessment(conn, r["ID"])
        limit = ce.DAILY_WITHDRAWAL_LIMITS[a["risk_level"]]
        print(f"| {r['name']:<14} | {r['card_num']:<19} | {pins[r['card_num']]:<4} | "
              f"{a['credit_score']:<5} | {a['risk_level']:<6} | {r['balance']:>11,.2f} | "
              f"{limit:>11,.2f} |")
    print(line)

    if imported:
        dline = "+" + "-" * 20 + "+" + "-" * 18 + "+" + "-" * 6 + "+" + "-" * 10 + "+" \
                + "-" * 10 + "+" + "-" * 7 + "+" + "-" * 8 + "+" + "-" * 11 + "+"
        print(f"\nIMPORTED DATASET CUSTOMERS (showing 9 of {len(imported)} - full list in dataset_credentials.csv)")
        print(dline)
        print(f"| {'Customer':<18} | {'Card Number':<16} | {'PIN':<4} | {'Dataset':<8} | "
              f"{'ML Pred':<8} | {'Score':<5} | {'Risk':<6} | {'Balance':>9} |")
        print(dline)
        # Pick up to 3 from each risk level for display
        shown = []
        for risk in ("Low", "Medium", "High"):
            shown.extend([r for r in imported if r["risk_level"] == risk][:3])
        for r in shown[:9]:
            print(f"| {r['name'][:18]:<18} | {r['card_num']:<16} | {r['pin']:<4} | "
                  f"{r['dataset_label']:<8} | {r['ml_prediction']:<8} | "
                  f"{r['credit_score']:<5} | {r['risk_level']:<6} | {r['balance']:>9,.2f} |")
        print(dline)


def main():
    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
            print(f"Removed existing database: {DB_PATH}")
        except PermissionError:
            print("ERROR: banking_system.db is in use (is main.py still running?). "
                  "Close it and try again.")
            return 1

    conn = get_connection()
    try:
        create_schema(conn)
        print("Schema created: customer, account, ATM_card, ATM, ATM_transaction, "
              "credit_history, credit_assessment, financial_profile")
        seed(conn)

        import credit_engine as ce  # imported lazily to avoid a circular import
        with conn:
            results = ce.recalculate_all(conn)

        for c, res in zip(CUSTOMERS, results):
            if res["risk_level"] != c["expected_risk"]:
                print(f"WARNING: {c['profile'][1]} expected {c['expected_risk']} "
                      f"risk but scored {res['risk_level']}")

        imported = []
        data_csv = os.path.join(BASE_DIR, "data", "train.csv")
        if os.path.exists(data_csv):
            try:
                import import_dataset
                creds_file = import_dataset.CREDENTIALS_PATH
                if os.path.exists(creds_file):
                    os.remove(creds_file)
                imported = import_dataset.import_customers(conn, n=50, csv_path=data_csv)
            except Exception as exc:
                print(f"WARNING: Could not import dataset customers ({exc})")

        counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("customer", "account", "ATM_card", "ATM",
                            "ATM_transaction", "credit_history", "credit_assessment",
                            "financial_profile")}
        print("Total rows: " + ", ".join(f"{k}={v}" for k, v in counts.items()))

        print(f"\nDatabase ready: {DB_PATH}")
        print_credentials(conn, imported)
        print("\nATM #4 (University Campus) is under Maintenance and cannot be used.")
        print("Next step:  python main.py")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
