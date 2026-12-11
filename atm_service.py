"""
atm_service.py
--------------
ATM business logic: card + PIN authentication, balance inquiry, deposit,
withdrawal (with risk-based daily limits and smart overdraft), credit/loan
repayment, mini statement and PIN change.

Two-way link with the credit engine:
  * Credit score -> ATM : daily withdrawal limit and overdraft eligibility
                          come from the customer's current risk level.
  * ATM -> Credit score : every Deposit, Withdrawal, Repayment or Failed
                          transaction triggers a recalculation that is saved
                          to credit_assessment.
"""

import hmac
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import credit_engine as ce
from db_setup import (
    DATE_FMT,
    DATETIME_FMT,
    DB_PATH,
    ensure_audit_table,
    get_connection,
    hash_pin,
    insert_financial_profile,
    log_audit,
)

MAX_PIN_ATTEMPTS = 3
MAX_DEPOSIT_PER_TRANSACTION = 100000.00


def money(value):
    return f"{value:,.2f}"


def mask_card(card_num):
    return "**** **** **** " + card_num[-4:]


class AuthenticationError(Exception):
    """Raised when a card cannot be authenticated."""


@dataclass
class Session:
    card_id: int
    card_num: str
    acc_id: int
    acc_number: str
    acc_type: str
    customer_id: int
    customer_name: str
    atm_id: int
    atm_location: str


@dataclass
class TxResult:
    success: bool
    message: str
    tran_type: str
    amount: float = 0.0
    balance: Optional[float] = None
    score_before: Optional[int] = None
    score_after: Optional[int] = None
    risk_before: Optional[str] = None
    risk_after: Optional[str] = None
    overdraft_used: float = 0.0

    @property
    def score_delta(self):
        if self.score_before is None or self.score_after is None:
            return 0
        return self.score_after - self.score_before


class ATMService:
    def __init__(self, db_path=DB_PATH):
        if not os.path.exists(db_path):
            raise FileNotFoundError(
                f"Database not found at {db_path}. Run 'python db_setup.py' first."
            )
        self.conn = get_connection(db_path)
        with self.conn:
            ensure_audit_table(self.conn)
        self._failed_pin_attempts = {}

    def close(self):
        self.conn.close()

    # ------------------------------------------------------------------ #
    # ATMs
    # ------------------------------------------------------------------ #
    def list_atms(self):
        return self.conn.execute("SELECT * FROM ATM ORDER BY ATM_ID").fetchall()

    def get_atm(self, atm_id):
        return self.conn.execute(
            "SELECT * FROM ATM WHERE ATM_ID = ?", (atm_id,)
        ).fetchone()

    # ------------------------------------------------------------------ #
    # Authentication
    # ------------------------------------------------------------------ #
    def authenticate(self, card_num, pin, atm_id):
        card_num = re.sub(r"\D", "", card_num or "")
        atm = self.get_atm(atm_id)
        if atm is None or atm["ATM_status"] != "Online":
            raise AuthenticationError("This ATM is currently unavailable.")
        if len(card_num) != 16:
            raise AuthenticationError("Card number must be 16 digits.")

        row = self.conn.execute(
            """SELECT c.*, a.acc_number, a.acc_type, a.acc_status, a.customer_id,
                      cu.F_name, cu.L_name
               FROM ATM_card c
               JOIN account a   ON a.acc_id = c.acc_id
               JOIN customer cu ON cu.ID = a.customer_id
               WHERE c.card_num = ?""",
            (card_num,),
        ).fetchone()
        if row is None:
            raise AuthenticationError("Card not recognised.")
        if row["card_status"] == "Blocked":
            raise AuthenticationError("This card is blocked. Please contact your bank.")

        today = datetime.now().strftime(DATE_FMT)
        if row["card_status"] == "Expired" or row["expiry_date"] < today:
            with self.conn:
                self.conn.execute(
                    "UPDATE ATM_card SET card_status = 'Expired' WHERE card_id = ?",
                    (row["card_id"],),
                )
            raise AuthenticationError(f"This card expired on {row['expiry_date']}.")

        if not hmac.compare_digest(hash_pin(card_num, pin or ""), row["pin"]):
            attempts = self._failed_pin_attempts.get(card_num, 0) + 1
            if attempts >= MAX_PIN_ATTEMPTS:
                self._failed_pin_attempts.pop(card_num, None)
                with self.conn:
                    self.conn.execute(
                        "UPDATE ATM_card SET card_status = 'Blocked' WHERE card_id = ?",
                        (row["card_id"],),
                    )
                    log_audit(
                        self.conn,
                        actor="ATM Security Engine",
                        action="CARD_AUTO_BLOCKED",
                        target=mask_card(card_num),
                        details=f"Customer #{row['customer_id']} ({row['F_name']} {row['L_name']}) exceeded {MAX_PIN_ATTEMPTS} invalid PIN attempts.",
                    )
                raise AuthenticationError(
                    f"Incorrect PIN entered {MAX_PIN_ATTEMPTS} times. "
                    "Your card has been BLOCKED for security."
                )
            self._failed_pin_attempts[card_num] = attempts
            raise AuthenticationError(
                f"Incorrect PIN. {MAX_PIN_ATTEMPTS - attempts} attempt(s) remaining."
            )

        self._failed_pin_attempts.pop(card_num, None)
        if row["acc_status"] != "Active":
            raise AuthenticationError(f"The linked account is {row['acc_status']}.")

        self._current_score(row["customer_id"])  # make sure an assessment exists
        return Session(
            card_id=row["card_id"],
            card_num=card_num,
            acc_id=row["acc_id"],
            acc_number=row["acc_number"],
            acc_type=row["acc_type"],
            customer_id=row["customer_id"],
            customer_name=f"{row['F_name']} {row['L_name']}",
            atm_id=atm["ATM_ID"],
            atm_location=atm["ATM_location"],
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_amount(amount):
        try:
            value = round(float(amount), 2)
        except (TypeError, ValueError):
            raise ValueError("Amount must be a number.") from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Amount must be greater than zero.")
        return value

    def _balance(self, acc_id):
        return self.conn.execute(
            "SELECT balance FROM account WHERE acc_id = ?", (acc_id,)
        ).fetchone()["balance"]

    def _current_score(self, customer_id):
        latest = ce.get_latest_assessment(self.conn, customer_id)
        if latest is None:
            with self.conn:
                result = ce.update_credit_score(self.conn, customer_id)
            return result["score"], result["risk_level"]
        return latest["credit_score"], latest["risk_level"]

    def _withdrawn_today(self, customer_id):
        today = datetime.now().strftime(DATE_FMT)
        return self.conn.execute(
            """SELECT COALESCE(SUM(t.amount), 0) AS total
               FROM ATM_transaction t
               JOIN ATM_card c ON c.card_id = t.card_id
               JOIN account a  ON a.acc_id  = c.acc_id
               WHERE a.customer_id = ? AND t.tran_type = 'Withdrawal'
                 AND t.tran_status = 'Success' AND substr(t.tran_date, 1, 10) = ?""",
            (customer_id, today),
        ).fetchone()["total"]

    def _overdraft_in_use(self, customer_id):
        return self.conn.execute(
            """SELECT COALESCE(SUM(credit_acc), 0) AS total FROM credit_history
               WHERE customer_id = ? AND credit_type = 'Overdraft'
                 AND payment_status = 'Active'""",
            (customer_id,),
        ).fetchone()["total"]

    def _state_error(self, session):
        """Re-check card, account and ATM state before every transaction."""
        row = self.conn.execute(
            """SELECT c.card_status, a.acc_status, m.ATM_status
               FROM ATM_card c JOIN account a ON a.acc_id = c.acc_id, ATM m
               WHERE c.card_id = ? AND m.ATM_ID = ?""",
            (session.card_id, session.atm_id),
        ).fetchone()
        if row["card_status"] != "Active":
            return f"Card is {row['card_status']}."
        if row["acc_status"] != "Active":
            return f"Account is {row['acc_status']}."
        if row["ATM_status"] != "Online":
            return "ATM went offline."
        return None

    def _log(self, session, tran_type, amount, status):
        self.conn.execute(
            """INSERT INTO ATM_transaction
               (card_id, ATM_ID, tran_type, amount, tran_date, tran_status)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session.card_id, session.atm_id, tran_type, amount,
             datetime.now().strftime(DATETIME_FMT), status),
        )

    def _fail(self, session, tran_type, amount, reason, score_before, risk_before):
        """Log a Failed transaction and recalculate (penalised) credit score."""
        with self.conn:
            self._log(session, tran_type, amount, "Failed")
            result = ce.update_credit_score(self.conn, session.customer_id)
        return TxResult(
            success=False, message=reason, tran_type=tran_type, amount=amount,
            balance=self._balance(session.acc_id),
            score_before=score_before, score_after=result["score"],
            risk_before=risk_before, risk_after=result["risk_level"],
        )

    # ------------------------------------------------------------------ #
    # Transactions
    # ------------------------------------------------------------------ #
    def balance_inquiry(self, session):
        score, risk = self._current_score(session.customer_id)
        error = self._state_error(session)
        if error:
            return self._fail(session, "Balance Inquiry", 0, error, score, risk)
        with self.conn:
            self._log(session, "Balance Inquiry", 0, "Success")
        return TxResult(True, "Balance retrieved.", "Balance Inquiry",
                        balance=self._balance(session.acc_id),
                        score_before=score, score_after=score,
                        risk_before=risk, risk_after=risk)

    def deposit(self, session, amount):
        amount = self._validate_amount(amount)
        if amount > MAX_DEPOSIT_PER_TRANSACTION:
            raise ValueError(f"Maximum deposit per transaction is "
                             f"{money(MAX_DEPOSIT_PER_TRANSACTION)}.")
        score_before, risk_before = self._current_score(session.customer_id)
        error = self._state_error(session)
        if error:
            return self._fail(session, "Deposit", amount, error, score_before, risk_before)

        with self.conn:
            self.conn.execute(
                "UPDATE account SET balance = ROUND(balance + ?, 2) WHERE acc_id = ?",
                (amount, session.acc_id),
            )
            self._log(session, "Deposit", amount, "Success")
            result = ce.update_credit_score(self.conn, session.customer_id)

        return TxResult(True, f"Deposit of {money(amount)} accepted.", "Deposit", amount,
                        balance=self._balance(session.acc_id),
                        score_before=score_before, score_after=result["score"],
                        risk_before=risk_before, risk_after=result["risk_level"])

    def withdrawal_info(self, session):
        score, risk = self._current_score(session.customer_id)
        limit = ce.DAILY_WITHDRAWAL_LIMITS[risk]
        used = self._withdrawn_today(session.customer_id)
        in_use = self._overdraft_in_use(session.customer_id)
        eligible = risk in ce.OVERDRAFT_ELIGIBLE_RISK
        return {
            "score": score, "risk_level": risk,
            "balance": self._balance(session.acc_id),
            "daily_limit": limit, "withdrawn_today": used,
            "remaining_today": max(limit - used, 0.0),
            "overdraft_eligible": eligible,
            "overdraft_in_use": in_use,
            "overdraft_available": max(ce.OVERDRAFT_LIMIT - in_use, 0.0) if eligible else 0.0,
        }

    def withdraw(self, session, amount):
        amount = self._validate_amount(amount)
        score_before, risk_before = self._current_score(session.customer_id)

        def fail(reason):
            return self._fail(session, "Withdrawal", amount, reason, score_before, risk_before)

        error = self._state_error(session)
        if error:
            return fail(error)

        limit = ce.DAILY_WITHDRAWAL_LIMITS[risk_before]
        used = self._withdrawn_today(session.customer_id)
        if used + amount > limit:
            return fail(
                f"Daily withdrawal limit exceeded. {risk_before}-risk limit is "
                f"{money(limit)}; already withdrawn today {money(used)}; "
                f"remaining {money(max(limit - used, 0))}."
            )

        balance = self._balance(session.acc_id)
        overdraft = 0.0
        if amount > balance:
            shortfall = round(amount - balance, 2)
            if risk_before not in ce.OVERDRAFT_ELIGIBLE_RISK:
                return fail(
                    f"Insufficient funds (balance {money(balance)}). Smart overdraft "
                    f"is only available to Low-risk customers."
                )
            available = ce.OVERDRAFT_LIMIT - self._overdraft_in_use(session.customer_id)
            if shortfall > available + 1e-9:
                return fail(
                    f"Insufficient funds. Required overdraft {money(shortfall)} exceeds "
                    f"your available overdraft of {money(max(available, 0))}."
                )
            overdraft = shortfall

        with self.conn:
            new_balance = 0.0 if overdraft else round(balance - amount, 2)
            self.conn.execute(
                "UPDATE account SET balance = ? WHERE acc_id = ?",
                (new_balance, session.acc_id),
            )
            if overdraft:
                self.conn.execute(
                    """INSERT INTO credit_history
                       (customer_id, credit_type, credit_acc, payment_status)
                       VALUES (?, 'Overdraft', ?, 'Active')""",
                    (session.customer_id, overdraft),
                )
            self._log(session, "Withdrawal", amount, "Success")
            result = ce.update_credit_score(self.conn, session.customer_id)

        message = f"Please take your cash: {money(amount)}."
        if overdraft:
            message += (f" Smart overdraft of {money(overdraft)} approved and recorded "
                        f"as an Active credit - repay it via 'Repay Credit / Loan'.")
        return TxResult(True, message, "Withdrawal", amount,
                        balance=self._balance(session.acc_id),
                        score_before=score_before, score_after=result["score"],
                        risk_before=risk_before, risk_after=result["risk_level"],
                        overdraft_used=overdraft)

    def get_active_credits(self, session):
        return self.conn.execute(
            """SELECT * FROM credit_history
               WHERE customer_id = ? AND payment_status = 'Active'
               ORDER BY history_id""",
            (session.customer_id,),
        ).fetchall()

    def repay_credit(self, session, history_id, amount=None):
        """Repay an Active credit_history record (full repayment if amount is None)."""
        record = self.conn.execute(
            "SELECT * FROM credit_history WHERE history_id = ? AND customer_id = ?",
            (history_id, session.customer_id),
        ).fetchone()
        if record is None or record["payment_status"] != "Active":
            raise ValueError("No active credit record with that ID.")

        outstanding = round(record["credit_acc"], 2)
        amount = outstanding if amount is None else self._validate_amount(amount)
        amount = min(amount, outstanding)
        score_before, risk_before = self._current_score(session.customer_id)

        error = self._state_error(session)
        if error:
            return self._fail(session, "Repayment", amount, error, score_before, risk_before)

        balance = self._balance(session.acc_id)
        if amount > balance:
            return self._fail(
                session, "Repayment", amount,
                f"Insufficient balance ({money(balance)}) to repay {money(amount)}.",
                score_before, risk_before,
            )

        remaining = round(outstanding - amount, 2)
        with self.conn:
            self.conn.execute(
                "UPDATE account SET balance = ROUND(balance - ?, 2) WHERE acc_id = ?",
                (amount, session.acc_id),
            )
            if remaining <= 0:
                self.conn.execute(
                    "UPDATE credit_history SET payment_status = 'Paid' WHERE history_id = ?",
                    (history_id,),
                )
            else:
                self.conn.execute(
                    "UPDATE credit_history SET credit_acc = ? WHERE history_id = ?",
                    (remaining, history_id),
                )
            self._log(session, "Repayment", amount, "Success")
            result = ce.update_credit_score(self.conn, session.customer_id)

        if remaining <= 0:
            message = (f"{record['credit_type']} #{history_id} fully repaid "
                       f"({money(amount)}). Status updated to 'Paid'.")
        else:
            message = (f"Partial repayment of {money(amount)} applied to "
                       f"{record['credit_type']} #{history_id}. "
                       f"Outstanding: {money(remaining)}.")
        return TxResult(True, message, "Repayment", amount,
                        balance=self._balance(session.acc_id),
                        score_before=score_before, score_after=result["score"],
                        risk_before=risk_before, risk_after=result["risk_level"])

    # ------------------------------------------------------------------ #
    # Information
    # ------------------------------------------------------------------ #
    def credit_profile(self, session):
        cid = session.customer_id
        info = self.withdrawal_info(session)
        info.update({
            "breakdown": ce.calculate_score(self.conn, cid),
            "latest": ce.get_latest_assessment(self.conn, cid),
            "assessments": ce.get_assessment_history(self.conn, cid, 5),
            "credit_records": self.conn.execute(
                """SELECT * FROM credit_history WHERE customer_id = ?
                   ORDER BY CASE payment_status WHEN 'Active' THEN 0 ELSE 1 END,
                            history_id""",
                (cid,),
            ).fetchall(),
        })
        return info

    def mini_statement(self, session, limit=10):
        return self.conn.execute(
            """SELECT t.*, m.ATM_location FROM ATM_transaction t
               JOIN ATM m ON m.ATM_ID = t.ATM_ID
               WHERE t.card_id = ? ORDER BY t.tran_date DESC, t.tran_id DESC LIMIT ?""",
            (session.card_id, limit),
        ).fetchall()

    def change_pin(self, session, old_pin, new_pin):
        stored = self.conn.execute(
            "SELECT pin FROM ATM_card WHERE card_id = ?", (session.card_id,)
        ).fetchone()["pin"]
        if not hmac.compare_digest(hash_pin(session.card_num, old_pin), stored):
            raise ValueError("Current PIN is incorrect.")
        if not (new_pin.isdigit() and len(new_pin) == 4):
            raise ValueError("New PIN must be exactly 4 digits.")
        if new_pin == old_pin:
            raise ValueError("New PIN must be different from the current PIN.")
        with self.conn:
            self.conn.execute(
                "UPDATE ATM_card SET pin = ? WHERE card_id = ?",
                (hash_pin(session.card_num, new_pin), session.card_id),
            )
            log_audit(
                self.conn,
                actor=f"Cardholder #{session.customer_id}",
                action="PIN_CHANGED",
                target=mask_card(session.card_num),
                details=f"{session.customer_name} updated ATM PIN securely (SHA-256 salted hash).",
            )

    # ------------------------------------------------------------------ #
    # DFD Processes 1.0 & 2.0: Customer, Account & ATM Card Onboarding
    # ------------------------------------------------------------------ #
    def onboard_customer(
        self,
        first_name,
        last_name,
        ssn,
        dob="1995-01-01",
        zone="Central Zone",
        phone="+20-100-000-0000",
        email="",
        acc_type="Checking",
        initial_balance=1000.0,
        pin="1234",
        actor="Bank Admin",
    ):
        """Register a new customer, open an account, issue a 16-digit ATM card, and score them."""
        fn = (first_name or "").strip()
        ln = (last_name or "").strip()
        ssn_clean = (ssn or "").strip()
        pin_clean = (pin or "").strip()
        if not fn or not ln:
            raise ValueError("First name and last name are required.")
        if len(ssn_clean) < 5:
            raise ValueError("National ID / SSN must be at least 5 characters.")
        if not (pin_clean.isdigit() and len(pin_clean) == 4):
            raise ValueError("Initial ATM PIN must be exactly 4 digits.")
        if acc_type not in ("Checking", "Savings"):
            raise ValueError("Account type must be Checking or Savings.")
        bal = round(float(initial_balance), 2)
        if not math.isfinite(bal) or bal < 0:
            raise ValueError("Initial balance must be zero or greater.")

        dup = self.conn.execute("SELECT ID FROM customer WHERE SSN = ?", (ssn_clean,)).fetchone()
        if dup is not None:
            raise ValueError(f"A customer with SSN / National ID '{ssn_clean}' already exists.")

        today_dt = datetime.now()
        today_str = today_dt.strftime(DATE_FMT)
        expiry_str = (today_dt + timedelta(days=365 * 4)).strftime(DATE_FMT)

        max_acc = self.conn.execute("SELECT COALESCE(MAX(acc_id), 0) FROM account").fetchone()[0] + 1
        acc_number = f"ACC-{100000 + max_acc}"
        while self.conn.execute("SELECT 1 FROM account WHERE acc_number = ?", (acc_number,)).fetchone():
            max_acc += 1
            acc_number = f"ACC-{100000 + max_acc}"

        seq = self.conn.execute("SELECT COALESCE(MAX(card_id), 0) FROM ATM_card").fetchone()[0] + 1
        card_num = f"40009000{seq:08d}"
        while self.conn.execute("SELECT 1 FROM ATM_card WHERE card_num = ?", (card_num,)).fetchone():
            seq += 1
            card_num = f"40009000{seq:08d}"

        email_clean = (email or "").strip() or f"{fn.lower()}.{ln.lower()}@nationalbank.eg"
        with self.conn:
            cur = self.conn.execute(
                """INSERT INTO customer (SSN, F_name, L_name, DOB, street, zone, phone, email)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (ssn_clean, fn, ln, dob, "Main Branch Onboarding", zone or "Central Zone", phone or "", email_clean),
            )
            cid = cur.lastrowid

            acc_cur = self.conn.execute(
                """INSERT INTO account (customer_id, acc_number, acc_type, balance, acc_status, opening_date)
                   VALUES (?, ?, ?, ?, 'Active', ?)""",
                (cid, acc_number, acc_type, bal, today_str),
            )
            acc_id = acc_cur.lastrowid

            self.conn.execute(
                """INSERT INTO ATM_card (acc_id, card_num, pin, card_status, issue_date, expiry_date)
                   VALUES (?, ?, ?, 'Active', ?, ?)""",
                (acc_id, card_num, hash_pin(card_num, pin_clean), today_str, expiry_str),
            )

            insert_financial_profile(
                self.conn,
                cid,
                {
                    "occupation": "Professional",
                    "age": 30,
                    "annual_income": max(24000.0, bal * 12.0),
                    "monthly_inhand_salary": max(2000.0, bal),
                    "num_bank_accounts": 1,
                    "num_credit_card": 1,
                    "interest_rate": 10,
                    "num_of_loan": 0,
                    "type_of_loan": "Not Specified",
                    "delay_from_due_date": 0,
                    "num_of_delayed_payment": 0,
                    "changed_credit_limit": 2.0,
                    "num_credit_inquiries": 1,
                    "credit_mix": "Standard",
                    "outstanding_debt": 0.0,
                    "credit_utilization_ratio": 25.0,
                    "credit_history_age_months": 36.0,
                    "payment_of_min_amount": "No",
                    "total_emi_per_month": 0.0,
                    "amount_invested_monthly": 150.0,
                    "payment_behaviour": "Low_spent_Medium_value_payments",
                    "monthly_balance": min(1500.0, max(250.0, bal * 0.25)),
                },
                data_source="Branch Onboarding",
            )
            score_res = ce.update_credit_score(self.conn, cid)
            log_audit(
                self.conn,
                actor=actor,
                action="CUSTOMER_ONBOARD",
                target=f"Customer #{cid} ({fn} {ln})",
                details=f"Opened {acc_type} {acc_number} (${money(bal)}), issued card {mask_card(card_num)}, initial I-Score {score_res['score']} ({score_res['risk_level']} Risk).",
            )

        return {
            "customer_id": cid,
            "customer_name": f"{fn} {ln}",
            "acc_number": acc_number,
            "card_num": card_num,
            "masked_card": mask_card(card_num),
            "expiry_date": expiry_str,
            "credit_score": score_res["score"],
            "risk_level": score_res["risk_level"],
        }

    def list_audit_logs(self, limit=100):
        ensure_audit_table(self.conn)
        return self.conn.execute(
            "SELECT * FROM audit_log ORDER BY audit_id DESC LIMIT ?", (limit,)
        ).fetchall()
