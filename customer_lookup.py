# Loads customer/credit/order data and exposes lookup functions used by
# main.py, decide.py, agent_decide.py, and batch_decisions.py. Which dataset
# gets loaded is controlled by DEFAULT_DATASET below ("A" or "B") — edit
# that line and re-run to switch. A CREDIT_DATA_SET environment variable,
# if set, overrides it (handy for scripting later, but not required).

import argparse
import os

import pandas as pd

DEFAULT_DATASET = "B"  # <-- change to "A" to switch datasets, then re-run

DATASET = os.environ.get("CREDIT_DATA_SET", DEFAULT_DATASET).strip().upper()
DATA_DIR = f"Resources/Set {DATASET}"
PREFIX = f"set_{DATASET.lower()}"

customers = pd.read_csv(f"{DATA_DIR}/{PREFIX}_customers.csv")
credit_master = pd.read_csv(f"{DATA_DIR}/{PREFIX}_credit_master.csv")
credit_bureau = pd.read_csv(f"{DATA_DIR}/{PREFIX}_credit_bureau.csv")
open_items = pd.read_csv(f"{DATA_DIR}/{PREFIX}_open_items.csv", parse_dates=["invoice_date", "due_date"])
payment_history = pd.read_csv(f"{DATA_DIR}/{PREFIX}_payment_history.csv", parse_dates=["due_date", "cleared_date"])
blocked_orders = pd.read_csv(f"{DATA_DIR}/{PREFIX}_blocked_orders.csv", parse_dates=["order_date", "requested_delivery_date"])


def _first_match(df, customer_id):
    rows = df[df["customer_id"] == customer_id]
    return None if rows.empty else rows.iloc[0]


def who_is(customer_id: str):
    """Identity. None if the customer doesn't exist at all."""
    row = _first_match(customers, customer_id)
    if row is None:
        return None
    return {
        "customer_id": customer_id,
        "name": row["name"],
        "industry": row["industry"],
        "country": row["country"],
        "customer_since": row["created_on"],
        "risk_class": row["risk_class"],
        "payment_terms": row["payment_terms"],
    }


def credit_limit(customer_id: str):
    """Credit limit. None (not 0) if there's no record — missing data isn't zero risk."""
    row = _first_match(credit_master, customer_id)
    return None if row is None else float(row["credit_limit"])


def current_exposure(customer_id: str):
    """Current exposure. None (not 0) if there's no record."""
    row = _first_match(credit_master, customer_id)
    return None if row is None else float(row["current_exposure"])


def open_items_ageing(customer_id: str, as_of):
    """Unpaid items by age bucket. Always real numbers, never None —
    'nothing owed' is a known fact, not a gap in the data."""
    items = open_items[open_items["customer_id"] == customer_id].copy()
    buckets = {"current": 0.0, "30": 0.0, "60": 0.0, "90+": 0.0}
    disputes = []

    if not items.empty:
        items["days_overdue"] = (as_of - items["due_date"]).dt.days
        for _, row in items.iterrows():
            d = row["days_overdue"]
            bucket = "current" if d <= 0 else "30" if d <= 30 else "60" if d <= 60 else "90+"
            buckets[bucket] += row["amount"]
            if row["disputed_flag"] == "Y":
                reason = row["dispute_reason"] if pd.notna(row["dispute_reason"]) else "unspecified"
                disputes.append({"amount": float(row["amount"]), "reason": reason})

    return {"buckets": buckets, "disputes": disputes}


def payment_behavior(customer_id: str):
    """Payment track record. None if there's no history — a blank record
    must never look like a perfect one."""
    hist = payment_history[payment_history["customer_id"] == customer_id].copy()
    if hist.empty:
        return None

    hist["days_late"] = (hist["cleared_date"] - hist["due_date"]).dt.days
    return {
        "invoice_count": len(hist),
        "avg_days_late": float(hist["days_late"].mean()),
        "pct_paid_late": float((hist["days_late"] > 0).mean() * 100),
        "worst_days_late": int(hist["days_late"].max()),
    }


def blocked_orders_for(customer_id: str):
    """Orders on hold. Empty list (not None) if there are none — a known fact."""
    return blocked_orders[blocked_orders["customer_id"] == customer_id].to_dict("records")


def find_blocked_order(order_id: str):
    """One specific blocked order by order_id. None if it doesn't exist."""
    matches = blocked_orders[blocked_orders["order_id"] == order_id]
    return None if matches.empty else matches.iloc[0].to_dict()


def full_profile(customer_id: str, as_of=None):
    """All six answers for one customer, bundled together."""
    as_of = as_of or pd.Timestamp.today()
    return {
        "who_is": who_is(customer_id),
        "credit_limit": credit_limit(customer_id),
        "current_exposure": current_exposure(customer_id),
        "open_items_ageing": open_items_ageing(customer_id, as_of),
        "payment_behavior": payment_behavior(customer_id),
        "blocked_orders_for": blocked_orders_for(customer_id),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Look up one customer's credit profile.")
    parser.add_argument("customer_id", nargs="?", default="C10011")
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args()

    as_of = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today()
    print(f"--- Profile for {args.customer_id} (as of {as_of.date()}, dataset {DATASET}) ---")
    for key, value in full_profile(args.customer_id, as_of).items():
        print(f"{key}: {value}")