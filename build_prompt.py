# Builds the credit-decision prompt for one blocked order. Fact-gathering
# and null-handling logic is unchanged from the original — only the
# templating and output mechanism changed: this now returns a
# ChatPromptTemplate + a chain that forces the model to return a
# CreditDecision object instead of free text we'd have to parse ourselves.

import customer_lookup as cl
from langchain_core.prompts import ChatPromptTemplate

from schemas import CreditDecision

DECISION_PROMPT = ChatPromptTemplate.from_template("""\
You are a credit analyst deciding whether to RELEASE or HOLD a blocked sales order.

Customer: {name} ({customer_id}), {industry} industry, {country}.
Customer since: {customer_since}. Payment terms: {payment_terms}. Internal risk class: {risk_class}.

{limit_text}

Open items ageing (as of order date {order_date}):
  {ageing_text}

Disputed items: {disputes_text}

Payment history: {behavior_text}

{other_holds_text}

New order: {order_id}, value ${order_value:,.0f}, requested delivery {requested_delivery_date}.{exposure_after_text}
Order was blocked for reason: {block_type}.

Should this order be RELEASED or HELD?""")


def build_context(customer_id: str, order: dict) -> dict:
    """Gathers every fact the prompt needs and returns them as a flat dict
    ready to feed into DECISION_PROMPT. Same fact-gathering and null
    handling as the original build_prompt — only the output shape changed."""
    identity = cl.who_is(customer_id)
    if identity is None:
        raise ValueError(f"No customer record found for {customer_id} — cannot build a prompt.")

    limit = cl.credit_limit(customer_id)
    exposure = cl.current_exposure(customer_id)
    ageing = cl.open_items_ageing(customer_id, order["order_date"])
    behavior = cl.payment_behavior(customer_id)
    orders_on_hold = cl.blocked_orders_for(customer_id)

    if limit is None or exposure is None:
        limit_text = "No credit limit or exposure record found for this customer — treat as unassessed, not as low-risk."
        exposure_after_text = ""
    else:
        exposure_after = exposure + order["order_value"]
        limit_text = f"Credit limit: ${limit:,.0f}\nCurrent exposure: ${exposure:,.0f}"
        exposure_after_text = f"\nIf released, exposure would become ${exposure_after:,.0f} against a limit of ${limit:,.0f}."

    buckets = ageing["buckets"]
    ageing_text = (
        f"Current: ${buckets['current']:,.0f}\n"
        f"  30 days: ${buckets['30']:,.0f}\n"
        f"  60 days: ${buckets['60']:,.0f}\n"
        f"  90+ days: ${buckets['90+']:,.0f}"
    )
    disputes_text = (
        "; ".join(f"${d['amount']:.0f} disputed ({d['reason']})" for d in ageing["disputes"])
        if ageing["disputes"] else "None."
    )

    if behavior is None:
        behavior_text = "No payment history on file — this customer has no track record to judge by. Do not assume good or bad behaviour; treat this as a real gap in the evidence."
    else:
        behavior_text = (
            f"{behavior['invoice_count']} historical invoices. "
            f"Average {behavior['avg_days_late']:.1f} days relative to due date (positive = late). "
            f"{behavior['pct_paid_late']:.0f}% paid late. Worst case: {behavior['worst_days_late']} days late."
        )

    other_holds = [o for o in orders_on_hold if o["order_id"] != order["order_id"]]
    other_holds_text = (
        f"{len(other_holds)} other order(s) also currently on hold for this customer."
        if other_holds else "No other orders currently on hold for this customer."
    )

    return {
        "name": identity["name"],
        "customer_id": customer_id,
        "industry": identity["industry"],
        "country": identity["country"],
        "customer_since": identity["customer_since"],
        "payment_terms": identity["payment_terms"],
        "risk_class": identity["risk_class"],
        "limit_text": limit_text,
        "exposure_after_text": exposure_after_text,
        "order_date": order["order_date"].date(),
        "ageing_text": ageing_text,
        "disputes_text": disputes_text,
        "behavior_text": behavior_text,
        "other_holds_text": other_holds_text,
        "order_id": order["order_id"],
        "order_value": order["order_value"],
        "requested_delivery_date": order["requested_delivery_date"].date(),
        "block_type": order["block_type"],
    }


def build_chain(llm):
    """DECISION_PROMPT piped into the model with output forced into a
    CreditDecision (point 4: structured output instead of text parsing).
    Usage: build_chain(llm).invoke(build_context(customer_id, order))
    For batch_decisions.py: build_chain(llm).batch([build_context(...) for order in ...])"""
    return DECISION_PROMPT | llm.with_structured_output(CreditDecision)