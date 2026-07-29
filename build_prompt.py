import customer_lookup as cl


def build_prompt(customer_id: str, order: dict) -> str:
    identity = cl.who_is(customer_id)
    if identity is None:
        raise ValueError(f"No customer record found for {customer_id} — cannot build a prompt.")

    limit = cl.credit_limit(customer_id)
    exposure = cl.current_exposure(customer_id)
    ageing = cl.open_items_ageing(customer_id, order["order_date"])
    behavior = cl.payment_behavior(customer_id)
    orders_on_hold = cl.blocked_orders_for(customer_id)

    # --- Handle each "unknown" case explicitly, rather than letting it
    # silently look like good news to the model. ---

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

    prompt = f"""You are a credit analyst deciding whether to RELEASE or HOLD a blocked sales order.

Customer: {identity['name']} ({customer_id}), {identity['industry']} industry, {identity['country']}.
Customer since: {identity['customer_since']}. Payment terms: {identity['payment_terms']}. Internal risk class: {identity['risk_class']}.

{limit_text}

Open items ageing (as of order date {order['order_date'].date()}):
  {ageing_text}

Disputed items: {disputes_text}

Payment history: {behavior_text}

{other_holds_text}

New order: {order['order_id']}, value ${order['order_value']:,.0f}, requested delivery {order['requested_delivery_date'].date()}.{exposure_after_text}
Order was blocked for reason: {order['block_type']}.

Should this order be RELEASED or HELD? Reply in this exact format:
Decision: <RELEASE or HOLD>
Confidence: <High, Medium, or Low>
Reason: <one or two sentences>"""

    return prompt