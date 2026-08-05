# Formatting helpers, no API calls. print_customer_profile and
# print_order_details are unchanged; print_decision now takes a
# CreditDecision object (structured output) instead of a raw text reply.

import customer_lookup as cl


def print_customer_profile(customer_id: str):
    """Full picture of a customer: identity, credit position, ageing, payment
    history, and any blocked orders. No API call."""
    p = cl.full_profile(customer_id)
    identity, buckets, disputes = p["who_is"], p["open_items_ageing"]["buckets"], p["open_items_ageing"]["disputes"]

    print(f"=== Customer profile: {identity['name']} ({customer_id}) ===")
    print(f"Industry: {identity['industry']}, Country: {identity['country']}")
    print(f"Customer since: {identity['customer_since']}, Risk class: {identity['risk_class']}, Terms: {identity['payment_terms']}\n")

    if p["credit_limit"] is None:
        print("Credit limit / exposure: No record found.\n")
    else:
        print(f"Credit limit: ${p['credit_limit']:,.0f}")
        print(f"Current exposure: ${p['current_exposure']:,.0f}\n")

    print("Open items ageing:")
    for label in ["current", "30", "60", "90+"]:
        print(f"  {label}: ${buckets[label]:,.0f}")
    print("  Disputes:", "; ".join(f"${d['amount']:,.0f} ({d['reason']})" for d in disputes) or "None", "\n")

    b = p["payment_behavior"]
    if b is None:
        print("Payment history: No history on file.\n")
    else:
        print(f"Payment history: {b['invoice_count']} invoices, avg {b['avg_days_late']:.1f} days late, "
              f"{b['pct_paid_late']:.0f}% paid late, worst case {b['worst_days_late']} days late.\n")

    orders = p["blocked_orders_for"]
    if not orders:
        print("Blocked orders: None currently on hold.")
    else:
        print(f"Blocked orders: {len(orders)} on hold:")
        for o in orders:
            print(f"  {o['order_id']}: ${o['order_value']:,.0f}, {o['block_type']}, "
                  f"ordered {o['order_date'].date()}, delivery requested {o['requested_delivery_date'].date()}")
    return orders


def print_order_details(customer_id: str, order: dict):
    """Everything about one blocked order and the customer behind it — the
    same facts a decision would be based on, without asking for one. No API call."""
    identity = cl.who_is(customer_id)
    limit = cl.credit_limit(customer_id)
    exposure = cl.current_exposure(customer_id)
    ageing = cl.open_items_ageing(customer_id, order["order_date"])
    behavior = cl.payment_behavior(customer_id)

    print(f"=== Order {order['order_id']} — {identity['name']} ({customer_id}) ===")
    print(f"Value: ${order['order_value']:,.0f}, blocked for {order['block_type']}")
    print(f"Ordered: {order['order_date'].date()}, requested delivery: {order['requested_delivery_date'].date()}\n")

    if limit is None or exposure is None:
        print("Credit limit / exposure: No record found for this customer.\n")
    else:
        exposure_after = exposure + order["order_value"]
        print(f"Credit limit: ${limit:,.0f}")
        print(f"Current exposure: ${exposure:,.0f}")
        print(f"Exposure if released: ${exposure_after:,.0f}\n")

    buckets = ageing["buckets"]
    print("Open items ageing (as of order date):")
    for label in ["current", "30", "60", "90+"]:
        print(f"  {label}: ${buckets[label]:,.0f}")
    print("  Disputes:", "; ".join(f"${d['amount']:,.0f} ({d['reason']})" for d in ageing["disputes"]) or "None", "\n")

    if behavior is None:
        print("Payment history: No history on file.")
    else:
        print(f"Payment history: {behavior['invoice_count']} invoices, avg {behavior['avg_days_late']:.1f} days late, "
              f"{behavior['pct_paid_late']:.0f}% paid late, worst case {behavior['worst_days_late']} days late.")


def print_decision(decision) -> None:
    """Prints a CreditDecision (see schemas.py). Kept here so decide.py and
    batch_decisions.py can print consistently."""
    print(f"Decision: {decision.decision}")
    print(f"Confidence: {decision.confidence}")
    print(f"Reason: {decision.reason}")