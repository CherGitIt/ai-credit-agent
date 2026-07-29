import argparse
import json
import pandas as pd

import ai_core as ai
import customer_lookup as cl

DEPLOYMENT_ID = "da553be0bd4b88ef"
MAX_ROUNDS = 8

# --- Tool descriptions, sent to the model so it knows these six functions
# exist and what each one is for. Every tool only needs customer_id, except
# open_items_ageing which also takes an optional as_of date — needed because
# the model, not our code, decides which order's date it's aging against. ---

TOOLS = [
    {
        "name": "who_is",
        "description": "Returns the customer's identity: name, industry, country, customer-since date, internal risk class, and payment terms. Returns null if the customer_id does not exist.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "credit_limit",
        "description": "Returns the customer's credit limit as a number. Returns null (not 0) if there is no credit record on file — a missing record must not be read as zero risk.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "current_exposure",
        "description": "Returns how much the customer currently owes, including unbilled orders. Returns null (not 0) if there is no credit record on file.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "open_items_ageing",
        "description": "Returns the customer's unpaid invoices grouped into current/30/60/90+ day buckets, plus any disputed items. Real zeros mean the customer genuinely owes nothing overdue — this is never null. Optionally takes as_of (a date, e.g. an order's order_date) to age against — defaults to today if not given.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "as_of": {"type": "string", "description": "Optional date (YYYY-MM-DD) to age open items against, e.g. a specific order's date."},
            },
            "required": ["customer_id"],
        },
    },
    {
        "name": "payment_behavior",
        "description": "Returns the customer's payment track record: number of invoices, average days late, percent paid late, worst case days late. Returns null if there is no payment history at all — treat null as unproven, never as a good or clean record.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "blocked_orders_for",
        "description": "Returns a list of every order currently on hold for this customer, with each order's id, value, block reason, and dates. Use this to discover what's on hold when you haven't been given a specific order. An empty list means nothing is on hold — this is never null.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string"}},
            "required": ["customer_id"],
        },
    },
]


def _jsonable(value):
    """Recursively convert pandas Timestamps (not JSON-serializable) to strings."""
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    return value


def call_tool(name: str, tool_input: dict):
    customer_id = tool_input.get("customer_id")
    if name == "who_is":
        result = cl.who_is(customer_id)
    elif name == "credit_limit":
        result = cl.credit_limit(customer_id)
    elif name == "current_exposure":
        result = cl.current_exposure(customer_id)
    elif name == "open_items_ageing":
        as_of = pd.Timestamp(tool_input["as_of"]) if tool_input.get("as_of") else pd.Timestamp.today()
        result = cl.open_items_ageing(customer_id, as_of)
    elif name == "payment_behavior":
        result = cl.payment_behavior(customer_id)
    elif name == "blocked_orders_for":
        result = cl.blocked_orders_for(customer_id)
    else:
        result = {"error": f"Unknown tool '{name}'"}
    return _jsonable(result)


def run_agent_loop(intro: str, creds, access_token):
    """Runs the tool-calling loop until the model gives a final answer or MAX_ROUNDS is hit."""
    messages = [{"role": "user", "content": intro}]

    for round_num in range(1, MAX_ROUNDS + 1):
        response = ai.invoke_with_tools(messages, creds, access_token, DEPLOYMENT_ID, TOOLS, max_tokens=1000)
        content = response["content"]
        stop_reason = response["stop_reason"]

        if stop_reason != "tool_use":
            # Final answer — print it plainly, matching the old decide.py format,
            # separate from the round-by-round tool-call log above it.
            final_text = "\n".join(
                block["text"].strip() for block in content
                if block["type"] == "text" and block["text"].strip()
            )
            print(f"\n--- Final answer after {round_num} round(s) ---")
            print(final_text)
            return

        for block in content:
            if block["type"] == "text" and block["text"].strip():
                print(f"[round {round_num}] Model says: {block['text'].strip()}")

        messages.append({"role": "assistant", "content": content})

        tool_results = []
        for block in content:
            if block["type"] == "tool_use":
                print(f"[round {round_num}] Model asked for: {block['name']}({block['input']})")
                result = call_tool(block["name"], block["input"])
                print(f"[round {round_num}] Answer: {result}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": json.dumps(result),
                })
        messages.append({"role": "user", "content": tool_results})

    print(f"\nStopped after {MAX_ROUNDS} rounds without a final decision.")


def run(order_id: str | None, customer_id: str | None):
    if order_id is None and customer_id is None:
        print("Please provide --order, or --customer.")
        return

    creds = ai.load_credentials()
    access_token = ai.get_access_token(creds)

    if order_id is not None:
        order = cl.find_blocked_order(order_id)
        if order is None:
            print(f"No blocked order found with order_id '{order_id}'.")
            return
        if customer_id and order["customer_id"] != customer_id:
            print(f"Note: order {order_id} belongs to {order['customer_id']}, not {customer_id}. Using {order['customer_id']}.")

        intro = (
            f"Order {order['order_id']}, value ${order['order_value']:,.0f}, "
            f"blocked for {order['block_type']}, ordered {order['order_date'].date()}, "
            f"customer_id {order['customer_id']}.\n\n"
            "You are a credit analyst. Use the available tools to investigate this "
            "customer before deciding. Ask for whatever information you need — you "
            "do not have to use every tool.\n\n"
            "When you are ready, reply with ONLY the block below — no headings, "
            "no tables, no analysis, no commentary before or after — and do not "
            "call any more tools after giving it:\n"
            "Decision: <RELEASE or HOLD>\n"
            "Confidence: <High, Medium, or Low>\n"
            "Reason: <one or two sentences>"
        )
    else:
        if cl.who_is(customer_id) is None:
            print(f"No customer found with customer_id '{customer_id}'.")
            return

        # Nothing pre-resolved — the model has to find its own blocked
        # orders and decide what it needs from there.
        intro = (
            f"Customer_id {customer_id}.\n\n"
            "You are a credit analyst. This customer may have one or more orders "
            "on hold. Use the available tools to find out what's blocked and "
            "investigate whatever you need before deciding.\n\n"
            "When you are ready, reply with ONLY the decision block(s) below — "
            "no headings, no tables, no analysis, no commentary before or after. "
            "One block per blocked order, in exactly this format, and do not "
            "call any more tools after giving your final answer:\n"
            "Order: <order_id>\n"
            "Decision: <RELEASE or HOLD>\n"
            "Confidence: <High, Medium, or Low>\n"
            "Reason: <one or two sentences>\n"
            "(repeat for each blocked order, if there is more than one — nothing else)\n"
            "If there are no blocked orders, reply with just: No blocked orders."
        )

    run_agent_loop(intro, creds, access_token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Let the model investigate and decide on blocked orders itself, calling tools as it goes.")
    parser.add_argument("--order", default=None, help="Order ID, e.g. SO0700010")
    parser.add_argument("--customer", default=None, help="Customer ID, e.g. C10011 — the model discovers and decides on all their blocked orders itself.")
    args = parser.parse_args()

    run(
        args.order.strip().upper() if args.order else None,
        args.customer.strip().upper() if args.customer else None,
    )