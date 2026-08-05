# Lets the model investigate a customer and decide on blocked orders itself,
# calling tools as it goes. Same CLI and behaviour as before, but the
# hand-rolled round-by-round tool loop, manual JSON tool schemas, and
# manual tool_result formatting are now handled by LangGraph's prebuilt
# ReAct agent, and the final answer is a structured CreditDecision /
# CreditDecisions object instead of free text.

import argparse

import pandas as pd
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

import ai_core as ai
import customer_lookup as cl
from langchain_adapter import AICoreClaudeChat
from schemas import CreditDecision, CreditDecisions

DEPLOYMENT_ID = "da553be0bd4b88ef"
MAX_ROUNDS = 8  # -> passed as recursion_limit below


# --- Tools: thin wrappers around customer_lookup.py. @tool generates the
# JSON schema the model sees from the type hints + docstring, so the
# hand-written TOOLS list from the old version is gone. ---

@tool
def who_is(customer_id: str) -> dict | None:
    """Returns the customer's identity: name, industry, country, customer-since
    date, internal risk class, and payment terms. Returns null if the
    customer_id does not exist."""
    return cl.who_is(customer_id)


@tool
def credit_limit(customer_id: str) -> float | None:
    """Returns the customer's credit limit as a number. Returns null (not 0)
    if there is no credit record on file — a missing record must not be
    read as zero risk."""
    return cl.credit_limit(customer_id)


@tool
def current_exposure(customer_id: str) -> float | None:
    """Returns how much the customer currently owes, including unbilled
    orders. Returns null (not 0) if there is no credit record on file."""
    return cl.current_exposure(customer_id)


@tool
def open_items_ageing(customer_id: str, as_of: str | None = None) -> dict:
    """Returns the customer's unpaid invoices grouped into current/30/60/90+
    day buckets, plus any disputed items. Real zeros mean the customer
    genuinely owes nothing overdue — this is never null. Optionally takes
    as_of (YYYY-MM-DD, e.g. an order's order_date) to age against; defaults
    to today if not given."""
    as_of_ts = pd.Timestamp(as_of) if as_of else pd.Timestamp.today()
    result = cl.open_items_ageing(customer_id, as_of_ts)
    result["buckets"] = {k: float(v) for k, v in result["buckets"].items()}
    return result


@tool
def payment_behavior(customer_id: str) -> dict | None:
    """Returns the customer's payment track record: number of invoices,
    average days late, percent paid late, worst case days late. Returns
    null if there is no payment history at all — treat null as unproven,
    never as a good or clean record."""
    return cl.payment_behavior(customer_id)


@tool
def blocked_orders_for(customer_id: str) -> list:
    """Returns a list of every order currently on hold for this customer,
    with each order's id, value, block reason, and dates. Use this to
    discover what's on hold when you haven't been given a specific order.
    An empty list means nothing is on hold — this is never null."""
    orders = cl.blocked_orders_for(customer_id)
    for o in orders:
        o["order_date"] = o["order_date"].date().isoformat()
        o["requested_delivery_date"] = o["requested_delivery_date"].date().isoformat()
    return orders


TOOLS = [who_is, credit_limit, current_exposure, open_items_ageing, payment_behavior, blocked_orders_for]


def run_agent_with_logging(agent, intro: str, recursion_limit: int):
    """Streams the agent graph step by step instead of just invoking it, so
    we can print each round the same way the old hand-rolled loop did:
    what the model said, which tool it called with what args, and what came
    back. Returns the final structured_response once the graph finishes."""
    round_num = 0
    structured_response = None

    for step in agent.stream(
        {"messages": [("user", intro)]},
        config={"recursion_limit": recursion_limit},
        stream_mode="updates",
    ):
        for node_name, node_output in step.items():
            if node_name == "agent":
                round_num += 1
                msg = node_output["messages"][-1]
                if msg.content:
                    print(f"[round {round_num}] Model says: {msg.content}")
                for tc in (msg.tool_calls or []):
                    print(f"[round {round_num}] Model asked for: {tc['name']}({tc['args']})")
            elif node_name == "tools":
                for msg in node_output["messages"]:
                    print(f"[round {round_num}] Answer: {msg.content}")
            elif node_name == "generate_structured_response":
                structured_response = node_output["structured_response"]

    return structured_response


def run(order_id: str | None, customer_id: str | None):
    if order_id is None and customer_id is None:
        print("Please provide --order, or --customer.")
        return

    creds = ai.load_credentials()
    access_token = ai.get_access_token(creds)
    llm = AICoreClaudeChat(creds=creds, access_token=access_token, deployment_id=DEPLOYMENT_ID, max_tokens=1000)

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
            "do not have to use every tool."
        )

        agent = create_react_agent(llm, TOOLS, response_format=CreditDecision)
        decision: CreditDecision = run_agent_with_logging(agent, intro, recursion_limit=MAX_ROUNDS * 2)
        print(f"\n--- Decision for {order['order_id']} ---")
        print(decision.model_dump_json(indent=2))

    else:
        if cl.who_is(customer_id) is None:
            print(f"No customer found with customer_id '{customer_id}'.")
            return

        intro = (
            f"Customer_id {customer_id}.\n\n"
            "You are a credit analyst. This customer may have one or more orders "
            "on hold. Use the available tools to find out what's blocked and "
            "investigate whatever you need before deciding. Return one decision "
            "per blocked order, with its order_id set. If there are no blocked "
            "orders, return an empty decisions list."
        )

        agent = create_react_agent(llm, TOOLS, response_format=CreditDecisions)
        decisions: CreditDecisions = run_agent_with_logging(agent, intro, recursion_limit=MAX_ROUNDS * 2)
        if not decisions.decisions:
            print("No blocked orders.")
        else:
            for d in decisions.decisions:
                print(f"\n--- Decision for {d.order_id} ---")
                print(d.model_dump_json(indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Let the model investigate and decide on blocked orders itself, calling tools as it goes.")
    parser.add_argument("--order", default=None, help="Order ID, e.g. SO0700010")
    parser.add_argument("--customer", default=None, help="Customer ID, e.g. C10011 — the model discovers and decides on all their blocked orders itself.")
    args = parser.parse_args()

    run(
        args.order.strip().upper() if args.order else None,
        args.customer.strip().upper() if args.customer else None,
    )