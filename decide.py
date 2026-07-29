import argparse
import ai_core as ai
import customer_lookup as cl
import display
from build_prompt import build_prompt

DEPLOYMENT_ID = "da553be0bd4b88ef"


def decide(order_id: str, customer_id: str | None, show_facts: bool):
    order = cl.find_blocked_order(order_id)
    if order is None:
        print(f"No blocked order found with order_id '{order_id}'. Check the order number and try again.")
        return
    if customer_id and order["customer_id"] != customer_id:
        print(f"Note: order {order_id} belongs to {order['customer_id']}, not {customer_id}. Using {order['customer_id']}.")
    customer_id = order["customer_id"]

    if cl.who_is(customer_id) is None:
        print(f"No customer found with customer_id '{customer_id}'. Check the customer number and try again.")
        return

    if show_facts:
        display.print_order_details(customer_id, order)
        print()

    creds = ai.load_credentials()
    access_token = ai.get_access_token(creds)
    prompt = build_prompt(customer_id, order)
    reply = ai.ask_claude(prompt, creds, access_token, DEPLOYMENT_ID, max_tokens=150)

    display.print_decision(reply)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get a RELEASE/HOLD decision for one blocked order. This is the only single-order script that calls the model.")
    parser.add_argument("--order", required=True, help="Order ID, e.g. SO0700010")
    parser.add_argument("--customer", default=None, help="Optional customer ID to cross-check against the order.")
    parser.add_argument("--facts", action="store_true", help="Also print the underlying facts before the decision.")
    args = parser.parse_args()

    decide(
        args.order.strip().upper(),
        args.customer.strip().upper() if args.customer else None,
        args.facts,
    )