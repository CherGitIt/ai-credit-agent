import argparse
import customer_lookup as cl
import display

# This file deliberately never imports ai_core — it can look things up,
# but it can never trigger a model call. For a decision, use decide.py.


def show_order(order_id: str, customer_id: str | None):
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

    display.print_order_details(customer_id, order)


def show_customer(customer_id: str):
    if cl.who_is(customer_id) is None:
        print(f"No customer found with customer_id '{customer_id}'. Check the customer number and try again.")
        return
    display.print_customer_profile(customer_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Look up a customer or a blocked order. Never calls the model — use decide.py for a decision.")
    parser.add_argument("--customer", default=None, help="Customer ID, e.g. C10011")
    parser.add_argument("--order", default=None, help="Order ID, e.g. SO0700010")
    args = parser.parse_args()

    customer_id = args.customer.strip().upper() if args.customer else None
    order_id = args.order.strip().upper() if args.order else None

    if order_id:
        show_order(order_id, customer_id)
    elif customer_id:
        show_customer(customer_id)
    else:
        print("Please provide --customer (to look up a customer) or --order (to look up a blocked order).")