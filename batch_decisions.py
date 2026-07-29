import pandas as pd
import ai_core as ai
import customer_lookup as cl
from build_prompt import build_prompt

DEPLOYMENT_ID = "da553be0bd4b88ef"


def main():
    creds = ai.load_credentials()
    access_token = ai.get_access_token(creds)

    results = []
    for _, order_row in cl.blocked_orders.iterrows():
        order = order_row.to_dict()
        prompt = build_prompt(order["customer_id"], order)
        reply = ai.ask_claude(prompt, creds, access_token, DEPLOYMENT_ID, max_tokens=150)

        print(f"--- {order['order_id']} (customer {order['customer_id']}) ---")
        print(reply)
        print()

        results.append({
            "order_id": order["order_id"],
            "customer_id": order["customer_id"],
            "reply": reply,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv("decisions_output.csv", index=False)
    print("Saved all decisions to decisions_output.csv")


if __name__ == "__main__":
    main()

    # deployments = ai.list_deployments(creds, access_token)
    # ai.print_deployments_table(deployments)