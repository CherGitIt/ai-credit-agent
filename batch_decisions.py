# Runs a decision for every blocked order and saves results to CSV.
# Updated to use build_prompt's structured chain (real decision/confidence/
# reason columns instead of one text blob) and LCEL's .batch() to run
# requests concurrently instead of one-by-one in a Python loop.

import pandas as pd

import ai_core as ai
import customer_lookup as cl
from build_prompt import build_chain, build_context
from langchain_adapter import AICoreClaudeChat

DEPLOYMENT_ID = "da553be0bd4b88ef"
MAX_CONCURRENCY = 5


def main():
    creds = ai.load_credentials()
    access_token = ai.get_access_token(creds)
    # See decide.py's comment: structured tool-call output needs more room
    # than the old free-text reply did, or it truncates before "reason".
    llm = AICoreClaudeChat(creds=creds, access_token=access_token, deployment_id=DEPLOYMENT_ID, max_tokens=400)
    chain = build_chain(llm)

    orders = [row.to_dict() for _, row in cl.blocked_orders.iterrows()]
    contexts = [build_context(o["customer_id"], o) for o in orders]

    decisions = chain.batch(contexts, config={"max_concurrency": MAX_CONCURRENCY})

    results = []
    for order, decision in zip(orders, decisions):
        print(f"--- {order['order_id']} (customer {order['customer_id']}) ---")
        print(f"Decision: {decision.decision}, Confidence: {decision.confidence}")
        print(f"Reason: {decision.reason}\n")

        results.append({
            "order_id": order["order_id"],
            "customer_id": order["customer_id"],
            "decision": decision.decision,
            "confidence": decision.confidence,
            "reason": decision.reason,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv("decisions_output.csv", index=False)
    print("Saved all decisions to decisions_output.csv")


if __name__ == "__main__":
    main()