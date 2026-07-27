import ai_core as ai

DEPLOYMENT_ID = "da553be0bd4b88ef"

prompt = """Summarize this. When a customer places an order, 
the system checks if they already owe too much money. If so, the order is held until 
someone reviews it — nothing ships until a decision is made.

Today, a person on the credit team makes that call by checking how much the customer owes, 
how much is overdue, their typical payment speed, and any open disputes. They then decide 
whether to release or hold the order.

This is painful because: most orders are routine, but the few that need real judgement 
get buried under them, and every day an order sits on hold costs the customer wait time 
and the company revenue.

The system already auto-releases orders that fit simple rules (e.g. very small amounts), 
but can't handle ambiguous cases. That's the gap being filled."""

creds = ai.load_credentials()
access_token = ai.get_access_token(creds)

reply = ai.ask_claude(prompt, creds, access_token, DEPLOYMENT_ID)
print("Reply:", reply)
print()

deployments = ai.list_deployments(creds, access_token)
ai.print_deployments_table(deployments)