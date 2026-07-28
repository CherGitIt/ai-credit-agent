import ai_core as ai

DEPLOYMENT_ID = "da553be0bd4b88ef"

prompt = """
Customer: Meridian Hardware Co. Credit limit: $10,000. 
Current exposure: $2,400. 
Open items: none overdue — all current. 
Ageing: $2,400 current, $0 in 30/60/90+. 
Payment history: always pays within terms, average 28 days. 
No disputes on file. 
New order: $1,800.

Customer: Ferro Industrial Supplies. Credit limit: $20,000. 
Current exposure: $15,200. 
Open items: one invoice overdue. 
Ageing: $14,100 current, $1,100 at 30 days. 
Payment history: on time for two years, but the last three invoices 
have each cleared slightly later than the one before. 
No disputes. 
New order: $6,500.

ABCDEFG is a dive shop that sells diving equipment.

Should these orders be released or hold? 
Reply with a decision, a confidence and a short reason.
"""

creds = ai.load_credentials()
access_token = ai.get_access_token(creds)

reply = ai.ask_claude(prompt, creds, access_token, DEPLOYMENT_ID)
print("Reply:", reply)
print()

# deployments = ai.list_deployments(creds, access_token)
# ai.print_deployments_table(deployments)