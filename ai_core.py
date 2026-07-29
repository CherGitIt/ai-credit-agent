import json
import requests

CREDENTIALS_PATH = "credentials/AICORE_GLOBAL.json"


def load_credentials(path: str = CREDENTIALS_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def get_access_token(creds: dict) -> str:
    token_resp = requests.post(
        f"{creds['url']}/oauth/token",
        data={"grant_type": "client_credentials"},
        auth=(creds["clientid"], creds["clientsecret"])
    )
    token_resp.raise_for_status()
    return token_resp.json()["access_token"]


def ask_claude(
    prompt: str,
    creds: dict,
    access_token: str,
    deployment_id: str,
    max_tokens: int = 512,
) -> str:
    response = requests.post(
        f"{creds['serviceurls']['AI_API_URL']}/v2/inference/deployments/{deployment_id}/invoke",
        headers={
            "Authorization": f"Bearer {access_token}",
            "AI-Resource-Group": "default",
            "Content-Type": "application/json"
        },
        json={
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}]
        }
    )
    response.raise_for_status()
    return response.json()["content"][0]["text"]


def invoke_with_tools(
    messages: list,
    creds: dict,
    access_token: str,
    deployment_id: str,
    tools: list,
    max_tokens: int = 512,
) -> dict:
    """Like ask_claude, but returns the full raw response instead of just
    the text — needed so the caller can see whether the model asked to use
    a tool (stop_reason == 'tool_use') and inspect which one."""
    response = requests.post(
        f"{creds['serviceurls']['AI_API_URL']}/v2/inference/deployments/{deployment_id}/invoke",
        headers={
            "Authorization": f"Bearer {access_token}",
            "AI-Resource-Group": "default",
            "Content-Type": "application/json"
        },
        json={
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "tools": tools,
            "messages": messages
        }
    )
    response.raise_for_status()
    return response.json()


def list_deployments(creds: dict, access_token: str) -> list:
    list_resp = requests.get(
        f"{creds['serviceurls']['AI_API_URL']}/v2/lm/deployments",
        headers={
            "Authorization": f"Bearer {access_token}",
            "AI-Resource-Group": "default"
        }
    )
    list_resp.raise_for_status()
    return list_resp.json()["resources"]


def print_deployments_table(deployments: list) -> None:
    id_w, model_w, status_w, scenario_w = 18, 30, 10, 16
    header = f"{'DEPLOYMENT ID':<{id_w}} {'MODEL':<{model_w}} {'STATUS':<{status_w}} {'SCENARIO':<{scenario_w}}"
    print(header)
    print("-" * len(header))

    for d in deployments:
        dep_id = d.get("id", "")
        status = d.get("status", "")
        scenario = d.get("scenarioId", "")
        model_info = d.get("details", {}).get("resources", {}).get("backend_details", {}).get("model", {})
        model_name = model_info.get("name", "-")
        print(f"{dep_id:<{id_w}} {model_name:<{model_w}} {status:<{status_w}} {scenario:<{scenario_w}}")