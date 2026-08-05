# Wraps the SAP AI Core (GenAI Hub) proxied Claude deployment as a LangChain
# BaseChatModel. LangChain's built-in ChatAnthropic assumes a direct
# Anthropic/Bedrock endpoint with its own auth, which doesn't match this
# OAuth + custom-proxy setup, so this translates between LangChain's
# message/tool format and the Anthropic-shaped payload the deployment
# already expects (same shape as ai_core.py's invoke_with_tools).
#
# NOTE: request/response shape assumed here mirrors what ai_core.py already
# sends and receives. If SAP's proxy diverges from raw Anthropic Messages
# API format anywhere (e.g. how "system" or "tool_choice" are accepted),
# adjust _generate accordingly — verify against one real response before
# relying on this for anything production-facing.

from typing import Any, List, Optional, Sequence, Union

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import BaseModel


def _tool_to_anthropic_schema(t) -> dict:
    """bind_tools() receives different shapes depending on the caller:
    BaseTool instances (from @tool-decorated functions, e.g. agent_decide.py's
    tools) and raw pydantic model classes (from with_structured_output, e.g.
    CreditDecision — that's what build_prompt.py's build_chain triggers).
    Both need converting to Anthropic's {name, description, input_schema}
    tool shape; anything else falls back to LangChain's own converter."""
    if isinstance(t, BaseTool):
        schema = t.args_schema.model_json_schema() if t.args_schema else {"type": "object", "properties": {}}
        schema.pop("title", None)
        return {"name": t.name, "description": t.description or "", "input_schema": schema}
    if isinstance(t, type) and issubclass(t, BaseModel):
        schema = t.model_json_schema()
        name = schema.pop("title", t.__name__)
        return {"name": name, "description": (t.__doc__ or "").strip(), "input_schema": schema}
    if isinstance(t, dict):
        return t
    from langchain_core.utils.function_calling import convert_to_anthropic_tool
    return convert_to_anthropic_tool(t)


def _lc_messages_to_anthropic(messages: List[BaseMessage]) -> tuple[Optional[str], list[dict]]:
    """Returns (system_prompt, anthropic_style_messages)."""
    system = None
    out = []
    for m in messages:
        if isinstance(m, SystemMessage):
            system = m.content
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, ToolMessage):
            out.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": str(m.content),
                }],
            })
        elif isinstance(m, AIMessage):
            blocks = []
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for tc in (m.tool_calls or []):
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
            out.append({"role": "assistant", "content": blocks})
        else:
            raise ValueError(f"Unsupported message type: {type(m)}")
    return system, out


def _anthropic_response_to_aimessage(response: dict) -> AIMessage:
    text_parts, tool_calls = [], []
    for block in response["content"]:
        if block["type"] == "text":
            text_parts.append(block["text"])
        elif block["type"] == "tool_use":
            tool_calls.append({"name": block["name"], "args": block["input"], "id": block["id"]})
    return AIMessage(content="\n".join(text_parts), tool_calls=tool_calls)


class AICoreClaudeChat(BaseChatModel):
    """Chat model backed by a Claude deployment behind SAP AI Core's GenAI
    Hub proxy. Drop-in for anywhere LangChain/LangGraph wants a chat model:
    agents, LCEL chains, with_structured_output, etc."""

    creds: dict
    access_token: str
    deployment_id: str
    max_tokens: int = 1000

    @property
    def _llm_type(self) -> str:
        return "aicore-claude"

    def bind_tools(
        self,
        tools: Sequence[Union[BaseTool, dict]],
        *,
        tool_choice: Optional[Union[str, dict]] = None,
        **kwargs: Any,
    ):
        formatted = [_tool_to_anthropic_schema(t) for t in tools]
        choice = None
        if tool_choice == "any":
            choice = {"type": "any"}
        elif isinstance(tool_choice, str):
            choice = {"type": "tool", "name": tool_choice}
        elif isinstance(tool_choice, dict):
            choice = tool_choice
        return self.bind(tools=formatted, tool_choice=choice)

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system, anthropic_messages = _lc_messages_to_anthropic(messages)

        # This deployment rejects assistant-message prefill — the message
        # list must end on "user". LangGraph's structured-output step (and
        # potentially other callers) can hand us a history that ends on the
        # model's own prior answer, so patch that here rather than in every
        # caller.
        if anthropic_messages and anthropic_messages[-1]["role"] == "assistant":
            anthropic_messages.append({
                "role": "user",
                "content": "Continue, following the instructions above.",
            })

        payload = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "messages": anthropic_messages,
        }
        if system:
            payload["system"] = system
        if kwargs.get("tools"):
            payload["tools"] = kwargs["tools"]
        if kwargs.get("tool_choice"):
            payload["tool_choice"] = kwargs["tool_choice"]

        response = requests.post(
            f"{self.creds['serviceurls']['AI_API_URL']}/v2/inference/deployments/{self.deployment_id}/invoke",
            headers={
                "Authorization": f"Bearer {self.access_token}",
                "AI-Resource-Group": "default",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as e:
            # raise_for_status() alone discards the response body, which is
            # exactly where the actual validation error lives (e.g. "messages:
            # roles must alternate" or a schema complaint) — surface it.
            raise requests.HTTPError(f"{e}\nResponse body: {response.text}", response=response) from None
        message = _anthropic_response_to_aimessage(response.json())
        return ChatResult(generations=[ChatGeneration(message=message)])