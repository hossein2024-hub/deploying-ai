from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, BadRequestError

from assignment_chat.guardrails import guardrail_response
from assignment_chat.prompts import system_prompt
from assignment_chat.services_api import weather_brief
from assignment_chat.services_semantic import course_semantic_answer
from assignment_chat.services_study import build_study_path
from utils.logger import get_logger


_logs = get_logger(__name__)
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
load_dotenv(Path(__file__).resolve().parents[1] / ".secrets", override=True)

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_GATEWAY_BASE_URL = "https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1"
PERSONALITY = (
    "Speak like a practical Toronto lab TA: warm, direct, and technical. "
    "Use short checklists and concrete next steps."
)

TOOLS = [
    {
        "type": "function",
        "name": "get_weather_brief",
        "description": "Get current weather for a city using an external API.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. Toronto"}
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "query_course_materials",
        "description": "Answer a question by semantically searching course lab content.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Question about course content"}
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "build_course_study_path",
        "description": "Create a structured weekly study path grounded in specific labs/slides.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {"type": "string"},
                "level": {
                    "type": "string",
                    "description": "beginner, intermediate, or advanced",
                },
                "weekly_hours": {"type": "integer"},
            },
            "required": ["topic", "level", "weekly_hours"],
            "additionalProperties": False,
        },
    },
]


def _runtime_tools() -> list[dict]:
    """Combine function tools with built-in tools (web search + optional MCP)."""
    tools = list(TOOLS)

    # Built-in web search tool.
    tools.append({"type": "web_search_preview"})

    # Optional MCP server connection (configure MCP_URL in .secrets/.env).
    mcp_url = os.getenv("MCP_URL", "").strip()
    if mcp_url:
        tools.append(
            {
                "type": "mcp",
                "server_label": "assignment_mcp_server",
                "server_description": (
                    "MCP server for assignment chat. "
                    "Use it when the user explicitly asks for MCP-backed actions."
                ),
                "server_url": mcp_url,
                "require_approval": "never",
            }
        )
    return tools


def _is_tool_disabled_error(error: BadRequestError, tool_name: str) -> bool:
    text = str(error).lower()
    return tool_name.lower() in text and "disabled" in text


def _is_mcp_runtime_error(error: Exception) -> bool:
    text = str(error).lower()
    return "mcp server" in text or "external_connector_error" in text or "tool list" in text


def _create_response_with_tool_fallback(
    client: OpenAI,
    *,
    model: str,
    instructions: str,
    tools: list[dict],
    input_payload,
):
    adjusted_tools = list(tools)
    for _ in range(3):
        try:
            return client.responses.create(
                model=model,
                instructions=instructions,
                tools=adjusted_tools,
                input=input_payload,
            )
        except BadRequestError as error:
            if _is_tool_disabled_error(error, "web_search_preview"):
                adjusted_tools = [t for t in adjusted_tools if t.get("type") != "web_search_preview"]
                continue
            if _is_tool_disabled_error(error, "mcp"):
                adjusted_tools = [t for t in adjusted_tools if t.get("type") != "mcp"]
                continue
            raise
        except Exception as error:
            # If MCP endpoint is unavailable/misconfigured, degrade gracefully.
            if _is_mcp_runtime_error(error):
                adjusted_tools = [t for t in adjusted_tools if t.get("type") != "mcp"]
                continue
            raise
    # Final attempt, let any exception propagate.
    return client.responses.create(
        model=model,
        instructions=instructions,
        tools=adjusted_tools,
        input=input_payload,
    )


def _sanitize_history(history: list[dict]) -> list[dict]:
    clean = []
    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in {"user", "assistant"} and isinstance(content, str):
            clean.append({"role": role, "content": content})
    return clean


def _memory_note(history: list[dict], keep_turns: int = 8) -> tuple[str, list[dict]]:
    if len(history) <= keep_turns:
        return "", history

    old = history[:-keep_turns]
    recent = history[-keep_turns:]

    # Lightweight context compression for long chats.
    user_points = [m["content"].strip().replace("\n", " ")[:120] for m in old if m["role"] == "user"]
    user_points = [point for point in user_points if point]
    snippet = "; ".join(user_points[-5:]) if user_points else "No earlier user points captured."
    return f"Earlier user goals: {snippet}", recent


def _run_tool(name: str, arguments: dict) -> str:
    if name == "get_weather_brief":
        return weather_brief(**arguments)
    if name == "query_course_materials":
        return course_semantic_answer(**arguments)
    if name == "build_course_study_path":
        return build_study_path(**arguments)
    return "Tool not implemented."


def _build_openai_client() -> tuple[OpenAI | None, str | None]:
    """Build an OpenAI client in either direct mode or course gateway mode."""
    gateway_key = os.getenv("API_GATEWAY_KEY", "").strip()
    configured_base_url = (
        os.getenv("OPENAI_BASE_URL", "").strip() or os.getenv("API_GATEWAY_URL", "").strip()
    )

    if gateway_key:
        base_url = configured_base_url or DEFAULT_GATEWAY_BASE_URL
        api_key = os.getenv("OPENAI_API_KEY", "").strip() or "any value"
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            default_headers={"x-api-key": gateway_key},
        )
        return client, None

    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_api_key:
        return None, (
            "Missing credentials. Set either:\n"
            "1) `OPENAI_API_KEY=<real_key>` for direct OpenAI access, or\n"
            "2) `API_GATEWAY_KEY=<key>` (and optional `OPENAI_BASE_URL`) for the course gateway."
        )
    if openai_api_key.lower() in {"any_value", "your_key", "<your_key>", "<api_key>"}:
        return None, (
            "OPENAI_API_KEY is a placeholder. "
            "Use a real OpenAI key, or configure API gateway mode with API_GATEWAY_KEY."
        )

    return OpenAI(api_key=openai_api_key), None


def assignment_chat(message: str, history: list[dict] | None = None) -> str:
    history = history or []
    blocked = guardrail_response(message)
    if blocked:
        return blocked

    client, credential_error = _build_openai_client()
    if credential_error:
        return credential_error

    clean_history = _sanitize_history(history)
    note, recent_history = _memory_note(clean_history, keep_turns=8)

    instructions = system_prompt(PERSONALITY, memory_note=note)
    conversation_input = recent_history + [{"role": "user", "content": message}]
    runtime_tools = _runtime_tools()

    response = _create_response_with_tool_fallback(
        client,
        model=OPENAI_MODEL,
        instructions=instructions,
        tools=runtime_tools,
        input_payload=conversation_input,
    )

    for _ in range(3):
        function_calls = [item for item in response.output if item.type == "function_call"]
        if not function_calls:
            break

        conversation_input += response.output
        for call in function_calls:
            args = json.loads(call.arguments)
            _logs.info("Tool call: %s args=%s", call.name, args)
            tool_result = _run_tool(call.name, args)
            conversation_input.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps({"result": tool_result}),
                }
            )

        response = _create_response_with_tool_fallback(
            client,
            model=OPENAI_MODEL,
            instructions=instructions,
            tools=runtime_tools,
            input_payload=conversation_input,
        )

    return response.output_text
