"""
token_logger.py
===============
Shared LLM call logger for all Azure OpenAI requests.

Creates one JSONL log file per day inside  MCP/logs/
  logs/llm_calls_2026-04-01.jsonl

Each line is a JSON record:
{
  "timestamp":        "2026-04-01T12:34:56.789Z",
  "source":           "chat_service | mcp_server | category_router",
  "call_type":        "tool_calling | followup | confirm | expand | route | translate",
  "prompt_tokens":    123,
  "completion_tokens": 45,
  "total_tokens":     168,
  "session_total":    1024,    # cumulative across all sources (process lifetime)
  "messages_preview": "...",   # first 300 chars of request messages (sanitised)
  "response_preview": "..."    # first 300 chars of response content / tool call
}
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ── Paths ──────────────────────────────────────────────────────────────────────
_LOG_DIR = Path(__file__).parent / "logs"

# ── Process-lifetime cumulative counter (shared across all importers) ──────────
_grand_total_tokens: int = 0


def _get_log_file() -> Path:
    """Return today's log file path, creating the directory if needed."""
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return _LOG_DIR / f"llm_calls_{date_str}.jsonl"


def _truncate(text: str, limit: int = 300) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"… [{len(text) - limit} chars truncated]"


def log_llm_call(
    source: str,
    call_type: str,
    usage: dict,
    messages: list,
    response_content: Any = None,
) -> int:
    """
    Log one LLM call.  Returns the running grand total tokens.

    Args:
        source:           "chat_service" | "mcp_server" | "category_router"
        call_type:        friendly label, e.g. "tool_calling", "expand", "route"
        usage:            the 'usage' dict from the Azure response
        messages:         the list of message dicts sent to the API
        response_content: string content or tool-call dict from the response
    """
    global _grand_total_tokens

    prompt_tokens     = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total_tokens      = usage.get("total_tokens", 0)
    _grand_total_tokens += total_tokens

    # Build message preview (role + first part of content for each message)
    msg_parts = []
    for m in messages:
        role    = m.get("role", "?")
        content = str(m.get("content") or "")
        msg_parts.append(f"[{role}] {content}")
    messages_preview = _truncate("\n".join(msg_parts))

    # Build response preview
    if response_content is None:
        resp_preview = ""
    elif isinstance(response_content, str):
        resp_preview = _truncate(response_content)
    else:
        resp_preview = _truncate(json.dumps(response_content, ensure_ascii=False))

    record = {
        "timestamp":         datetime.now(timezone.utc).isoformat(),
        "source":            source,
        "call_type":         call_type,
        "prompt_tokens":     prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens":      total_tokens,
        "session_total":     _grand_total_tokens,
        "messages_preview":  messages_preview,
        "response_preview":  resp_preview,
    }

    log_file = _get_log_file()
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"[LLM Log | {source} | {call_type}] "
        f"prompt={prompt_tokens}  completion={completion_tokens}  "
        f"call={total_tokens}  grand_total={_grand_total_tokens}  "
        f"→ {log_file.name}"
    )
    return _grand_total_tokens
