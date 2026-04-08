#!/usr/bin/env python3
"""
Compactor — 4-stage context compaction for long-running agent sessions.
Local-first, no external API calls. Inspired by compact-middleware
(https://github.com/emanueleielo/compact-middleware).

Stages:
  1. Collapse  — merge consecutive same-role messages
  2. Truncate  — shorten old tool outputs to summaries
  3. Microcompact — strip whitespace, redundant formatting, noise
  4. Summarize — condense old turns into a summary (via local LLM)

Usage:
  from compactor import compact
  messages = compact(messages, max_tokens=100000, model="ollama/gemma3:27b")

Location: /Users/jens/.membrane/compactor.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from model_router import ModelRouter, generate_local

# --- Token estimation ---

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English, ~3 for mixed."""
    return len(text) // 3


def messages_tokens(messages: list[dict]) -> int:
    """Estimate total tokens across all messages."""
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += estimate_tokens(json.dumps(part))
                else:
                    total += estimate_tokens(str(part))
        else:
            total += estimate_tokens(str(content))
    return total


# --- Stage 1: Collapse ---

def collapse(messages: list[dict]) -> list[dict]:
    """Merge consecutive messages with the same role."""
    if not messages:
        return messages

    collapsed = [messages[0].copy()]
    for msg in messages[1:]:
        if msg["role"] == collapsed[-1]["role"] and msg["role"] != "tool":
            # Merge content
            prev = collapsed[-1].get("content", "")
            curr = msg.get("content", "")
            if isinstance(prev, str) and isinstance(curr, str):
                collapsed[-1]["content"] = prev + "\n" + curr
            else:
                collapsed.append(msg.copy())
        else:
            collapsed.append(msg.copy())

    return collapsed


# --- Stage 2: Truncate ---

TRUNCATE_MARKERS = [
    "```", "tool_result", "file_content", "<output>", "search_results",
]

def truncate(messages: list[dict], keep_recent: int = 5, max_output_chars: int = 500) -> list[dict]:
    """Shorten tool outputs in older messages, keep recent ones intact."""
    if len(messages) <= keep_recent:
        return messages

    result = []
    for i, msg in enumerate(messages):
        is_recent = i >= len(messages) - keep_recent

        if is_recent:
            result.append(msg.copy())
            continue

        content = msg.get("content", "")
        if not isinstance(content, str):
            result.append(msg.copy())
            continue

        # Truncate long tool outputs
        if len(content) > max_output_chars and any(m in content.lower() for m in TRUNCATE_MARKERS):
            truncated = content[:max_output_chars]
            # Find a clean break point
            last_newline = truncated.rfind("\n")
            if last_newline > max_output_chars // 2:
                truncated = truncated[:last_newline]
            truncated += f"\n[... truncated, was {len(content)} chars]"
            new_msg = msg.copy()
            new_msg["content"] = truncated
            result.append(new_msg)
        else:
            result.append(msg.copy())

    return result


# --- Stage 3: Microcompact ---

def microcompact(messages: list[dict]) -> list[dict]:
    """Strip noise: excess whitespace, empty lines, redundant formatting."""
    result = []
    for msg in messages:
        new_msg = msg.copy()
        content = new_msg.get("content", "")
        if isinstance(content, str):
            # Collapse multiple blank lines
            content = re.sub(r"\n{3,}", "\n\n", content)
            # Collapse multiple spaces
            content = re.sub(r"  +", " ", content)
            # Strip trailing whitespace per line
            content = "\n".join(line.rstrip() for line in content.split("\n"))
            # Strip leading/trailing
            content = content.strip()
            new_msg["content"] = content
        result.append(new_msg)
    return result


# --- Stage 4: Summarize ---

def summarize(messages: list[dict], keep_recent: int = 5, model: str = None) -> list[dict]:
    """Condense older messages into a summary using a local LLM."""
    if len(messages) <= keep_recent + 1:
        return messages

    old_messages = messages[:-keep_recent]
    recent_messages = messages[-keep_recent:]

    # Build text from old messages
    old_text = ""
    for msg in old_messages:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if isinstance(content, str):
            old_text += f"[{role}]: {content[:300]}\n"

    if not old_text.strip():
        return messages

    # Route to local model
    if not model:
        try:
            router = ModelRouter()
            router.health.update()
            model = router.route("archival")
        except Exception:
            model = "ollama/gemma3:27b"

    prompt = f"""Summarize this conversation history in 3-5 bullet points.
Keep: key decisions, action items, important context.
Drop: greetings, repeated information, tool output details.

CONVERSATION:
{old_text[:3000]}

SUMMARY (bullet points only):"""

    summary = generate_local(model, prompt, options={"temperature": 0.1, "num_predict": 500})
    if not summary:
        # Fallback: just keep truncated old messages
        return messages

    summary = summary.replace("```json", "").replace("```", "").strip()

    summary_msg = {
        "role": "system",
        "content": f"[Compacted conversation summary]\n{summary}"
    }

    return [summary_msg] + recent_messages


# --- Main compact function ---

def compact(
    messages: list[dict],
    max_tokens: int = 100000,
    keep_recent: int = 5,
    max_output_chars: int = 500,
    model: str = None,
    stages: list[str] = None,
) -> dict:
    """
    Run compaction pipeline. Returns dict with compacted messages and stats.

    stages: list of stages to run. Default: all four.
             ["collapse", "truncate", "microcompact", "summarize"]
    """
    if stages is None:
        stages = ["collapse", "truncate", "microcompact", "summarize"]

    original_tokens = messages_tokens(messages)
    original_count = len(messages)
    result = list(messages)
    applied = []

    # Stage 1: Collapse
    if "collapse" in stages:
        result = collapse(result)
        if len(result) < original_count:
            applied.append("collapse")

    # Stage 2: Truncate
    if "truncate" in stages:
        before = messages_tokens(result)
        result = truncate(result, keep_recent=keep_recent, max_output_chars=max_output_chars)
        if messages_tokens(result) < before:
            applied.append("truncate")

    # Stage 3: Microcompact
    if "microcompact" in stages:
        before = messages_tokens(result)
        result = microcompact(result)
        if messages_tokens(result) < before:
            applied.append("microcompact")

    # Check if we need stage 4
    current_tokens = messages_tokens(result)
    if "summarize" in stages and current_tokens > max_tokens:
        before_count = len(result)
        result = summarize(result, keep_recent=keep_recent, model=model)
        if len(result) < before_count:
            applied.append("summarize")

    final_tokens = messages_tokens(result)

    return {
        "messages": result,
        "original_tokens": original_tokens,
        "final_tokens": final_tokens,
        "tokens_saved": original_tokens - final_tokens,
        "compression_ratio": 1 - (final_tokens / original_tokens) if original_tokens > 0 else 0,
        "stages_applied": applied,
        "original_count": original_count,
        "final_count": len(result),
    }


# --- CLI ---

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        # Demo with sample messages
        demo_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What's the weather?"},
            {"role": "assistant", "content": "Let me check that for you."},
            {"role": "tool", "content": "```\n" + "Weather data...\n" * 100 + "```"},
            {"role": "assistant", "content": "The weather in Cologne is 15°C and sunny."},
            {"role": "user", "content": "Thanks! Now check my calendar."},
            {"role": "assistant", "content": "Sure, checking your calendar."},
            {"role": "tool", "content": "```\n" + "Calendar entries...\n" * 50 + "```"},
            {"role": "assistant", "content": "You have 3 meetings today."},
            {"role": "user", "content": "What about tomorrow?"},
            {"role": "assistant", "content": "Tomorrow you have 1 meeting at 10am."},
        ]

        print("Compactor Demo")
        print("=" * 50)
        result = compact(demo_messages, max_tokens=500, stages=["collapse", "truncate", "microcompact"])
        print(f"Messages: {result['original_count']} → {result['final_count']}")
        print(f"Tokens: {result['original_tokens']} → {result['final_tokens']}")
        print(f"Saved: {result['tokens_saved']} ({result['compression_ratio']:.0%})")
        print(f"Stages: {', '.join(result['stages_applied'])}")

    elif len(sys.argv) > 1 and sys.argv[1] == "--file":
        if len(sys.argv) < 3:
            print("Usage: compactor.py --file <messages.jsonl>")
            sys.exit(1)
        messages = []
        for line in Path(sys.argv[2]).read_text().strip().split("\n"):
            messages.append(json.loads(line))
        result = compact(messages)
        print(f"Messages: {result['original_count']} → {result['final_count']}")
        print(f"Tokens: {result['original_tokens']} → {result['final_tokens']}")
        print(f"Saved: {result['tokens_saved']} ({result['compression_ratio']:.0%})")
        print(f"Stages: {', '.join(result['stages_applied'])}")

    else:
        print("Usage: compactor.py [--demo | --file <messages.jsonl>]")
