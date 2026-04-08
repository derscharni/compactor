# Compactor

4-stage context compaction for long-running AI agent sessions. Local-first — no external API calls required for stages 1-3. Stage 4 summarizes via a local LLM.

## The Problem

Long agent sessions accumulate context: tool outputs, repeated information, verbose formatting. The context window fills up, costs increase, and eventually the agent forgets early conversation. Most compaction tools require external API calls or framework dependencies.

Compactor runs locally with zero dependencies beyond Python. It reduces context size through four progressive stages — only calling a local LLM when simpler methods aren't enough.

## Stages

| Stage | Name | What it does | Cost |
|---|---|---|---|
| 1 | **Collapse** | Merge consecutive same-role messages | Free |
| 2 | **Truncate** | Shorten old tool outputs, keep recent ones intact | Free |
| 3 | **Microcompact** | Strip excess whitespace, blank lines, redundant formatting | Free |
| 4 | **Summarize** | Condense old turns into bullet-point summary via local LLM | Local LLM call |

Stages run in order. Stage 4 only triggers if the context still exceeds the token limit after stages 1-3.

## Usage

### As a library

```python
from compactor import compact

result = compact(
    messages,
    max_tokens=100000,      # trigger summarize above this
    keep_recent=5,          # always keep last N messages verbatim
    max_output_chars=500,   # truncate tool outputs older than keep_recent
)

print(f"Saved {result['tokens_saved']} tokens ({result['compression_ratio']:.0%})")
compressed_messages = result["messages"]
```

### Selective stages

```python
# Only run free stages (no LLM call)
result = compact(messages, stages=["collapse", "truncate", "microcompact"])

# Only summarize
result = compact(messages, stages=["summarize"], model="ollama/gemma3:27b")
```

### CLI

```bash
# Demo with sample data
python3 compactor.py --demo

# Compact a JSONL messages file
python3 compactor.py --file conversation.jsonl
```

## Local LLM

Stage 4 (Summarize) uses a local model via [Ollama](https://ollama.com). Default: routes through a model router if available, falls back to `ollama/gemma3:27b`.

No data leaves your machine. No API keys needed.

## Return format

```python
{
    "messages": [...],           # compacted message list
    "original_tokens": 50000,   # estimated tokens before
    "final_tokens": 12000,      # estimated tokens after
    "tokens_saved": 38000,
    "compression_ratio": 0.76,  # 76% reduction
    "stages_applied": ["collapse", "truncate", "microcompact"],
    "original_count": 47,       # messages before
    "final_count": 23,          # messages after
}
```

## Acknowledgments

Inspired by [compact-middleware](https://github.com/emanueleielo/compact-middleware) which implements a similar cascade for the DeepAgents framework. Compactor is a standalone reimplementation with no framework dependencies, designed for local-first agent architectures.

## License

MIT

---

*by [Jens Scharnetzki](https://www.linkedin.com/in/scharnetzki/)*
