# Multi-Tool Generative AI Agent

A from-scratch Python agent that uses an LLM (Groq or Gemini) to *decide*
which tools to call — weather, a calculator, and Tavily web search — and
chains the results into a final answer.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create your env file and add API keys
copy .env.example .env
#    edit .env: set GROQ_API_KEY or GEMINI_API_KEY, and TAVILY_API_KEY

# 3. Run it
python main.py
```

Try prompts like:
- `What's the weather in Tokyo?`
- `Calculate (145 * 37) + sqrt(144)`
- `Search the web for the latest price of Bitcoin`

## Switching providers

Edit `.env`:

```ini
AGENT_PROVIDER=groq     # or gemini
# AGENT_MODEL=gemini-2.0-flash   # optional override
```

## Project layout

```
agent/
  core.py         # the agent loop (the "brain")
  providers.py    # Groq + Gemini behind one interface
  tools/
    registry.py   # @tool decorator + auto schema generation
    calculator.py # safe arithmetic evaluator (ast-based, no eval)
    weather.py    # Open-Meteo (free, no key)
    search.py     # Tavily web search (needs TAVILY_API_KEY)
main.py           # interactive CLI
```

## How it works

1. **Register tools** — `@tool()` wraps a function and inspects its
   signature/docstring to build an OpenAI-style JSON schema describing it
   to the LLM.
2. **Agent loop** (`core.py`) — sends the conversation plus all tool
   schemas to the LLM. The LLM replies with *either* a final answer
   *or* a request to call one or more tools.
3. **Execute** — if it's a tool call, the agent runs the real function,
   appends the result to the conversation, and loops back.
4. **Repeat** — until the LLM produces plain text (or max iterations).

Because `providers.py` normalizes both vendors to OpenAI's message
format, the loop itself never knows whether it's talking to Groq or
Gemini.

## Adding your own tool

Drop a new file in `agent/tools/` and register it:

```python
from .registry import tool

@tool()
def get_time(timezone: str) -> str:
    """Return the current time for a given timezone (e.g. 'UTC', 'Asia/Tokyo')."""
    ...
```

It's picked up automatically on import.
