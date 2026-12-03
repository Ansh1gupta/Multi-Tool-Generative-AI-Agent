"""The agent loop — the 'brain' that decides when to call a tool.

Flow for each user message:
  1. Send the conversation + tool schemas to the LLM.
  2. If the LLM returns text -> that's the final answer.
  3. If the LLM returns tool call(s) -> run each tool, append the results
     to the conversation, and loop back to step 1.
  4. Stop when the LLM produces text (or we hit max iterations).
"""

import json

from . import tools  # noqa: F401  (registers built-in tools)
from .providers import GeminiProvider, GroqProvider
from .tools.registry import TOOLS

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to tools. "
    "Use a tool whenever it helps answer the user's question. "
    "Think step by step, then give a clear, friendly final answer."
)

PROVIDERS = {
    "groq": GroqProvider,
    "gemini": GeminiProvider,
}


class Agent:
    def __init__(self, provider="groq", model=None, max_iterations=8, verbose=False):
        cls = PROVIDERS[provider]
        self.provider = cls(model=model) if model else cls()
        self.max_iterations = max_iterations
        self.verbose = verbose

    def _log(self, message):
        if self.verbose:
            print(message)

    def tool_schemas(self):
        return [info["schema"] for info in TOOLS.values()]

    def execute(self, name, arguments):
        info = TOOLS.get(name)
        if info is None:
            return f"Error: unknown tool '{name}'."
        try:
            return info["func"](**arguments)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        except Exception as e:  # noqa: BLE001 - surface any tool error to the model
            return f"Error: {name} failed: {e}"

    def run(self, user_input):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ]

        for _ in range(self.max_iterations):
            result = self.provider.chat(messages, self.tool_schemas())

            if result.text is not None:
                return result.text

            if not result.tool_calls:
                return "Sorry, I couldn't produce a response."

            # One assistant message carrying all requested tool calls...
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in result.tool_calls
                ],
            })

            # ...followed by one tool-result message per call.
            for tc in result.tool_calls:
                self._log(f"  [tool] {tc.name}({json.dumps(tc.arguments)})")
                output = self.execute(tc.name, tc.arguments)
                self._log(f"  [result] {output}")
                messages.append({
                    "role": "tool",
                    "name": tc.name,
                    "tool_call_id": tc.id,
                    "content": output,
                })

        return "I stopped because I reached the maximum number of steps."
