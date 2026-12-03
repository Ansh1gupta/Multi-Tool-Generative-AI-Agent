"""LLM provider abstraction.

Internal message format = OpenAI chat format (a list of dicts with
role/content/tool_calls/tool_call_id). Each provider converts to/from its
own native wire format, so the agent loop in core.py never cares which
vendor is underneath.

Normalized tool call: ToolCall(id, name, arguments_dict)
"""

import json
import os
from abc import ABC, abstractmethod


class ToolCall:
    def __init__(self, id, name, arguments):
        self.id = id
        self.name = name
        self.arguments = arguments  # dict


class ChatResult:
    def __init__(self, text=None, tool_calls=None):
        self.text = text                      # final answer, or None
        self.tool_calls = tool_calls or []    # list[ToolCall]


class BaseProvider(ABC):
    def __init__(self, model, api_key):
        self.model = model
        self.api_key = api_key

    @abstractmethod
    def chat(self, messages, tools):
        """messages: OpenAI-format list. tools: OpenAI tool schemas.
        Returns a ChatResult (text OR tool_calls)."""


class GroqProvider(BaseProvider):
    """Groq speaks the OpenAI chat-completions protocol, so we use the
    openai SDK pointed at Groq's endpoint."""

    DEFAULT_MODEL = "openai/gpt-oss-120b"

    def __init__(self, model=None, api_key=None):
        super().__init__(model or self.DEFAULT_MODEL, api_key or os.getenv("GROQ_API_KEY"))
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.groq.com/openai/v1",
            )
        return self._client

    def chat(self, messages, tools):
        # OpenAI tool messages don't accept a "name" field; strip it.
        clean = []
        for m in messages:
            if m["role"] == "tool":
                clean.append({
                    "role": "tool",
                    "tool_call_id": m["tool_call_id"],
                    "content": m["content"],
                })
            else:
                clean.append(dict(m))

        kwargs = {"model": self.model, "messages": clean}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = self._get_client().chat.completions.create(**kwargs)
        msg = resp.choices[0].message

        if msg.tool_calls:
            tcs = [
                ToolCall(tc.id, tc.function.name, json.loads(tc.function.arguments))
                for tc in msg.tool_calls
            ]
            return ChatResult(tool_calls=tcs)
        return ChatResult(text=msg.content)


class GeminiProvider(BaseProvider):
    """Gemini uses a different wire format (contents/parts + function
    declarations), so we translate OpenAI-style messages to it."""

    DEFAULT_MODEL = "gemini-2.0-flash"

    def __init__(self, model=None, api_key=None):
        super().__init__(model or self.DEFAULT_MODEL, api_key or os.getenv("GEMINI_API_KEY"))

    def chat(self, messages, tools):
        from google.genai import types

        system_text = "\n".join(
            m["content"] for m in messages if m["role"] == "system"
        )
        contents = self._to_contents([m for m in messages if m["role"] != "system"])

        config_kwargs = {}
        if system_text:
            config_kwargs["system_instruction"] = system_text
        if tools:
            config_kwargs["tools"] = [
                types.Tool(function_declarations=[self._to_fn(t) for t in tools])
            ]

        client = self._client()
        resp = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(**config_kwargs),
        )

        parts = resp.candidates[0].content.parts
        fcs = [p.function_call for p in parts if p.function_call]
        if fcs:
            tcs = [
                ToolCall(fc.name, fc.name, dict(fc.args or {}))
                for fc in fcs
            ]
            return ChatResult(tool_calls=tcs)

        text = "".join(p.text for p in parts if p.text)
        return ChatResult(text=text)

    def _client(self):
        from google import genai
        return genai.Client(api_key=self.api_key)

    def _to_fn(self, tool_schema):
        from google.genai import types
        fn = tool_schema["function"]
        return types.FunctionDeclaration(
            name=fn["name"],
            description=fn.get("description", ""),
            parameters=fn.get("parameters"),
        )

    def _to_contents(self, messages):
        """Convert OpenAI-format messages to Gemini contents, merging
        consecutive tool results into one user message of functionResponses."""
        contents = []
        i = 0
        while i < len(messages):
            m = messages[i]

            if m["role"] == "tool":
                parts = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    parts.append({
                        "function_response": {
                            "name": tm["name"],
                            "response": {"result": tm["content"]},
                        }
                    })
                    i += 1
                contents.append({"role": "user", "parts": parts})
                continue

            if m["role"] == "assistant":
                parts = []
                if m.get("content"):
                    parts.append({"text": m["content"]})
                for tc in m.get("tool_calls", []):
                    parts.append({
                        "function_call": {
                            "name": tc["function"]["name"],
                            "args": json.loads(tc["function"]["arguments"]),
                        }
                    })
                contents.append({"role": "model", "parts": parts})
            else:  # user
                contents.append({"role": "user", "parts": [{"text": m["content"]}]})

            i += 1
        return contents
