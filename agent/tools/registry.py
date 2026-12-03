"""Tool registry.

The @tool decorator turns any plain Python function into a tool the LLM
can call. It inspects the function's signature + docstring and builds an
OpenAI-style JSON schema describing the tool to the model.
"""

import inspect

# name -> {"schema": {...}, "func": callable}
TOOLS = {}


def _map_type(annotation):
    if annotation is inspect.Parameter.empty:
        return "string"
    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    if annotation is bool:
        return "boolean"
    return "string"


def tool(name=None, description=None):
    def deco(fn):
        sig = inspect.signature(fn)
        properties = {}
        required = []
        for pname, param in sig.parameters.items():
            properties[pname] = {
                "type": _map_type(param.annotation),
                "description": "",
            }
            if param.default is inspect.Parameter.empty:
                required.append(pname)

        schema = {
            "type": "function",
            "function": {
                "name": name or fn.__name__,
                "description": (description or (fn.__doc__ or "")).strip(),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }
        TOOLS[name or fn.__name__] = {"schema": schema, "func": fn}
        return fn

    return deco
