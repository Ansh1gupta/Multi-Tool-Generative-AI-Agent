"""Interactive CLI for the multi-tool agent.

Run:  python main.py            (normal)
      python main.py --verbose  (show each tool call as it happens)
"""

import argparse
import os

from dotenv import load_dotenv

from agent.core import Agent

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Multi-tool agent")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="print each tool call and its result")
    args = parser.parse_args()

    provider = os.getenv("AGENT_PROVIDER", "groq")
    model = os.getenv("AGENT_MODEL") or None

    agent = Agent(provider=provider, model=model, verbose=args.verbose)
    tool_names = ", ".join(sorted(s["function"]["name"] for s in agent.tool_schemas()))
    print(f"Multi-tool agent ready  (provider={provider}, model={agent.provider.model})")
    print(f"Available tools: {tool_names}")
    print("Type 'quit' or 'exit' to leave.\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.lower() in ("quit", "exit"):
            break
        print()
        answer = agent.run(user)
        print("Agent:", answer, "\n")


if __name__ == "__main__":
    main()
