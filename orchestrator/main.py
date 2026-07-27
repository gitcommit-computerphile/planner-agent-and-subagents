import asyncio
import os
import sys

from dotenv import load_dotenv
from openai import AsyncOpenAI

from .manager import decompose_prompt, synthesize
from .scheduler import run_plan


async def run(goal: str) -> None:
    load_dotenv()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY is not set (copy .env.example to .env and fill it in)")
        sys.exit(1)
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    client = AsyncOpenAI(api_key=api_key)

    print(f"Goal: {goal}\n")
    plan = await decompose_prompt(client, model, goal)

    print("Decomposed plan:")
    for t in plan.tasks:
        deps = f" (depends on: {', '.join(t.depends_on)})" if t.depends_on else ""
        print(f"  {t.id}: {t.description}{deps}")
    print()

    print("Executing:")
    results = await run_plan(client, model, plan)
    print()

    final_answer = await synthesize(client, model, goal, results)
    print("Final answer:")
    print(final_answer)


def main() -> None:
    if len(sys.argv) > 1:
        goal = " ".join(sys.argv[1:])
    else:
        goal = input("Enter your goal: ")
    asyncio.run(run(goal))


if __name__ == "__main__":
    main()