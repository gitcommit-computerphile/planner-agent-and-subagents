from openai import AsyncOpenAI

from .models import Plan, TaskResult

DECOMPOSE_SYSTEM_PROMPT = """You are a planning manager. Break the user's goal into the smallest \
set of subtasks needed to fully accomplish it.

Rules:
- Each task needs a short unique id (t1, t2, ...), a clear description of what it must produce, \
and a depends_on list of ids of tasks whose output it genuinely needs first.
- Default to independence: only add a dependency if the task truly cannot start without the \
other task's result (e.g. it needs a number, a decision, or a fact the other task produces). \
Do not add a dependency just because tasks are related in topic.
- Prefer several small independent tasks over one large one, so work can run in parallel.
- The goal may be from any domain (travel, code, research, writing, etc.) - infer the right \
subtasks generically from the prompt itself.
"""

SYNTHESIZE_SYSTEM_PROMPT = """You are a planning manager reassembling the work of your subagents \
into one final answer for the user. You are given the original goal and the structured result of \
every subtask (including any that failed). Produce a single coherent, well-organized final answer \
that directly satisfies the goal. If any subtask failed, briefly note the gap instead of pretending \
it succeeded."""


async def decompose_prompt(client: AsyncOpenAI, model: str, goal: str) -> Plan:
    completion = await client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": DECOMPOSE_SYSTEM_PROMPT},
            {"role": "user", "content": goal},
        ],
        response_format=Plan,
    )
    plan = completion.choices[0].message.parsed
    if plan is None:
        raise RuntimeError("Manager failed to produce a valid plan")
    return plan


async def synthesize(
    client: AsyncOpenAI, model: str, goal: str, results: list[TaskResult]
) -> str:
    results_text = "\n\n".join(
        f"Task {r.task_id} [{r.status}]:\n{r.result if r.status == 'success' else r.error}"
        for r in results
    )
    completion = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYNTHESIZE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Original goal: {goal}\n\nSubtask results:\n{results_text}",
            },
        ],
    )
    return completion.choices[0].message.content or ""