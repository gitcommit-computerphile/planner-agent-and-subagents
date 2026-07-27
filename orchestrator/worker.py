from typing import Optional

from openai import AsyncOpenAI

from .models import Task, TaskResult

WORKER_SYSTEM_PROMPT = """You are a worker agent. Accomplish exactly the subtask described below \
and return only the result (facts, plan, analysis, numbers - whatever the task calls for). Do not \
restate the task, do not add caveats about being an AI."""


async def execute_task(
    client: AsyncOpenAI,
    model: str,
    task: Task,
    dependency_results: dict[str, TaskResult],
) -> TaskResult:
    context_parts = [
        f"Result from {dep_id}:\n{dependency_results[dep_id].result}"
        for dep_id in task.depends_on
        if dep_id in dependency_results
    ]
    context = "\n\n".join(context_parts)
    user_content = task.description
    if context:
        user_content += f"\n\nUse these prior results as needed:\n{context}"

    last_error: Optional[Exception] = None
    for attempt in range(2):  # one retry on failure
        try:
            completion = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": WORKER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            )
            content = completion.choices[0].message.content or ""
            return TaskResult(task_id=task.id, status="success", result=content)
        except Exception as e:  # noqa: BLE001 - genuinely want to catch and retry any API error
            last_error = e

    return TaskResult(
        task_id=task.id, status="failed", result="", error=str(last_error)
    )