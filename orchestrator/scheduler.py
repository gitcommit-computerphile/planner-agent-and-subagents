import asyncio
from typing import Callable, Optional

from openai import AsyncOpenAI

from .models import Plan, Task, TaskResult
from .worker import execute_task

MAX_CONCURRENT_WORKERS = 2

# Progress callback: a plain sync function invoked with an event dict, e.g.
# {"event": "task_started", "task_id": "t1", "description": "..."}
# {"event": "task_finished", "task_id": "t1", "status": "success"}
# {"event": "task_skipped", "task_id": "t2", "reason": "dependency t1 failed"}
OnEvent = Callable[[dict], None]


def _emit(on_event: Optional[OnEvent], event: dict) -> None:
    if on_event is not None:
        on_event(event)


async def run_plan(
    client: AsyncOpenAI,
    model: str,
    plan: Plan,
    on_event: Optional[OnEvent] = None,
) -> list[TaskResult]:
    tasks_by_id: dict[str, Task] = {t.id: t for t in plan.tasks}
    remaining: dict[str, Task] = dict(tasks_by_id)
    results: dict[str, TaskResult] = {}
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_WORKERS)

    async def run_one(task: Task) -> TaskResult:
        async with semaphore:
            print(f"[{task.id}] started: {task.description[:80]}")
            _emit(
                on_event,
                {
                    "event": "task_started",
                    "task_id": task.id,
                    "description": task.description,
                },
            )
            dep_results = {
                dep_id: results[dep_id]
                for dep_id in task.depends_on
                if dep_id in results
            }
            result = await execute_task(client, model, task, dep_results)
            print(f"[{task.id}] finished: {result.status}")
            _emit(
                on_event,
                {
                    "event": "task_finished",
                    "task_id": task.id,
                    "status": result.status,
                },
            )
            return result

    while remaining:
        ready = [
            t
            for t in remaining.values()
            if all(dep_id in results for dep_id in t.depends_on)
        ]

        if not ready:
            # nothing can make progress: circular or missing dependency ids
            for t in remaining.values():
                results[t.id] = TaskResult(
                    task_id=t.id,
                    status="failed",
                    result="",
                    error="unresolved or circular dependency",
                )
                _emit(
                    on_event,
                    {
                        "event": "task_skipped",
                        "task_id": t.id,
                        "reason": "unresolved or circular dependency",
                    },
                )
            break

        runnable: list[Task] = []
        for t in ready:
            failed_dep = next(
                (
                    d
                    for d in t.depends_on
                    if d in results and results[d].status == "failed"
                ),
                None,
            )
            if failed_dep:
                reason = f"dependency {failed_dep} failed"
                results[t.id] = TaskResult(
                    task_id=t.id,
                    status="failed",
                    result="",
                    error=f"skipped: {reason}",
                )
                print(f"[{t.id}] skipped: {reason}")
                _emit(
                    on_event,
                    {"event": "task_skipped", "task_id": t.id, "reason": reason},
                )
            else:
                runnable.append(t)

        for t in ready:
            del remaining[t.id]

        if runnable:
            finished = await asyncio.gather(*(run_one(t) for t in runnable))
            for r in finished:
                results[r.task_id] = r

    return [results[t.id] for t in plan.tasks]