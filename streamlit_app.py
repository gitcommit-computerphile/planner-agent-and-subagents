import asyncio
import os

import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI

from orchestrator.manager import decompose_prompt, synthesize
from orchestrator.models import Plan, TaskResult
from orchestrator.scheduler import MAX_CONCURRENT_WORKERS, run_plan

load_dotenv()

st.set_page_config(page_title="Foreman", layout="wide")
st.title("Foreman")
st.caption(
    "A manager agent decomposes your goal into a DAG of subtasks, runs up to "
    f"{MAX_CONCURRENT_WORKERS} worker agents in parallel where the DAG allows, "
    "then reassembles the results."
)

for key in ("plan", "results", "final_answer"):
    if key not in st.session_state:
        st.session_state[key] = None

api_key = os.environ.get("OPENAI_API_KEY")
model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

if not api_key:
    st.error("OPENAI_API_KEY is not set. Add it to a .env file (see .env.example) and restart.")

goal = st.text_area(
    "Goal",
    placeholder="e.g. Plan and cost a 5-day trip to Japan",
    height=80,
)
run_clicked = st.button("Run", type="primary", disabled=not api_key)


async def orchestrate(
    client: AsyncOpenAI,
    goal: str,
    render_plan,
    on_event,
) -> tuple[Plan, list[TaskResult], str]:
    plan = await decompose_prompt(client, model, goal)
    render_plan(plan)
    results = await run_plan(client, model, plan, on_event=on_event)
    final_answer = await synthesize(client, model, goal, results)
    return plan, results, final_answer


if run_clicked and goal.strip():
    client = AsyncOpenAI(api_key=api_key)

    st.subheader("Task decomposition")
    decomposition_area = st.container()

    def render_plan(plan: Plan) -> None:
        with decomposition_area:
            for t in plan.tasks:
                deps = (
                    f"depends on: {', '.join(t.depends_on)}"
                    if t.depends_on
                    else "no dependencies — can start immediately"
                )
                st.markdown(f"- **{t.id}** — {t.description}  \n  _{deps}_")

    st.subheader("Execution")
    active_placeholder = st.empty()
    active_placeholder.info(f"Active workers: 0/{MAX_CONCURRENT_WORKERS}")
    task_status_area = st.container()
    task_placeholders: dict[str, "st.delta_generator.DeltaGenerator"] = {}
    active_count = {"n": 0}

    def on_event(event: dict) -> None:
        task_id = event["task_id"]
        if task_id not in task_placeholders:
            with task_status_area:
                task_placeholders[task_id] = st.empty()

        if event["event"] == "task_started":
            active_count["n"] += 1
            active_placeholder.info(
                f"Active workers: {active_count['n']}/{MAX_CONCURRENT_WORKERS}"
            )
            task_placeholders[task_id].markdown(f"\U0001f504 **{task_id}** running…")
        elif event["event"] == "task_finished":
            active_count["n"] = max(active_count["n"] - 1, 0)
            active_placeholder.info(
                f"Active workers: {active_count['n']}/{MAX_CONCURRENT_WORKERS}"
            )
            icon = "✅" if event["status"] == "success" else "❌"
            task_placeholders[task_id].markdown(
                f"{icon} **{task_id}** {event['status']}"
            )
        elif event["event"] == "task_skipped":
            task_placeholders[task_id].markdown(
                f"⏭️ **{task_id}** skipped ({event['reason']})"
            )

    with st.spinner("Running manager + workers..."):
        plan, results, final_answer = asyncio.run(
            orchestrate(client, goal, render_plan, on_event)
        )

    st.session_state.plan = plan
    st.session_state.results = results
    st.session_state.final_answer = final_answer

if st.session_state.results is not None:
    st.subheader("Per-task output")
    for r in st.session_state.results:
        with st.expander(f"{r.task_id} — {r.status}"):
            if r.status == "success":
                st.write(r.result)
            else:
                st.error(r.error)

    st.subheader("Final answer")
    st.markdown(st.session_state.final_answer)