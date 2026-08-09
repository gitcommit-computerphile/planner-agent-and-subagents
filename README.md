# Agents in a Hiearchy

Give it a goal and it splits the work into pieces, hands them off to two workers, and stitches the results back together.

## How it works

GPT plays manager first: it reads your goal, breaks it into subtasks, and notes which ones actually need another subtask's output before they can start. Most subtasks turn out independent, so there's usually something to run in parallel.

A plain Python scheduler (no LLM here) takes those dependencies and dispatches whatever's ready. Only two workers, so at most two tasks run at once; the rest wait for a slot.

Each worker runs its task and hands back a result. A failed task gets one retry, and if it still fails, anything downstream that needed it gets skipped instead of running on broken data.

Once everything's settled, GPT comes back as manager one last time to write the final answer from all the results, flagging anything that didn't make it.

Two workers is a fixed cap, mainly to keep API costs sane, not something meant to be cranked up.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and drop in your OpenAI key.

## Running it

```
python -m orchestrator.main "Plan and cost a 5-day trip to Japan"
```

Skip the argument and it'll just ask you for a goal.

Or the UI, where you can watch the plan and both workers live, plus the final answer:

```
streamlit run streamlit_app.py
```