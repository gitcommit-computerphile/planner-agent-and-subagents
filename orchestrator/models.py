from typing import Literal, Optional

from pydantic import BaseModel, Field


class Task(BaseModel):
    id: str = Field(description="Short unique identifier, e.g. 't1'")
    description: str = Field(description="What this subtask must accomplish")
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of tasks whose output this task needs before it can run",
    )


class Plan(BaseModel):
    tasks: list[Task]


class TaskResult(BaseModel):
    task_id: str
    status: Literal["success", "failed"]
    result: str
    error: Optional[str] = None