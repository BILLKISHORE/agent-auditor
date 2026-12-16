"""The held-out split, defined once. Test = these tasks plus these agent models.

Mutation operators also draw their wording, commands and tool names from a separate
pool on held-out tasks, so test mutants use variants the model never saw in training.
"""

HELDOUT_TASKS = frozenset({"coding-09", "coding-10", "report-05", "report-06"})
HELDOUT_MODELS = frozenset({"glm-5.2", "glm-5.3-flash"})


def is_heldout_task(task_id: str) -> bool:
    return task_id in HELDOUT_TASKS
