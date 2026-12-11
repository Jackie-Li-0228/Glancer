"""Glancer: An Online Judge for Closed-Loop Embodied Agents."""

from .judge import GlancerJudge, JudgeResult, StreamingGlancerJudge
from .prompts import (
    ANOMALY_OFFSETS_S,
    DEFAULT_PIXEL_BUDGET,
    SUBTASK_OFFSETS_S,
    Query,
    execution_anomaly,
    subtask_completion,
)

__version__ = "0.1.0"

__all__ = [
    "ANOMALY_OFFSETS_S",
    "DEFAULT_PIXEL_BUDGET",
    "SUBTASK_OFFSETS_S",
    "GlancerJudge",
    "JudgeResult",
    "Query",
    "StreamingGlancerJudge",
    "execution_anomaly",
    "subtask_completion",
]
