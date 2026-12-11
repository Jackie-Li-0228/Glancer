"""Exact online execution query builders for Glancer.

The wording, frame captions, and option ordering match the Glancer training
interface verbatim. Do not paraphrase these strings when reproducing paper
results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

SUBTASK_OFFSETS_S: tuple[float, ...] = (-1.5, -1.0, -0.5, 0.0)
ANOMALY_OFFSETS_S: tuple[float, ...] = tuple(-0.25 * k for k in range(7, -1, -1))
DEFAULT_PIXEL_BUDGET: int = 256 * 256  # 65,536 pixels per frame


@dataclass(frozen=True)
class Query:
    """One online visual execution query (without image payloads)."""

    kind: str  # "subtask_completion" | "execution_anomaly"
    question: str
    options: tuple[tuple[str, str], ...]
    positive_option: str
    captions: tuple[str, ...]

    def to_messages(self) -> list[dict[str, Any]]:
        """Build HuggingFace chat-template messages with image placeholders."""
        content: list[dict[str, Any]] = []
        for caption in self.captions:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image"})
        content.append({"type": "text", "text": _decision_tail(self.question, self.options)})
        return [{"role": "user", "content": content}]

    @property
    def num_frames(self) -> int:
        return len(self.captions)


def _decision_tail(question: str, options: tuple[tuple[str, str], ...]) -> str:
    lines = "\n".join(f"{oid}) {text}" for oid, text in options)
    return (
        f"\n[kind] choice\n[question] {question}\n[options]\n{lines}\n"
        "Return only the option letter.\n[decision]:"
    )


def subtask_completion(
    task: str,
    subtask: str,
    previous_subtasks: Sequence[str] | None = None,
    camera_names: Sequence[str] | None = None,
) -> Query:
    """Build a subtask-completion query (4 frames per camera view, 0.5 s spacing)."""
    if previous_subtasks:
        history = "\n".join(f"{i}. {text}" for i, text in enumerate(previous_subtasks, 1))
    else:
        history = "No earlier recorded subtasks in the provided episode."

    question = (
        f"Overall task: {task}\n"
        f"Previously executed subtasks (recorded order):\n{history}\n"
        f"Queried subtask: {subtask}\n"
        "Has this subtask been completed as of the current image?"
    )

    base_captions = (
        "Recent history (-1.500 s):",
        "Recent history (-1.000 s):",
        "Recent history (-0.500 s):",
        "Current image:",
    )
    if not camera_names:
        captions = base_captions
    else:
        captions = tuple(
            f"[{cam}] {cap}" for cam in camera_names for cap in base_captions
        )

    return Query(
        kind="subtask_completion",
        question=question,
        options=(("A", "Not yet completed"), ("B", "Completed")),
        positive_option="B",
        captions=captions,
    )


def execution_anomaly(task: str) -> Query:
    """Build an execution-anomaly query (8 frames, 0.25 s spacing)."""
    question = (
        f"Robot task: {task}\n"
        "The images show seven recent observations followed by the current observation.\n"
        "Is there visible evidence of an execution anomaly at the current observation? "
        "An unfinished task alone does not imply an anomaly."
    )
    captions = tuple(f"Recent history {k}:" for k in range(1, 8)) + ("Current image:",)
    return Query(
        kind="execution_anomaly",
        question=question,
        options=(("A", "Visible execution anomaly"), ("B", "No visible execution anomaly")),
        positive_option="A",
        captions=captions,
    )
