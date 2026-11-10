"""Progress and remaining-time estimates for jobs run as a sequence of subprocess stages.

Stages report through ``FASTFIB_PROGRESS`` lines (see ``fastfib.progress``): a step name,
``done``/``total`` and optionally the stage's completed ``fraction``. The server sets
``FASTFIB_PROGRESS_LINES=1`` in each stage's environment so the processes emit them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

PREFIX = "FASTFIB_PROGRESS "
ENV = "FASTFIB_PROGRESS_LINES"

# A stage's own estimate is shown only after this much of it and this many seconds.
_MIN_FRACTION = 0.01
_MIN_SECONDS = 5.0


def parse_progress_line(line: str) -> dict[str, Any] | None:
    """Return the record of a progress line, or None for any other line."""
    if not line.startswith(PREFIX):
        return None
    try:
        record = json.loads(line[len(PREFIX) :])
        stage, done, total = str(record["stage"]), int(record["done"]), int(record["total"])
        fraction = record.get("fraction")
        fraction = None if fraction is None else min(1.0, max(0.0, float(fraction)))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return {"stage": stage, "done": done, "total": total, "fraction": fraction}


@dataclass
class Stage:
    label: str
    # Stages of one kind (for example each pair's inference) take comparable time; a finished
    # one estimates those still to come. Stages of a kind not yet seen have no estimate.
    kind: str
    weight: float = 1.0
    # Shares of the stage by step-name prefix, in run order, for processes that report steps
    # without a fraction (the fine-tune runs its base and deblur steps in one process).
    steps: dict[str, float] | None = None


@dataclass
class StageProgress:
    stages: list[Stage]
    index: int = -1
    stage_started: float | None = None
    stage_fraction: float = 0.0
    step: str | None = None
    finished_seconds: dict[str, list[float]] = field(default_factory=dict)

    def start(self, index: int, now: float) -> None:
        self.index = index
        self.stage_started = now
        self.stage_fraction = 0.0
        self.step = None

    def finish(self, now: float) -> None:
        if 0 <= self.index < len(self.stages) and self.stage_started is not None:
            kind = self.stages[self.index].kind
            self.finished_seconds.setdefault(kind, []).append(now - self.stage_started)
        self.stage_fraction = 1.0
        self.step = None

    def update(self, record: dict[str, Any]) -> None:
        if not 0 <= self.index < len(self.stages):
            return
        done, total = record["done"], record["total"]
        within = min(1.0, done / total) if total > 0 else 1.0
        fraction = record["fraction"]
        steps = self.stages[self.index].steps
        if fraction is None and steps:
            names = list(steps)
            matches = [name for name in names if record["stage"].startswith(name)]
            if matches:
                name = max(matches, key=len)
                before = sum(steps[n] for n in names[: names.index(name)])
                fraction = (before + steps[name] * within) / sum(steps.values())
        if fraction is None:
            fraction = within
        # Stages report monotone fractions; a new step that restarts its count must not move back.
        self.stage_fraction = max(self.stage_fraction, fraction)
        self.step = f"{record['stage']} {done}/{total}" if total > 0 else record["stage"]

    def fraction(self) -> float:
        whole = sum(stage.weight for stage in self.stages)
        if whole <= 0 or self.index < 0:
            return 0.0
        before = sum(stage.weight for stage in self.stages[: self.index])
        current = self.stages[self.index].weight * self.stage_fraction if self.index < len(self.stages) else 0.0
        return min(1.0, (before + current) / whole)

    def stage_eta_seconds(self, now: float) -> float | None:
        if self.stage_started is None or not 0 <= self.index < len(self.stages):
            return None
        elapsed = now - self.stage_started
        if self.stage_fraction >= 1.0:
            return 0.0
        if self.stage_fraction < _MIN_FRACTION or elapsed < _MIN_SECONDS:
            return None
        return elapsed * (1.0 - self.stage_fraction) / self.stage_fraction

    def eta_seconds(self, now: float) -> float | None:
        """Remaining time of the whole job, or None while a later stage's kind has no finished example."""
        current = self.stage_eta_seconds(now)
        if current is None:
            return None
        kind = self.stages[self.index].kind
        projected = now - self.stage_started + current if self.stage_started is not None else None
        later = 0.0
        for stage in self.stages[self.index + 1 :]:
            seconds = self.finished_seconds.get(stage.kind)
            if seconds:
                later += sum(seconds) / len(seconds)
            elif stage.kind == kind and projected is not None:
                later += projected
            else:
                return None
        return current + later
