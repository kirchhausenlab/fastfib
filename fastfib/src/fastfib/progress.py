"""Progress lines for processes launched by the FastFIB server.

A process reports progress by printing one line to stdout::

    FASTFIB_PROGRESS {"stage": "fit", "done": 412, "total": 928, "fraction": 0.43}

``stage``/``done``/``total`` describe the current step; ``fraction`` (optional) is
the whole process's completed fraction in [0, 1]. The server sets
``FASTFIB_PROGRESS_LINES=1`` and reads these lines to show progress and estimate the
remaining time; they do not appear in the job log. Without that variable,
:class:`ProgressReporter` prints a readable ``stage: done/total`` line to stderr instead.
"""

import json
import os
import sys
import time

PREFIX = "FASTFIB_PROGRESS "
ENV = "FASTFIB_PROGRESS_LINES"


def progress_line(stage, done, total, fraction=None):
    record = {"stage": str(stage), "done": int(done), "total": int(total)}
    if fraction is not None:
        record["fraction"] = min(1.0, max(0.0, float(fraction)))
    return PREFIX + json.dumps(record)


class ProgressReporter:
    """Report progress at most every ``interval`` seconds (``readable_interval`` for the readable
    form), and always when a step starts or ends.

    ``weights`` optionally maps step names (or their prefixes, matched longest first) to
    shares of the whole process, in the order the steps run; the reported ``fraction``
    is then the weighted completed share and never decreases.
    """

    def __init__(self, interval=1.0, weights=None, readable_interval=10.0):
        self.lines = os.environ.get(ENV) == "1"
        self.interval = float(interval if self.lines else readable_interval)
        self._weights = list(weights.items()) if weights else None
        self._stage = None
        self._last = 0.0
        self._fraction = 0.0

    def _group(self, stage):
        matches = [i for i, (name, _) in enumerate(self._weights) if stage.startswith(name)]
        return max(matches, key=lambda i: len(self._weights[i][0])) if matches else None

    def fraction(self, stage, done, total):
        if self._weights is None:
            return None
        group = self._group(stage)
        if group is not None:
            whole = sum(weight for _, weight in self._weights)
            before = sum(weight for _, weight in self._weights[:group])
            within = done / total if total > 0 else 1.0
            self._fraction = max(self._fraction, (before + self._weights[group][1] * within) / whole)
        return self._fraction

    def __call__(self, stage, done, total, fraction=None):
        """Report a step; an explicit ``fraction`` of the whole process overrides ``weights``."""
        fraction = self.fraction(stage, done, total) if fraction is None else fraction
        now = time.monotonic()
        if stage != self._stage or done >= total or now - self._last >= self.interval:
            if self.lines:
                print(progress_line(stage, done, total, fraction), file=sys.stdout, flush=True)
            else:
                print(f"{stage}: {done}/{total}", file=sys.stderr, flush=True)
            self._stage, self._last = stage, now
