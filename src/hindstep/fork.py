"""Continuing a run from the past with something changed."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass, field

from . import state as st
from .replay import Replayer, Step, forward
from .store import Run, RunError


@dataclass
class Change:
    lr: float | None = None
    lr_scale: float = 1.0
    drop: set[int] = field(default_factory=set)  # dataset indices

    def describe(self) -> str:
        parts = []
        if self.lr is not None:
            parts.append(f"lr={self.lr:g}")
        if self.lr_scale != 1.0:
            parts.append(f"lr x{self.lr_scale:g}")
        if self.drop:
            parts.append("without " + ", ".join(map(str, sorted(self.drop))))
        return ", ".join(parts) or "unchanged"


def _without(run: Run, step: int, batch, drop: set[int]):
    """Replace dropped examples with ones from the nearest earlier batch of the same shape."""
    ids = run.begins[step].get("ids")
    if ids is None:
        raise RunError("this recording has no dataset indices, so --drop cannot be used")
    rows = [i for i, x in enumerate(ids) if x in drop]
    if not rows:
        return batch
    for other in [*range(step - 1, max(step - 50, -1), -1), step + 1]:
        if other in run.begins and not drop & set(run.begins[other].get("ids") or drop):
            merged = st.replace_rows(batch, rows, run.batch(other))
            if merged is not None:
                return merged
    raise RunError(f"found no batch near step {step} to take replacement examples from")


def fork(
    run: Run,
    at: int,
    steps: int | None,
    change: Change,
    show_output: bool = False,
    tolerance: float = 0.0,
) -> dict:
    segment = run.segment(at)
    last = run.segment_steps(segment)[-1]
    stop = last + 1 if steps is None else min(at + steps, last + 1)
    replayer = Replayer(run, segment, show_output, tolerance)

    def program(r: Replayer) -> Generator:
        state = yield from forward(r, run.checkpoint_before(at), at)
        rows = []
        for step in range(at, stop):
            batch, rng = run.inputs(step)
            if change.drop:
                batch = _without(run, step, batch, change.drop)
            out = yield Step(
                step, batch, rng, restore=state, lr=change.lr, lr_scale=change.lr_scale
            )
            state = None
            rows.append({k: out.row[k] for k in ("step", "loss", "grad_norm", "lr")})
            if out.exited:
                break
        return rows

    rows = replayer.execute(program)
    return {"at": at, "change": change.describe(), "rows": rows}
