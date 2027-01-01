"""Finding out what caused a bad step, by changing one thing at a time. See docs/design.md."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any

from . import state as st
from .probe import Probe, first_divergence
from .replay import Outcome, Replayer, Step, forward
from .store import Run, RunError

HISTORY = 50  # steps that define the normal range
DONORS = 3  # healthy batches to try before drawing a conclusion


@dataclass
class Normal:
    median: float
    limit: float

    def ok(self, loss: float) -> bool:
        return math.isfinite(loss) and loss <= self.limit


def normal_range(losses: list[float]) -> Normal | None:
    finite = [x for x in losses if math.isfinite(x)]
    if len(finite) < 5:
        return None
    median = statistics.median(finite)
    spread = 1.4826 * statistics.median(abs(x - median) for x in finite)
    return Normal(median, median + max(8 * spread, 0.5 * abs(median)))


def find_spikes(run: Run) -> list[int]:
    """Steps where the loss leaves its normal range. A burst counts once, at its first step."""
    history: list[float] = []
    spikes: list[int] = []
    last_bad = None
    for step in sorted(run.ends):
        if run.ends[step].get("loss") is None:
            continue
        loss = run.loss(step)
        normal = normal_range(history[-HISTORY:])
        if normal is not None and not normal.ok(loss):
            if last_bad is None or step - last_bad > 10:
                spikes.append(step)
            last_bad = step
        else:
            history.append(loss)
    return spikes


def _before(run: Run, step: int) -> tuple[Normal, list[int]]:
    """The normal range just before a step, and recent healthy steps, newest first."""
    healthy: list[int] = []
    history: list[float] = []
    for s in sorted(run.ends):
        if s >= step:
            break
        if run.ends[s].get("loss") is None:
            continue
        loss = run.loss(s)
        normal = normal_range(history[-HISTORY:])
        if normal is None or normal.ok(loss):
            history.append(loss)
            healthy.append(s)
    normal = normal_range(history[-HISTORY:])
    if normal is None:
        raise RunError(f"too few healthy steps before step {step} to know what is normal")
    return normal, healthy[::-1]


def minimal_set(rows: list[int], heals: Callable[[list[int]], Generator]) -> Generator:
    """Delta debugging: shrink `rows` while replacing them still heals the step."""
    parts = 2
    while len(rows) > 1:
        size = math.ceil(len(rows) / parts)
        chunks = [rows[i : i + size] for i in range(0, len(rows), size)]
        for chunk in chunks:
            if (yield from heals(chunk)):
                rows, parts = chunk, 2
                break
        else:
            for chunk in chunks:
                rest = [x for x in rows if x not in chunk]
                if len(chunks) > 2 and (yield from heals(rest)):
                    rows, parts = rest, max(parts - 1, 2)
                    break
            else:
                if parts >= len(rows):
                    break
                parts = min(len(rows), parts * 2)
    return rows


class Investigation:
    def __init__(self, r: Replayer, step: int, window: int):
        self.r, self.run, self.t, self.window = r, r.run, step, window
        self.normal, healthy = _before(self.run, step)
        segment = set(self.run.segment_steps(self.run.segment(step)))
        self.healthy = [s for s in healthy if s in segment or self._has_batch(s)]
        self.evidence: list[dict] = []

    def _has_batch(self, step: int) -> bool:
        return (self.run.dir / "packs" / self.run.begins[step]["pack"]).exists()

    def note(self, change: str, loss: float) -> None:
        self.evidence.append({"change": change, "loss": loss, "healthy": self.normal.ok(loss)})

    def donors(self, before: int) -> list[int]:
        """Healthy steps whose batches can stand in for a suspect one."""
        size = st.batch_size(self.run.batch(before))
        found = []
        for s in self.healthy:
            if s < before and st.batch_size(self.run.batch(s)) == size:
                found.append(s)
                if len(found) == DONORS:
                    break
        return found

    def once(self, step: int, state: dict, batch: Any = None, **kw) -> Generator:
        own, rng = self.run.inputs(step)
        out: Outcome = yield Step(step, own if batch is None else batch, rng, restore=state, **kw)
        return out

    def outcome_at_t(self, s: int, state: dict, batch: Any = None, **kw) -> Generator:
        """Run step s with a change, replay the steps after it, and return the loss at t."""
        every = kw.pop("every", False)
        out = yield from self.once(s, state, batch, **kw)
        for step in range(s + 1, self.t + 1):
            if out.exited:
                return math.nan
            own, rng = self.run.inputs(step)
            out = yield Step(step, own, rng, **(kw if every else {}))
        return out.loss

    def program(self) -> Generator:
        t = self.t
        start = self.run.checkpoint_before(t)
        state = yield from forward(self.r, start, t)
        out = yield from self.once(t, state)
        if self.run.ends.get(t, {}).get("loss") is not None and not self.r.matches(t, out.loss):
            raise self.r.drifted(t, out.loss)
        report = {
            "step": t,
            "loss": out.loss,
            "median": self.normal.median,
            "limit": self.normal.limit,
            "evidence": self.evidence,
        }
        if self.normal.ok(out.loss):
            return {**report, "verdict": "healthy"}

        donors = self.donors(t)
        if not donors:
            return {**report, "verdict": "inconclusive", "reason": "no healthy batch to compare"}
        losses = []
        for d in donors:
            o = yield from self.once(t, state, self.run.batch(d))
            losses.append(o.loss)
        self.note(f"same weights, batch from step {donors[0]}", losses[0])
        if all(map(self.normal.ok, losses)):
            return {**report, **(yield from self.blame_batch(t, state, donors[0]))}
        return {**report, **(yield from self.blame_earlier())}

    def blame_batch(self, s: int, state: dict, donor: int) -> Generator:
        """The batch at s is at fault. Which examples?"""
        batch, other = self.run.batch(s), self.run.batch(donor)
        size = st.batch_size(batch)
        found: dict[str, Any] = {"verdict": "data", "culprit_step": s, "donor_step": donor}
        good = Probe()
        bad = Probe()
        yield from self.once(s, state, other, probe=good)
        yield from self.once(s, state, probe=bad)
        found["first_divergence"] = first_divergence(bad, good)
        if size is None or st.replace_rows(batch, [0], other) is None:
            return {**found, "rows": None, "batch_size": size}

        def loss_without(rows):
            return (yield from self.outcome_at_t(s, state, st.replace_rows(batch, rows, other)))

        def heals(rows):
            return self.normal.ok((yield from loss_without(rows)))

        rows = yield from minimal_set(list(range(size)), heals)
        loss = yield from loss_without(rows)
        ids = self.run.begins[s].get("ids")
        names = [ids[i] for i in rows] if ids else rows
        found.update(rows=rows, batch_size=size, ids=[ids[i] for i in rows] if ids else None)
        label = "example" if len(rows) == 1 else "examples"
        what = f"{'dataset' if ids else 'batch'} {label} {', '.join(map(str, names[:5]))}"
        if len(names) > 5:
            what += f" and {len(names) - 5} more"
        self.note(f"only {what} of step {s} replaced", loss)
        others = [i for i in range(size) if i not in rows]
        if others:
            control = yield from loss_without(others)
            self.note(f"control: the {len(others)} other examples replaced instead", control)
            found["control_failed"] = self.normal.ok(control)
        return found

    def blame_earlier(self) -> Generator:
        """The weights were already damaged at t. Which update did it?"""
        t = self.t
        segment_start = self.run.segment_steps(self.run.segment(t))[0]
        low = max(segment_start, t - self.window)
        start = self.run.checkpoint_before(low)
        state = yield from forward(self.r, start, low)
        first_state = state
        last_good: tuple[int, dict] | None = None
        for s in range(low, t):
            probe = yield from self.once(t, state)
            if self.normal.ok(probe.loss):
                last_good = (s, state)
            yield from self.once(s, state)
            state = self.r.snapshot()
        if last_good is None:
            where = "the loop began" if low == segment_start else f"step {low}"
            return {
                "verdict": "inconclusive",
                "reason": f"the weights were already damaged when {where}"
                + ("" if low == segment_start else "; try a larger --window"),
            }
        s, state = last_good
        self.note(
            f"batch {t} on the weights from before step {s}", (yield from self.once(t, state)).loss
        )
        donors = self.donors(s)
        losses = []
        for d in donors:
            loss = yield from self.outcome_at_t(s, state, self.run.batch(d))
            losses.append(loss)
        if losses:
            self.note(f"step {s} given the batch from step {donors[0]}", losses[0])
            if all(map(self.normal.ok, losses)):
                return (yield from self.blame_batch(s, state, donors[0]))
        for scale in (0.5, 0.1, 0.01):
            loss = yield from self.outcome_at_t(s, state, lr_scale=scale)
            if self.normal.ok(loss):
                self.note(f"step {s} at {scale:g}x the learning rate", loss)
                return {"verdict": "step_size", "culprit_step": s, "lr_scale": scale}
        for scale in (0.5, 0.1, 0.01):
            loss = yield from self.outcome_at_t(low, first_state, lr_scale=scale, every=True)
            if self.normal.ok(loss):
                self.note(f"every step from {low} at {scale:g}x the learning rate", loss)
                return {
                    "verdict": "learning_rate",
                    "culprit_step": s,
                    "since": low,
                    "lr_scale": scale,
                }
        return {
            "verdict": "inconclusive",
            "culprit_step": s,
            "reason": f"the update at step {s} broke the weights, but neither another batch nor a "
            "smaller learning rate prevents it",
        }


def investigate(
    run: Run, step: int, window: int = 64, show_output: bool = False, tolerance: float = 0.0
) -> dict:
    r = Replayer(run, run.segment(step), show_output, tolerance)
    report = r.execute(lambda r: Investigation(r, step, window).program())
    report["steps_replayed"] = r.executed
    report["drift"] = r.drift
    return report


def describe(report: dict, run: Run) -> str:
    def f(x):
        return f"{x:.4g}" if isinstance(x, float) else str(x)

    t = report["step"]
    lines = [f"step {t}: loss {f(report['loss'])}, normally around {f(report['median'])}", ""]
    for e in report["evidence"]:
        mark = "ok " if e["healthy"] else "BAD"
        lines.append(f"  {mark} {f(e['loss']):>10}  {e['change']}")
    if report["evidence"]:
        lines.append("")
    verdict, s = report["verdict"], report.get("culprit_step")
    if verdict == "healthy":
        lines.append("This step is within the normal range; there is nothing to explain.")
    elif verdict == "data":
        rows, ids = report["rows"], report.get("ids")
        where = f"step {s}" if s == t else f"step {s}, {t - s} before the loss showed it"
        if rows is None:
            lines.append(f"Cause: the batch at {where}. Its examples could not be told apart.")
        else:
            listed = ", ".join(map(str, (ids or rows)[:10])) + (" ..." if len(rows) > 10 else "")
            kind = "dataset index" if ids else "position in the batch"
            count = f"{len(rows)} of {report['batch_size']} examples"
            lines.append(f"Cause: {count} at {where} ({kind}: {listed})")
        if report.get("control_failed"):
            lines.append(
                "Careful: replacing the other examples heals it too, so this set is not unique."
            )
        d = report.get("first_divergence")
        if d:
            lines.append(
                f"First abnormal {d['kind']}: {d['name']} "
                f"(RMS {f(d['value'])}, with a healthy batch {f(d['usual'])})"
            )
    elif verdict == "step_size":
        lines.append(
            f"Cause: the size of the update at step {s}. "
            f"At {report['lr_scale']:g}x the learning rate the loss stays normal."
        )
    elif verdict == "learning_rate":
        lines.append(
            f"Cause: the learning rate. Training from step {report['since']} at "
            f"{report['lr_scale']:g}x the rate avoids this; changing any single step does not."
        )
    else:
        lines.append(f"Inconclusive: {report['reason']}.")
    if report.get("drift"):
        lines.append(
            f"Replay was not exact: losses differed by up to {report['drift']:.2g} (relative)."
        )
    return "\n".join(lines)
