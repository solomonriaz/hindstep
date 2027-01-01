"""Running a recorded script again, one controlled step at a time.

An investigation is a generator. It yields `Step` requests and is sent back an `Outcome` for each.
`Replayer` runs the user's script and, once it reaches the recorded loop, serves those requests
through the loop's own iterator.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import pdb
import runpy
import sys
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from . import session
from . import state as st
from .store import Run, RunError


@dataclass
class Step:
    """Run the loop body once on `batch`, as if it were step `step`."""

    step: int
    batch: Any
    rng: dict
    restore: dict | None = None  # snapshot to load first
    lr_scale: float = 1.0
    lr: float | None = None
    probe: Any = None  # a Probe to attach
    breakpoint: bool = False


@dataclass
class Outcome:
    loss: float
    row: dict
    exited: bool = False  # the body left the loop instead of finishing the step


Program = Generator[Step, Outcome, Any]


class _Finished(BaseException):
    """Unwinds the user's script once an investigation is done."""


class Replayer:
    def __init__(self, run: Run, segment: int, show_output: bool = False, tolerance: float = 0.0):
        self.run = run
        self.tolerance = tolerance
        self.drift = 0.0  # largest relative difference between a recorded and a replayed loss
        self.segment = segment
        self.show_output = show_output
        self.objects: dict[str, Any] = {}
        self.executed = 0
        self._seen = 0
        self._request: Step | None = None
        self._meter: session.Meter | None = None
        self._value: Any = None
        self._failure: Exception | None = None

    # -- called by investigations --------------------------------------------------------------

    def snapshot(self) -> dict:
        return st.capture(self.objects)

    def matches(self, step: int, loss: float) -> bool:
        """Whether a replayed loss agrees with the recorded one."""
        recorded = self.run.loss(step)
        if loss == recorded or (math.isnan(loss) and math.isnan(recorded)):
            return True
        if not (math.isfinite(loss) and math.isfinite(recorded)):
            return False
        off = abs(loss - recorded) / max(abs(recorded), 1e-12)
        self.drift = max(self.drift, off)
        return off <= self.tolerance

    def drifted(self, step: int, loss: float) -> Drift:
        recorded = self.run.loss(step)
        return Drift(
            f"replay drifted at step {step}: the recorded loss is {recorded!r}, replay gave "
            f"{loss!r}. Something the loop uses was not passed to hindstep.steps, or an operation "
            "is not deterministic here. If the difference is only rounding, allow it with "
            "--tolerance 0.01 (see docs/replay.md)"
        )

    # -- called by the script, through hindstep.steps -------------------------------------------

    def attach(self, objects: dict[str, Any], enumerated: bool) -> Iterator:
        return self._serve(objects, enumerated)

    def _serve(self, objects: dict[str, Any], enumerated: bool) -> Iterator:
        index, self._seen = self._seen, self._seen + 1
        if index != self.segment:
            return
        self.objects = objects
        first = self.run.segment_steps(self.segment)[0]
        while True:
            req = self._request
            if req.restore is not None:
                try:
                    st.restore(objects, req.restore)
                except RuntimeError as e:
                    self._failure = RunError(f"cannot restore the recorded state: {e}")
                    raise _Finished from None
            batch = st.clone(req.batch)
            self._meter = session.Meter(req.step, objects, req.lr_scale, req.lr)
            if req.probe is not None:
                req.probe.attach(objects)
            self._meter.__enter__()
            st.set_rng(req.rng)
            if req.breakpoint:
                _break_in_caller(sys._getframe().f_back)
            yield (req.step - first, batch) if enumerated else batch
            self._advance(exited=False)

    def _advance(self, exited: bool) -> None:
        meter, self._meter = self._meter, None
        meter.__exit__()
        if self._request.probe is not None:
            self._request.probe.detach()
        row = meter.result()
        loss = math.nan if row["loss"] is None else row["loss"]
        self.executed += 1
        try:
            self._request = self._program.send(Outcome(loss, row, exited))
        except StopIteration as stop:
            self._value = stop.value
            raise _Finished from None
        except Exception as e:
            self._failure = e
            raise _Finished from None

    # -- entry point ----------------------------------------------------------------------------

    def execute(self, program: Callable[[Replayer], Program]) -> Any:
        script = self.run.meta["script"]
        if not script or not Path(script).exists():
            raise RunError(f"the recorded script is gone: {script}")
        if Path(script).read_text(errors="replace") != self.run.meta.get("source"):
            print("hindstep: the script has changed since it was recorded", file=sys.stderr)
        self._program = program(self)
        self._request = next(self._program)
        previous = (sys.argv, os.getcwd(), list(sys.path), torch.get_num_threads())
        session._replayer = self
        try:
            sys.argv = [script, *self.run.meta["argv"]]
            os.chdir(self.run.meta["cwd"])
            sys.path.insert(0, str(Path(script).parent))
            # Even a call that keeps the count turns off MKL's own thread choice, and with it
            # bit-identical results, so leave the setting alone unless it has to change.
            if torch.get_num_threads() != self.run.meta["threads"]:
                torch.set_num_threads(self.run.meta["threads"])
            while True:
                self._seen = 0
                error: BaseException | None = None
                try:
                    with self._output():
                        runpy.run_path(script, run_name="__main__")
                except _Finished:
                    return self._result()
                except (Exception, SystemExit) as e:
                    error = e
                if self._meter is None:
                    raise RunError(
                        f"the script ended before reaching the recorded loop ({error!r}). Loops "
                        "before it are empty during replay; if code between epochs cannot handle "
                        "that, use hindstep.steps(..., epochs=N) instead of an outer loop"
                    ) from error
                # The body raised or broke out of the loop. That is a result too: note it, then
                # start the script again for whatever the investigation wants to try next.
                try:
                    self._advance(exited=True)
                except _Finished:
                    return self._result()
        finally:
            session._replayer = None
            sys.argv, cwd, sys.path[:], threads = previous
            os.chdir(cwd)
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)

    def _result(self) -> Any:
        if self._failure is not None:
            raise self._failure
        return self._value

    @contextlib.contextmanager
    def _output(self):
        if self.show_output:
            yield
            return
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield


def _break_in_caller(frame) -> None:
    debugger = pdb.Pdb()
    debugger.set_trace(frame)


# -- building blocks for investigations ----------------------------------------------------------


class Drift(RunError):
    pass


def forward(
    r: Replayer, start: int, stop: int, snapshot: dict | None = None, check: bool = True
) -> Generator[Step, Outcome, dict]:
    """Replay recorded steps start..stop-1 and return the state after them."""
    restore = snapshot if snapshot is not None else r.run.load_checkpoint(start)
    if start == stop:
        # Nothing to run, but the caller still wants state it can start from.
        return restore
    for step in range(start, stop):
        batch, rng = r.run.inputs(step)
        out = yield Step(step, batch, rng, restore=restore)
        restore = None
        if check and not r.matches(step, out.loss):
            raise r.drifted(step, out.loss)
        if out.exited:
            raise RunError(f"the loop ended at step {step} during replay")
    return r.snapshot()


def verify(r: Replayer, steps: list[int], progress: Callable[[int], None] = lambda s: None):
    """Replay every step, comparing each loss and every checkpoint's digest."""
    digests = {c["step"]: c["digest"] for c in r.run.checkpoints}
    started = time.perf_counter()
    state: dict | None = None
    checked = 0
    position = steps[0]
    for step in steps:
        if step in digests and step != steps[0]:
            state = yield from forward(r, position, step, state)
            position = step
            if r.tolerance == 0 and st.digest(state) != digests[step]:
                raise Drift(f"losses match, but the training state differs at step {step}")
            checked += r.tolerance == 0
            progress(step)
    last = steps[-1]
    state = yield from forward(r, position, last, state)
    batch, rng = r.run.inputs(last)
    out = yield Step(last, batch, rng, restore=state)
    if not r.matches(last, out.loss):
        raise r.drifted(last, out.loss)
    return {"steps": len(steps), "states": checked, "seconds": time.perf_counter() - started}
