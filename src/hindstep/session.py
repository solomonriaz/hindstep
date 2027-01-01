"""The iterator that records a training loop, and drives it again on replay."""

from __future__ import annotations

import atexit
import os
import platform
import sys
import time
import warnings
from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import state as st
from .store import ROOT, Writer

_recorder: Recorder | None = None
_replayer: Any = None  # set by replay.Replayer while it runs a script
_meter: Meter | None = None
_plain_step: int | None = None  # the current step when recording is off

READ_EVERY = 1.0  # seconds


class Meter:
    """Observes one step of the loop body: its loss, gradient norm and logged metrics."""

    def __init__(self, step: int, objects: dict[str, Any], lr_scale: float = 1.0, lr=None):
        self.step = step
        self.scaler = next((o for o in objects.values() if hasattr(o, "get_scale")), None)
        self.optimizers = [o for o in objects.values() if isinstance(o, torch.optim.Optimizer)]
        self.lr_scale, self.lr_override = lr_scale, lr
        self.losses: list[torch.Tensor] = []
        self.metrics: dict[str, Any] = {}
        self.norms: list[torch.Tensor] = []
        self.lr: float | None = None
        self._handles: list[Any] = []
        self._saved_lrs: list[Any] = []

    def __enter__(self) -> Meter:
        global _meter
        _patch_backward()
        _meter = self
        for opt in self.optimizers:
            self._handles.append(opt.register_step_pre_hook(self._before_update))
            self._handles.append(opt.register_step_post_hook(self._after_update))
        return self

    def __exit__(self, *exc) -> None:
        global _meter
        _meter = None
        for h in self._handles:
            h.remove()

    def saw_backward(self, loss: torch.Tensor) -> None:
        if loss.numel() == 1:
            value = loss.detach().clone()  # read later, when it may have been overwritten
            if self.scaler is not None:
                value = value / self.scaler.get_scale()
            self.losses.append(value)

    def _before_update(self, opt, args, kwargs) -> None:
        grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
        grads = [g for g in grads if not g.is_sparse]
        if grads:
            norms = torch._foreach_norm(grads)
            self.norms.append(torch.stack([n.float().to(norms[0].device) for n in norms]).norm())
        self._saved_lrs = [g["lr"] for g in opt.param_groups if "lr" in g]
        if self.lr_scale != 1.0 or self.lr_override is not None:
            for g in opt.param_groups:
                if "lr" in g:
                    base = g["lr"] if self.lr_override is None else self.lr_override
                    g["lr"] = base * self.lr_scale
        if opt.param_groups and "lr" in opt.param_groups[0]:
            self.lr = float(opt.param_groups[0]["lr"])

    def _after_update(self, opt, args, kwargs) -> None:
        for g, lr in zip((g for g in opt.param_groups if "lr" in g), self._saved_lrs, strict=True):
            g["lr"] = lr

    def result(self) -> dict[str, Any]:
        metrics = {
            k: float(v) if isinstance(v, torch.Tensor | np.number) else v
            for k, v in self.metrics.items()
        }
        loss = metrics.pop("loss", None)
        if loss is None and self.losses:
            loss = sum(v.item() for v in self.losses)
        out: dict[str, Any] = {"step": self.step, "loss": loss, "lr": self.lr}
        out["grad_norm"] = self.norms[-1].item() if self.norms else None
        if metrics:
            out["metrics"] = metrics
        return out


_original_backward = None


def _patch_backward() -> None:
    global _original_backward
    if _original_backward is not None:
        return
    _original_backward = torch.Tensor.backward

    def backward(self, *args, **kwargs):
        if _meter is not None:
            _meter.saw_backward(self)
        return _original_backward(self, *args, **kwargs)

    torch.Tensor.backward = backward


def log(**metrics: Any) -> None:
    """Record values for the current step. `loss` replaces the one seen by `backward()`."""
    if _meter is not None:
        for k, v in metrics.items():
            _meter.metrics[k] = v.detach().clone() if isinstance(v, torch.Tensor) else v


def current_step() -> int | None:
    """The step being run, counted from the start of the script. Correct during replay too."""
    return _meter.step if _meter is not None else _plain_step


class _IndexTap:
    """Stands in for a DataLoader's batch sampler and remembers the indices it handed out."""

    def __init__(self, inner: Iterable):
        self.inner = inner
        self.seen: deque = deque()

    def __iter__(self):
        self.seen.clear()
        for indices in self.inner:
            indices = list(indices)
            self.seen.append(indices)
            yield indices

    def __len__(self):
        return len(self.inner)

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def _tap(loader: Any) -> _IndexTap | None:
    if not isinstance(loader, torch.utils.data.DataLoader) or loader.batch_sampler is None:
        return None
    if isinstance(loader.batch_sampler, _IndexTap):
        return loader.batch_sampler
    tap = _IndexTap(loader.batch_sampler)
    object.__setattr__(loader, "batch_sampler", tap)  # DataLoader forbids plain assignment
    return tap


class Recorder:
    def __init__(self, root, budget_gb: float, overhead: float, every: int | None):
        script = getattr(sys.modules.get("__main__"), "__file__", None)
        meta = {
            "script": str(Path(script).resolve()) if script else None,
            "argv": sys.argv[1:],
            "cwd": os.getcwd(),
            "started": time.time(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": f"{platform.system()} {platform.machine()}",
            "threads": torch.get_num_threads(),
        }
        if script:
            meta["source"] = Path(script).read_text(errors="replace")
        self.writer = Writer(root, meta, budget_gb * 1e9)
        self.overhead, self.every = overhead, every
        self.step = 0
        self.segments = 0
        self.last_checkpoint = 0
        self.trained = 0.0
        self.checkpoint_cost = 0.0
        self._open: tuple[Meter, float] | None = None
        self._unread: list[tuple[Meter, float]] = []
        self._last_read = time.perf_counter()
        atexit.register(self.close)
        print(f"hindstep: recording to {self.writer.dir}", file=sys.stderr)

    def _checkpoint_due(self) -> bool:
        gap = self.step - self.last_checkpoint
        if self.every is not None:
            return gap >= self.every
        return gap >= 1000 or self.trained * self.overhead >= self.checkpoint_cost

    def _checkpoint(self, objects: dict, segment: int, pinned: bool) -> None:
        start = time.perf_counter()
        snapshot = st.capture(objects)
        self.writer.checkpoint(self.step, segment, snapshot, st.digest(snapshot), pinned)
        self.checkpoint_cost = time.perf_counter() - start
        self.trained = 0.0
        self.last_checkpoint = self.step

    def finish_step(self) -> None:
        if self._open is None:
            return
        meter, start = self._open
        self._open = None
        meter.__exit__()
        seconds = time.perf_counter() - start
        self.trained += seconds
        self.step += 1
        self._unread.append((meter, seconds))
        # Reading a loss makes the CPU wait until the GPU has nothing left to do. Values on a GPU
        # are therefore read about once a second. A killed process loses the last of them.
        on_cpu = all(x.device.type == "cpu" for x in meter.losses)
        if on_cpu or time.perf_counter() - self._last_read > READ_EVERY:
            self._write_ends()

    def _write_ends(self) -> None:
        while self._unread:
            meter, seconds = self._unread.pop(0)
            self.writer.end({**meter.result(), "seconds": round(seconds, 6)})
        self._last_read = time.perf_counter()

    def close(self) -> None:
        self.finish_step()
        self._write_ends()

    def run(self, loader: Any, epochs: int, objects: dict, enumerated: bool) -> Iterator:
        segment = self.segments
        self.segments += 1
        tap = _tap(loader)
        first = True
        position = 0
        try:
            for epoch in range(epochs):
                sampler = getattr(loader, "sampler", None)
                if epochs > 1 and hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)
                for batch in loader:
                    ids = tap.seen.popleft() if tap is not None and tap.seen else None
                    if ids is not None and len(ids) != st.batch_size(batch):
                        ids = None
                    if first or self._checkpoint_due():
                        self._checkpoint(objects, segment, pinned=first)
                        first = False
                    self.writer.begin(self.step, segment, batch, st.get_rng(), ids)
                    meter = Meter(self.step, objects)
                    meter.__enter__()
                    self._open = (meter, time.perf_counter())
                    try:
                        yield (position, batch) if enumerated else batch
                    finally:
                        self.finish_step()
                    position += 1
        finally:
            self._write_ends()


def steps(
    loader: Iterable,
    *,
    epochs: int = 1,
    enumerate: bool = False,
    root: str | os.PathLike = ROOT,
    budget_gb: float = 10.0,
    overhead: float = 0.05,
    checkpoint_every: int | None = None,
    **objects: Any,
) -> Iterator:
    """Iterate over `loader`, recording enough to replay any step later.

    Pass everything the loop body changes by keyword: `model=`, `optimizer=`, and also schedulers,
    gradient scalers, EMA copies or `torch.Generator`s. Names are free; values need to be modules,
    generators, or have `state_dict` and `load_state_dict`.

    epochs            go over the loader this many times in one loop
    enumerate         yield `(index, batch)`; use this instead of the builtin, which cannot know
                      the right index during replay
    budget_gb         disk budget for one recording
    overhead          share of training time to spend on checkpoints
    checkpoint_every  checkpoint at a fixed interval instead
    """
    global _recorder
    for name, obj in objects.items():
        ok = isinstance(obj, torch.nn.Module | torch.Generator)
        if not ok and not (hasattr(obj, "state_dict") and hasattr(obj, "load_state_dict")):
            raise TypeError(f"{name}= has no state_dict/load_state_dict, so it cannot be restored")
    if not any(isinstance(o, torch.nn.Module) for o in objects.values()):
        raise TypeError("pass the model being trained, e.g. hindstep.steps(loader, model=model)")

    if _replayer is not None:
        return _replayer.attach(objects, enumerate)
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed:
        warnings.warn("hindstep does not record distributed training yet", stacklevel=2)
    if distributed or os.environ.get("HINDSTEP") == "0":
        return _plain(loader, epochs, enumerate)
    if _recorder is None:
        _recorder = Recorder(root, budget_gb, overhead, checkpoint_every)
    return _recorder.run(loader, epochs, objects, enumerate)


def _plain(loader: Iterable, epochs: int, enumerated: bool) -> Iterator:
    global _plain_step
    position = 0
    for epoch in range(epochs):
        sampler = getattr(loader, "sampler", None)
        if epochs > 1 and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            _plain_step = 0 if _plain_step is None else _plain_step + 1
            yield (position, batch) if enumerated else batch
            position += 1
