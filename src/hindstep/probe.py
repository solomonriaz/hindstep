"""Per-module statistics for a single step."""

from __future__ import annotations

import math
from typing import Any

import torch

from .state import tree_leaves


def _rms(x: torch.Tensor) -> float:
    return x.detach().float().square().mean().sqrt().item() if x.numel() else 0.0


class Probe:
    """Records the RMS of every leaf module's output and of every parameter's raw gradient."""

    def __init__(self):
        self.outputs: dict[str, float] = {}  # in the order the modules ran
        self.grads: dict[str, float] = {}  # in the order the gradients arrived
        self._handles: list[Any] = []

    def attach(self, objects: dict[str, Any]) -> None:
        models = {n: o for n, o in objects.items() if isinstance(o, torch.nn.Module)}
        for model_name, model in models.items():
            prefix = f"{model_name}." if len(models) > 1 else ""
            for name, module in model.named_modules():
                if not any(module.children()):
                    hook = self._output_hook(prefix + (name or type(module).__name__))
                    self._handles.append(module.register_forward_hook(hook))
            for name, p in model.named_parameters():
                if p.requires_grad:
                    hook = self._grad_hook(prefix + name)
                    self._handles.append(p.register_post_accumulate_grad_hook(hook))

    def _output_hook(self, name: str):
        def hook(module, args, output):
            tensors = [
                x
                for x in tree_leaves(output)
                if isinstance(x, torch.Tensor) and x.is_floating_point()
            ]
            if tensors:
                self.outputs[name] = max((_rms(x) for x in tensors), key=_severity)

        return hook

    def _grad_hook(self, name: str):
        def hook(p):
            if p.grad is not None and not p.grad.is_sparse:
                self.grads[name] = _rms(p.grad)

        return hook

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def _severity(x: float) -> float:
    return x if math.isfinite(x) else math.inf


def first_divergence(bad: Probe, good: Probe, factor: float = 3.0) -> dict | None:
    """The first module, in execution order, whose output is out of line with a healthy step."""
    for kind, a, b in (
        ("output", bad.outputs, good.outputs),
        ("gradient", bad.grads, good.grads),
    ):
        for name, value in a.items():
            usual = b.get(name)
            if usual is None or not math.isfinite(usual):
                continue
            if not math.isfinite(value) or value > factor * max(usual, 1e-12):
                return {"kind": kind, "name": name, "value": value, "usual": usual}
    return None
