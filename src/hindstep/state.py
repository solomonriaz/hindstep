"""Capturing and restoring training state exactly."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import random
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch


def tree_map(fn: Callable[[Any], Any], tree: Any) -> Any:
    """Apply fn to every leaf of nested containers, keeping the container types."""
    if isinstance(tree, torch.Tensor | np.ndarray):
        return fn(tree)
    if isinstance(tree, Mapping):
        items = {k: tree_map(fn, v) for k, v in tree.items()}
        if type(tree) is dict:
            return items
        out = copy.copy(tree)
        for k, v in items.items():
            out[k] = v
        return out
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(tree_map(fn, v) for v in tree))
    if isinstance(tree, list | tuple):
        return type(tree)(tree_map(fn, v) for v in tree)
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        out = copy.copy(tree)
        for f in dataclasses.fields(tree):
            object.__setattr__(out, f.name, tree_map(fn, getattr(tree, f.name)))
        return out
    return fn(tree)


def tree_leaves(tree: Any) -> list[Any]:
    leaves: list[Any] = []
    tree_map(leaves.append, tree)
    return leaves


def clone(tree: Any) -> Any:
    def leaf(x):
        if isinstance(x, torch.Tensor):
            return x.detach().clone()
        return copy.deepcopy(x)

    return tree_map(leaf, tree)


# -- batches ------------------------------------------------------------------------------------


def batch_size(batch: Any) -> int | None:
    """The leading dimension most arrays in the batch share, or None."""
    sizes = Counter(
        x.shape[0]
        for x in tree_leaves(batch)
        if isinstance(x, torch.Tensor | np.ndarray) and x.ndim
    )
    return sizes.most_common(1)[0][0] if sizes else None


def replace_rows(batch: Any, rows: list[int], donor: Any) -> Any | None:
    """Return batch with the given rows taken from donor, or None if the two do not line up."""
    size = batch_size(batch)
    if size is None or batch_size(donor) != size:
        return None
    replaced = set(rows)

    def merge(a, b):
        if isinstance(a, torch.Tensor | np.ndarray):
            if a.ndim == 0 or a.shape[0] != size:
                return a
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("shape mismatch")
            out = a.clone() if isinstance(a, torch.Tensor) else a.copy()
            out[rows] = b[rows]
            return out
        if isinstance(a, Mapping):
            merged = {k: merge(v, b[k]) for k, v in a.items()}
            if type(a) is dict:
                return merged
            out = copy.copy(a)
            for k, v in merged.items():
                out[k] = v
            return out
        if isinstance(a, tuple) and hasattr(a, "_fields"):
            return type(a)(*(merge(x, y) for x, y in zip(a, b, strict=True)))
        if isinstance(a, list | tuple):
            if len(a) == size and not any(isinstance(x, torch.Tensor) for x in a):
                return type(a)(b[i] if i in replaced else x for i, x in enumerate(a))
            return type(a)(merge(x, y) for x, y in zip(a, b, strict=True))
        if dataclasses.is_dataclass(a) and not isinstance(a, type):
            out = copy.copy(a)
            for f in dataclasses.fields(a):
                merged = merge(getattr(a, f.name), getattr(b, f.name))
                object.__setattr__(out, f.name, merged)
            return out
        return a

    try:
        return merge(batch, donor)
    except (ValueError, KeyError, IndexError, AttributeError):
        return None


# -- random number generators -------------------------------------------------------------------


def get_rng() -> dict[str, Any]:
    version, internal, gauss = random.getstate()
    name, keys, pos, has_gauss, cached = np.random.get_state()
    rng = {
        "torch": torch.get_rng_state(),
        "python": [version, torch.tensor(internal, dtype=torch.int64), gauss],
        "numpy": [name, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, float(cached)],
    }
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        rng["mps"] = torch.mps.get_rng_state()
    return rng


def set_rng(rng: dict[str, Any]) -> None:
    torch.set_rng_state(rng["torch"])
    version, internal, gauss = rng["python"]
    random.setstate((version, tuple(internal.tolist()), gauss))
    name, keys, pos, has_gauss, cached = rng["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    if "cuda" in rng:
        torch.cuda.set_rng_state_all(rng["cuda"])
    if "mps" in rng:
        torch.mps.set_rng_state(rng["mps"])


# -- models, optimizers and everything else -----------------------------------------------------


def _capture_module(module: torch.nn.Module) -> dict[str, Any]:
    params = dict(module.named_parameters())
    return {
        "params": {k: p.detach().clone() for k, p in params.items()},
        "grads": {k: p.grad.detach().clone() for k, p in params.items() if p.grad is not None},
        "requires_grad": {k: p.requires_grad for k, p in params.items()},
        "buffers": {k: b.detach().clone() for k, b in module.named_buffers()},
        "training": {k: m.training for k, m in module.named_modules()},
    }


def _restore_module(module: torch.nn.Module, saved: dict[str, Any]) -> None:
    params = dict(module.named_parameters())
    buffers = dict(module.named_buffers())
    if params.keys() != saved["params"].keys() or buffers.keys() != saved["buffers"].keys():
        raise RuntimeError("the model built by the script does not match the recorded one")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(saved["params"][k])
            grad = saved["grads"].get(k)
            p.grad = None if grad is None else grad.to(p.device, copy=True)
            p.requires_grad_(saved["requires_grad"][k])
        for k, b in buffers.items():
            b.copy_(saved["buffers"][k])
    for k, m in module.named_modules():
        m.training = saved["training"][k]


def capture(objects: dict[str, Any]) -> dict[str, Any]:
    """Snapshot every object; nothing in the result aliases live state."""
    out = {}
    for name, obj in objects.items():
        if isinstance(obj, torch.nn.Module):
            out[name] = _capture_module(obj)
        elif isinstance(obj, torch.Generator):
            out[name] = obj.get_state()
        else:
            out[name] = clone(obj.state_dict())
    return out


def restore(objects: dict[str, Any], snapshot: dict[str, Any]) -> None:
    if objects.keys() != snapshot.keys():
        raise RuntimeError(
            f"the script passed {sorted(objects)} to hindstep.steps, "
            f"but the recording has {sorted(snapshot)}"
        )
    for name, obj in objects.items():
        if isinstance(obj, torch.nn.Module):
            _restore_module(obj, snapshot[name])
        elif isinstance(obj, torch.Generator):
            obj.set_state(snapshot[name])
        else:
            # Optimizers adopt the tensors they are given and then update them in place.
            obj.load_state_dict(clone(snapshot[name]))


def digest(tree: Any) -> str:
    h = hashlib.blake2b(digest_size=16)

    def walk(x):
        if isinstance(x, torch.Tensor):
            h.update(f"{x.dtype}{tuple(x.shape)}".encode())
            if x.numel():
                flat = x.detach().cpu().contiguous().reshape(-1)
                h.update(flat.view(torch.uint8).numpy())
        elif isinstance(x, Mapping):
            for k in sorted(x, key=str):
                h.update(f"{k}=".encode())
                walk(x[k])
        elif isinstance(x, list | tuple):
            h.update(f"[{len(x)}".encode())
            for v in x:
                walk(v)
        else:
            h.update(repr(x).encode())

    walk(tree)
    return h.hexdigest()
