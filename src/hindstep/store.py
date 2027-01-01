"""On-disk layout of a recording.

run.json          script, arguments, versions, thread count
begin.jsonl       one line per step, written before it runs: where its batch and RNG state live
end.jsonl         one line per step, written after it ran: loss, gradient norm, metrics
checkpoints.jsonl one line per checkpoint: step, size, digest
packs/, ckpt/     the tensors
forks/, why/      results of investigations
"""

from __future__ import annotations

import io
import json
import math
import os
import pickle
from pathlib import Path
from typing import Any

import torch

ROOT = ".hindstep"
PACK_STEPS = 512


class RunError(Exception):
    """A problem the user can act on; printed without a traceback."""


def encode(x: Any) -> Any:
    """Floats as JSON that browsers accept: NaN and infinities become strings."""
    if isinstance(x, float) and not math.isfinite(x):
        return repr(x)
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [encode(v) for v in x]
    return x


def number(x: Any) -> float:
    return math.nan if x is None else float(x)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(encode(data), indent=1))
    os.replace(tmp, path)


def _read_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # the process died while writing the last line
    return rows


def run_dirs(root: Path | str = ROOT) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    found = [p for p in root.iterdir() if p.name.isdigit() and (p / "run.json").exists()]
    return sorted(found, key=lambda p: int(p.name))


def find_run(ref: str | None, root: Path | str = ROOT) -> Path:
    runs = run_dirs(root)
    if ref is None:
        if not runs:
            raise RunError(f"no recordings in {Path(root).resolve()}")
        return runs[-1]
    for candidate in (Path(ref), Path(root) / ref):
        if (candidate / "run.json").exists():
            return candidate
    raise RunError(f"no recording called {ref!r}; `hindstep runs` lists them")


class Writer:
    def __init__(self, root: Path | str, meta: dict, budget_bytes: float):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        number_ = max((int(p.name) for p in root.iterdir() if p.name.isdigit()), default=0) + 1
        while True:
            self.dir = root / f"{number_:03d}"
            try:
                self.dir.mkdir()
                break
            except FileExistsError:
                number_ += 1
        for sub in ("packs", "ckpt"):
            (self.dir / sub).mkdir()
        write_json(self.dir / "run.json", meta)
        self.budget = budget_bytes
        self._begin = open(self.dir / "begin.jsonl", "a")
        self._end = open(self.dir / "end.jsonl", "a")
        self._ckpt = open(self.dir / "checkpoints.jsonl", "a")
        self._pack = None
        self._pack_name = ""
        self._last_rng: dict[str, Any] = {}
        self._rng_at: dict[str, int] = {}
        self._pack_sizes: dict[str, int] = {}
        self._ckpts: list[dict] = []

    @staticmethod
    def _line(f, row: dict) -> None:
        f.write(json.dumps(encode(row)) + "\n")
        f.flush()

    def begin(self, step: int, segment: int, batch: Any, rng: dict, ids: list | None) -> None:
        name = f"{step // PACK_STEPS:06d}.pack"
        if name != self._pack_name:
            if self._pack:
                self._pack.close()
            self._pack = open(self.dir / "packs" / name, "ab")
            self._pack_name = name
            self._pack_sizes[name] = 0
            self._last_rng, self._rng_at = {}, {}
            self._enforce_budget()
        changed = {}
        for kind, value in rng.items():
            if kind not in self._last_rng or not _same(value, self._last_rng[kind]):
                changed[kind] = value
                self._last_rng[kind] = value
                self._rng_at[kind] = step
        buf = io.BytesIO()
        torch.save({"batch": batch, "rng": changed}, buf)
        offset = self._pack.tell()
        self._pack.write(buf.getbuffer())
        self._pack.flush()
        size = buf.tell()
        self._pack_sizes[name] += size
        row = {"step": step, "segment": segment, "pack": name, "offset": offset, "size": size}
        row["rng"] = dict(self._rng_at)
        if ids is not None:
            row["ids"] = ids
        self._line(self._begin, row)

    def end(self, row: dict) -> None:
        self._line(self._end, row)

    def checkpoint(
        self, step: int, segment: int, snapshot: dict, digest: str, pinned: bool
    ) -> None:
        path = self.dir / "ckpt" / f"{step:09d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(snapshot, tmp)
        os.replace(tmp, path)
        row = {"step": step, "segment": segment, "bytes": path.stat().st_size, "digest": digest}
        self._ckpts.append({**row, "pinned": pinned})
        self._line(self._ckpt, row)
        self._enforce_budget()

    def _enforce_budget(self) -> None:
        # Losing a checkpoint only makes replay longer, so those go first: always the one whose
        # removal leaves the smallest gap. Checkpoints at the start of a loop are never dropped.
        while sum(c["bytes"] for c in self._ckpts) > self.budget / 2:
            gaps = [
                (self._ckpts[i + 1]["step"] - self._ckpts[i - 1]["step"], i)
                for i in range(1, len(self._ckpts) - 1)
                if not self._ckpts[i]["pinned"]
            ]
            if not gaps:
                break
            gone = self._ckpts.pop(min(gaps)[1])
            (self.dir / "ckpt" / f"{gone['step']:09d}.pt").unlink(missing_ok=True)
        while sum(self._pack_sizes.values()) > self.budget / 2 and len(self._pack_sizes) > 1:
            oldest = min(self._pack_sizes)
            del self._pack_sizes[oldest]
            (self.dir / "packs" / oldest).unlink(missing_ok=True)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


class Run:
    """Read access to a recording."""

    def __init__(self, path: Path | str, trust_pickles: bool = False):
        self.dir = Path(path)
        self.trust = trust_pickles
        self.meta = json.loads((self.dir / "run.json").read_text())
        self.begins = {r["step"]: r for r in _read_lines(self.dir / "begin.jsonl")}
        self.ends = {r["step"]: r for r in _read_lines(self.dir / "end.jsonl")}
        self.checkpoints = [
            c
            for c in _read_lines(self.dir / "checkpoints.jsonl")
            if (self.dir / "ckpt" / f"{c['step']:09d}.pt").exists()
        ]

    def __len__(self) -> int:
        return len(self.begins)

    def loss(self, step: int) -> float:
        return number(self.ends.get(step, {}).get("loss"))

    def segment(self, step: int) -> int:
        if step not in self.begins:
            last = max(self.begins, default=-1)
            raise RunError(f"step {step} was not recorded; this run has steps 0 to {last}")
        return self.begins[step]["segment"]

    def segment_steps(self, segment: int) -> list[int]:
        return sorted(s for s, r in self.begins.items() if r["segment"] == segment)

    def checkpoint_before(self, step: int) -> int:
        """The latest checkpoint from which every step up to `step` can still be replayed."""
        segment = self.segment(step)
        usable = [
            c["step"] for c in self.checkpoints if c["segment"] == segment and c["step"] <= step
        ]
        if not usable:
            raise RunError(f"no checkpoint left from which step {step} can be reached")
        start = max(usable)
        if not (self.dir / "packs" / self.begins[start]["pack"]).exists():
            raise RunError(f"the batches around step {step} were dropped to stay within budget_gb")
        return start

    def _load(self, source: Any, map_location: str | None = None) -> Any:
        try:
            return torch.load(source, weights_only=not self.trust, map_location=map_location)
        except pickle.UnpicklingError as e:
            raise RunError(
                "this recording contains custom Python objects. Loading them can run arbitrary "
                "code; pass --trust-pickles if you made this recording yourself"
            ) from e

    def _payload(self, step: int) -> dict:
        row = self.begins[step]
        with open(self.dir / "packs" / row["pack"], "rb") as f:
            f.seek(row["offset"])
            return self._load(io.BytesIO(f.read(row["size"])))

    def batch(self, step: int) -> Any:
        return self._payload(step)["batch"]

    def inputs(self, step: int) -> tuple[Any, dict]:
        """The batch and the RNG state a step started from."""
        own = self._payload(step)
        rng = {}
        for kind, at in self.begins[step]["rng"].items():
            rng[kind] = own["rng"][kind] if at == step else self._payload(at)["rng"][kind]
        return own["batch"], rng

    def load_checkpoint(self, step: int) -> dict:
        return self._load(self.dir / "ckpt" / f"{step:09d}.pt", "cpu")
