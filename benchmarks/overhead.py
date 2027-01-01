"""Time a small GPT with and without recording, alternating so that drift cancels out."""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "examples" / "tiny_gpt.py"
STEPS = 60
TIMER = """
import runpy, sys, time, torch
times = []
step = torch.optim.AdamW.step
def timed(self, *a, **k):
    times.append(time.perf_counter()); return step(self, *a, **k)
torch.optim.AdamW.step = timed
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
print("SECONDS", times[-1] - times[5])
"""


def measure(record: bool) -> tuple[float, float]:
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(
            [sys.executable, "-c", TIMER, str(SCRIPT), "--steps", str(STEPS)],
            cwd=tmp, env={**os.environ, "HINDSTEP": "1" if record else "0"},
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        size = sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file()) / 1e6
    return float(out.split("SECONDS")[1]), size


if __name__ == "__main__":
    started, off, on, size = time.time(), [], [], 0.0
    for _ in range(3):
        off.append(measure(False)[0])
        seconds, size = measure(True)
        on.append(seconds)
    a, b = statistics.median(off), statistics.median(on)
    print(json.dumps({"off": [round(x, 2) for x in off], "on": [round(x, 2) for x in on]}))
    print(f"overhead {100 * (b / a - 1):.1f}%, recording {size:.0f} MB for {STEPS} steps")
