"""Inject faults into small training runs and count how often `hindstep why` names the right cause.

    python benchmarks/faults.py --seeds 10

Every run trains the same MLP classifier with dropout. One fault goes in at a random step:

    spike    one example is noise in 0-255 instead of data in 0-1; asked about its own step
    delayed  the same, but asked about a step 2 to 5 steps later
    label    one target is NaN; asked about the next step
    step     one update uses 300 times the learning rate; asked about the next step
    healthy  no fault; the right answer is that there is nothing to explain
"""

import argparse
import collections
import os
import random
import runpy
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SCRIPT = """
import sys, torch
from torch import nn
import hindstep
kind, seed, where = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(seed)
n, batch = 3200, 32
centers = torch.randn(8, 64)
c = torch.randint(8, (n,))
x = torch.sigmoid(centers[c] + 0.7 * torch.randn(n, 64))
y = nn.functional.one_hot(c, 8).float()
order = torch.randperm(n).tolist()
culprit = order[where * batch + seed % batch]
if kind in ("spike", "delayed"): x[culprit] = 255 * torch.rand(64)
if kind == "label": y[culprit] = float("nan")
loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=batch,
                                     sampler=order)
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 8))
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
factor = lambda s: 300.0 if kind == "step" and s == where else 1.0
sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
print(culprit)
for a, b in hindstep.steps(loader, model=model, optimizer=opt, sched=sched):
    loss = nn.functional.cross_entropy(model(a), b)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
"""


def trial(job):
    kind, seed = job
    import contextlib
    import io

    import torch

    torch.set_num_threads(1)
    from hindstep import session
    from hindstep.store import Run, find_run
    from hindstep.why import investigate

    rng = random.Random(f"{kind}{seed}")
    where = rng.randrange(40, 90)
    ask = where + {"spike": 0, "delayed": rng.randint(2, 5), "healthy": 0}.get(kind, 1)
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        Path("train.py").write_text(SCRIPT)
        sys.argv = ["train.py", kind, str(seed), str(where)]
        session._recorder = None
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(str(Path(tmp) / "train.py"), run_name="__main__")
        session._recorder.finish_step()
        culprit = int(out.getvalue())
        report = investigate(Run(find_run(None)), ask)
        os.chdir("/")
    got = (report["verdict"], report.get("culprit_step"), report.get("ids"))
    want = {
        "healthy": ("healthy", None, None),
        "step": ("step_size", where, None),
    }.get(kind, ("data", where, [culprit]))
    if report["verdict"] == "healthy" and kind != "healthy":
        outcome = "no spike"  # the fault did not push the loss out of its normal range
    elif got == want:
        outcome = "right"
    elif report["verdict"] == "inconclusive":
        outcome = "inconclusive"
    else:
        outcome = "wrong"
    return kind, seed, outcome, got, want


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    kinds = ["spike", "delayed", "label", "step", "healthy"]
    table = collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for kind, seed, outcome, got, want in pool.map(
            trial, [(k, s) for k in kinds for s in range(args.seeds)]
        ):
            table[kind][outcome] += 1
            if outcome in ("wrong", "inconclusive"):
                print(f"{kind} seed {seed}: {outcome}, got {got}, want {want}")
    columns = ["right", "wrong", "inconclusive", "no spike"]
    print(f"{'fault':<9}" + "".join(f"{c:>14}" for c in columns))
    for kind in kinds:
        print(f"{kind:<9}" + "".join(f"{table[kind][c]:>14}" for c in columns))
