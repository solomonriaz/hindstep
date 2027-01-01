import json
import os

import pytest
import torch

from hindstep.cli import main
from hindstep.replay import Drift, Replayer, verify

LOOP = """
model = nn.Sequential(nn.Linear(8, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(32, 1))
opt = torch.optim.{optimizer}
for x, y in hindstep.steps(load(data()), model=model, optimizer=opt, checkpoint_every=7):
    loss = (model(x + 0.1 * torch.randn_like(x)) - y).square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
"""


def check(run, segment=0):
    steps = run.segment_steps(segment)
    return Replayer(run, segment).execute(lambda r: verify(r, steps))


@pytest.mark.parametrize(
    "optimizer",
    [
        "SGD(model.parameters(), lr=0.01, momentum=0.9)",
        "AdamW(model.parameters(), lr=1e-3)",
        "Adam(model.parameters(), lr=1e-3, amsgrad=True, fused=True)",
        "RMSprop(model.parameters(), lr=1e-3)",
    ],
)
def test_replay_is_bit_identical(record, optimizer):
    run = record(LOOP.format(optimizer=optimizer))
    assert len(run) == 40
    assert check(run)["states"] == 5


GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(GPU is None or "CI" in os.environ, reason="needs a real GPU")
@pytest.mark.parametrize("optimizer", ["SGD(net.parameters(), lr=0.01)", "AdamW(net.parameters())"])
def test_replay_on_gpu(record, optimizer):
    run = record(f"""
    net = nn.Sequential(
        nn.Conv1d(1, 16, 3), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.3), nn.Flatten(),
        nn.Linear(96, 1),
    ).to("{GPU}")
    opt = torch.optim.{optimizer}
    for x, y in hindstep.steps(load(data()), model=net, optimizer=opt, checkpoint_every=7):
        x, y = x.to("{GPU}"), y.to("{GPU}")
        loss = (net(x[:, None] + 0.1 * torch.randn_like(x[:, None])) - y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    """)
    assert check(run)["states"] == 5


@pytest.mark.skipif(GPU is None or "CI" in os.environ, reason="needs a real GPU")
def test_logged_gpu_tensors_can_change_in_place(record):
    run = record(f"""
    net = nn.Linear(8, 1).to("{GPU}")
    count = torch.zeros((), device="{GPU}")
    for x, y in hindstep.steps(load(data()), model=net):
        count += 1
        net(x.to("{GPU}")).sum().backward()
        hindstep.log(count=count)
    """)
    assert [run.ends[t]["metrics"]["count"] for t in range(40)] == list(range(1, 41))


def test_gradient_accumulation_enumerate_and_all_rngs(record):
    run = record("""
    model = nn.Linear(8, 1)
    opt = torch.optim.Adam(model.parameters())
    gen = torch.Generator().manual_seed(3)
    loop = hindstep.steps(load(data()), enumerate=True, model=model, optimizer=opt, gen=gen,
                          checkpoint_every=5)
    for i, (x, y) in loop:
        noise = random.random() + np.random.rand() + torch.rand(1, generator=gen)
        (((model(x) - y).square().mean() * noise) / 4).backward()
        if (i + 1) % 4 == 0:
            opt.step(); opt.zero_grad()
    """)
    assert check(run)["states"] == 7


def test_loop_per_epoch_with_scheduler_and_eval_between(record):
    run = record("""
    model = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.StepLR(opt, 1, 0.5)
    loader = load(data())
    for epoch in range(3):
        model.train()
        for x, y in hindstep.steps(loader, model=model, optimizer=opt, sched=sched):
            loss = (model(x) - y).square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval(); model(torch.randn(4, 8))
    """)
    assert len(run) == 120
    for segment in range(3):
        check(run, segment)


def test_forgotten_state_is_reported_as_drift(record):
    run = record("""
    model = nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    seen = 0
    for x, y in hindstep.steps(load(data()), model=model, optimizer=opt, checkpoint_every=10):
        seen += 1
        loss = (model(x) - y).square().mean() * (1 + seen)
        opt.zero_grad(); loss.backward(); opt.step()
    """)
    assert check(run)  # from the top the counter is right
    from hindstep.replay import forward

    def late(r):
        yield from forward(r, 20, 25)

    with pytest.raises(Drift, match="step 20"):
        Replayer(run, 0).execute(late)


def test_worker_processes_report_dataset_indices(record):
    run = record("""
    model = nn.Linear(8, 1)
    ds = data()
    if __name__ == "__main__":  # macOS starts workers by importing the script
        for x, y in hindstep.steps(load(ds, num_workers=2), model=model):
            (model(x) - y).square().mean().backward()
    """)
    from hindstep import state

    ids = [i for b in run.begins.values() for i in b["ids"]]
    assert sorted(ids) == list(range(640))
    assert state.batch_size(run.batch(0)) == 16
    assert isinstance(run.batch(0)[0], torch.Tensor)


def test_crash_keeps_the_last_step(record):
    run = record(
        """
    model = nn.Linear(8, 1)
    for x, y in hindstep.steps(load(data()), model=model):
        loss = (model(x) - y).square().mean(); loss.backward()
        if hindstep.current_step() == 12:
            raise RuntimeError("boom")
    """,
        expect=RuntimeError,
    )
    assert max(run.begins) == 12


def test_budget_thins_checkpoints_then_batches(record):
    run = record("""
    model = nn.Linear(8, 4000)
    for x, y in hindstep.steps(load(data(20000)), model=model, checkpoint_every=50,
                               budget_gb=0.002):
        model(x).mean().backward(); model.zero_grad()
    """)
    steps = [c["step"] for c in run.checkpoints]
    assert steps[0] == 0 and steps[-1] == 1200 and len(steps) < 12
    size = sum(p.stat().st_size for p in run.dir.rglob("*") if p.is_file())
    assert size < 7e6


def test_cli_fork_at_export(record, capsys):
    record(LOOP.format(optimizer="SGD(model.parameters(), lr=0.01)"))
    assert main(["fork", "20", "--steps", "5"]) == 0
    fork = json.loads(next((find() / "forks").glob("*.json")).read_text())
    from hindstep.store import Run

    run = Run(find())
    assert [r["loss"] for r in fork["rows"]] == [run.loss(s) for s in range(20, 25)]
    assert main(["fork", "20", "--lr", "0.5"]) == 0
    assert main(["at", "20"]) == 0
    assert "0.weight" in capsys.readouterr().out
    assert main(["at", "999"]) == 1


def find():
    from hindstep.store import find_run

    return find_run(None)


def test_pdb_stops_in_the_loop_body(record, monkeypatch, capsys):
    import io
    import sys

    record(LOOP.format(optimizer="SGD(model.parameters(), lr=0.01)"))
    commands = "p ('here', hindstep.current_step(), tuple(x.shape))\nc\n"
    monkeypatch.setattr(sys, "stdin", io.StringIO("n\n" + commands))
    assert main(["at", "9", "--pdb"]) == 0
    assert "('here', 9, (16, 8))" in capsys.readouterr().out


def test_thread_setting_is_left_alone(record, monkeypatch):
    # torch.set_num_threads(torch.get_num_threads()) changes results on MKL builds.
    run = record(LOOP.format(optimizer="SGD(model.parameters(), lr=0.01)"))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: pytest.fail("changed thread setting"))
    check(run)


def test_recording_can_be_turned_off(tmp_path, monkeypatch):
    import hindstep

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HINDSTEP", "0")
    model = torch.nn.Linear(1, 1)
    first = hindstep.current_step()
    seen = [hindstep.current_step() for _ in hindstep.steps(range(3), model=model)]
    base = 0 if first is None else first + 1
    assert seen == [base, base + 1, base + 2]
    assert not (tmp_path / ".hindstep").exists()
