import pytest

from hindstep.why import find_spikes, investigate

BODY = """
model = nn.Linear(8, 1)
opt = torch.optim.SGD(model.parameters(), lr={lr})
for x, y in hindstep.steps(load(data({data})), epochs=4, model=model, optimizer=opt):
    loss = (model(x) - y).{loss}
    {guard}
    opt.zero_grad(); loss.backward(); {clip}; opt.step()
"""


def script(lr=0.05, data="bad=77", loss="square().mean()", guard="", clip="pass"):
    return BODY.format(lr=lr, data=data, loss=loss, guard=guard, clip=clip)


def step_with(run, index, after=20):
    return next(s for s, b in sorted(run.begins.items()) if index in b["ids"] and s >= after)


def test_bad_example_in_the_same_step(record):
    run = record(
        script(data="bad=77, scale=100.0", clip="nn.utils.clip_grad_norm_(model.parameters(), 0.1)")
    )
    t = step_with(run, 77, 80)
    assert t in find_spikes(run)
    report = investigate(run, t)
    assert (report["verdict"], report["culprit_step"], report["ids"]) == ("data", t, [77])
    assert not report["control_failed"]


def test_damage_done_by_an_earlier_step(record):
    run = record(script())
    s = step_with(run, 77)
    report = investigate(run, s + 3)
    assert (report["verdict"], report["culprit_step"], report["ids"]) == ("data", s, [77])


def test_two_bad_examples_are_both_found(record):
    run = record("""
    model = nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x = torch.randn(1600, 8); y = x.sum(1, keepdim=True) + 0.3 * torch.randn(1600, 1)
    x[1203] = float("nan"); x[1210] = float("nan")
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=32)
    for x, y in hindstep.steps(loader, model=model, optimizer=opt):
        loss = (model(x) - y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    """)
    report = investigate(run, 37)
    assert report["ids"] == [1203, 1210]


@pytest.mark.parametrize("guard", ["if not loss.isfinite(): break", "assert loss.isfinite()"])
def test_loop_that_stops_on_nan(record, guard):
    source = script(data="bad=300, scale=float('nan')", guard=guard)
    run = record(source.replace("load(data(", "plain(data("), expect=AssertionError)
    assert max(run.begins) == 300 // 16
    report = investigate(run, 300 // 16)
    assert (report["verdict"], report["ids"]) == ("data", [300])


def test_one_update_that_is_too_large(record):
    run = record("""
    model = nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 400.0 if s == 50 else 1.0)
    for x, y in hindstep.steps(load(data()), epochs=2, model=model, optimizer=opt, sched=sched):
        loss = (model(x) - y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    """)
    report = investigate(run, 51)
    assert (report["verdict"], report["culprit_step"]) == ("step_size", 50)


def test_learning_rate_too_high_throughout(record):
    run = record("""
    model = nn.Linear(8, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 if s < 40 else 40.0)
    for x, y in hindstep.steps(load(data()), epochs=2, model=model, optimizer=opt, sched=sched):
        loss = (model(x) - y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    """)
    report = investigate(run, find_spikes(run)[0] + 4)
    assert report["verdict"] in ("learning_rate", "step_size")


def test_healthy_step(record):
    run = record(script(data=""))
    assert investigate(run, 100)["verdict"] == "healthy"


def test_inexact_replay_needs_a_tolerance(record):
    from hindstep.replay import Drift

    # Unseeded noise stands in for GPU kernels that round differently every time.
    source = script(data="bad=300, scale=100.0").replace("load(data(", "plain(data(")
    source = source.replace("square().mean()", "square().mean() * (1 + 1e-6 * noise())")
    noise = "import os\nnoise = lambda: int.from_bytes(os.urandom(2), 'big') / 65536\n"
    run = record(noise + source)
    with pytest.raises(Drift, match="--tolerance"):
        investigate(run, 20)
    report = investigate(run, 20, tolerance=1e-2)
    assert (report["culprit_step"], report["ids"]) == (18, [300])
    assert 0 < report["drift"] < 1e-2
