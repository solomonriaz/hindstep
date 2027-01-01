"""The hindstep command."""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path

from . import __version__
from .fork import Change, fork
from .probe import Probe
from .replay import Replayer, Step, forward, verify
from .store import ROOT, Run, RunError, find_run, run_dirs, write_json
from .why import describe, find_spikes, investigate


def _f(x) -> str:
    return "-" if x is None else f"{float(x):.4g}"


def _open(args) -> Run:
    return Run(find_run(args.run, args.root), args.trust_pickles)


def cmd_run(args) -> None:
    sys.argv = [args.script, *args.args]
    sys.path.insert(0, str(Path(args.script).resolve().parent))
    runpy.run_path(args.script, run_name="__main__")


def cmd_runs(args) -> None:
    dirs = run_dirs(args.root)
    if not dirs:
        raise RunError(f"no recordings in {Path(args.root).resolve()}")
    print(f"{'run':>5}  {'started':16}  {'steps':>7}  {'last loss':>10}  {'size':>8}  script")
    for d in dirs:
        run = Run(d)
        started = time.strftime("%Y-%m-%d %H:%M", time.localtime(run.meta["started"]))
        size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / 1e6
        last = run.ends[max(run.ends)]["loss"] if run.ends else None
        name = Path(run.meta["script"] or "?").name
        print(f"{d.name:>5}  {started}  {len(run):>7}  {_f(last):>10}  {size:>6.1f}MB  {name}")


def cmd_show(args) -> None:
    run = _open(args)
    spikes = find_spikes(run)
    print(f"run {run.dir.name}: {len(run)} steps, {len(run.checkpoints)} checkpoints")
    unfinished = sorted(run.begins.keys() - run.ends.keys())
    if unfinished:
        print(f"step {unfinished[-1]} started but never finished")
    if not spikes:
        print("no unusual losses")
    for s in spikes[:20]:
        print(f"  step {s}: loss {_f(run.ends[s]['loss'])}")
    if spikes:
        print(f"\nnext: hindstep why {spikes[0]}")


def cmd_why(args) -> None:
    run = _open(args)
    step = args.step
    if step is None:
        spikes = find_spikes(run)
        if not spikes:
            raise RunError("no unusual losses in this run; name a step to look at it anyway")
        step = spikes[0]
    started = time.perf_counter()
    report = investigate(run, step, args.window, args.show_output, args.tolerance)
    print(describe(report, run))
    seconds = time.perf_counter() - started
    print(f"\n{report['steps_replayed']} steps replayed in {seconds:.1f}s")
    write_json(run.dir / "why" / f"{step}.json", {**report, "text": describe(report, run)})


def cmd_at(args) -> None:
    run = _open(args)
    step = args.step
    probe = Probe()

    def program(r):
        state = yield from forward(r, run.checkpoint_before(step), step)
        batch, rng = run.inputs(step)
        return (yield Step(step, batch, rng, restore=state, probe=probe, breakpoint=args.pdb))

    r = Replayer(run, run.segment(step), args.show_output or args.pdb, args.tolerance)
    out = r.execute(program)
    print(f"step {step}: loss {_f(out.loss)} (recorded {_f(run.loss(step))})")
    print(f"gradient norm {_f(out.row['grad_norm'])}, learning rate {_f(out.row['lr'])}")
    ids = run.begins[step].get("ids")
    if ids:
        print(f"dataset indices {ids}")
    print(f"\n{'output RMS':>12}  module")
    for name, value in probe.outputs.items():
        print(f"{_f(value):>12}  {name}")
    print(f"\n{'grad RMS':>12}  parameter")
    for name, value in probe.grads.items():
        print(f"{_f(value):>12}  {name}")


def cmd_fork(args) -> None:
    run = _open(args)
    change = Change(args.lr, args.lr_scale, set(args.drop))
    result = fork(run, args.step, args.steps, change, args.show_output, args.tolerance)
    forks = run.dir / "forks"
    number = len(list(forks.glob("*.json"))) + 1
    write_json(forks / f"{number}.json", result)
    print(f"fork {number} of run {run.dir.name} at step {args.step}: {result['change']}\n")
    rows = result["rows"]
    print(f"{'step':>7}  {'original':>10}  {'fork':>10}")
    stride = max(1, len(rows) // 12)
    for i, row in enumerate(rows):
        if i % stride == 0 or i == len(rows) - 1:
            print(f"{row['step']:>7}  {_f(run.loss(row['step'])):>10}  {_f(row['loss']):>10}")


def cmd_verify(args) -> None:
    run = _open(args)
    for segment in sorted({b["segment"] for b in run.begins.values()}):
        steps = [s for s in run.segment_steps(segment) if s in run.ends]
        if not steps:
            continue
        if run.checkpoint_before(steps[0]) != steps[0]:
            raise RunError("the start of this recording was dropped to stay within budget_gb")
        r = Replayer(run, segment, args.show_output, args.tolerance)
        result = r.execute(lambda r, steps=steps: verify(r, steps))
        where = f"steps {steps[0]}-{steps[-1]}"
        if r.drift:
            print(f"{where}: {result['steps']} losses agree within {r.drift:.2g} relative")
        else:
            states = f" and {result['states']} training states" if result["states"] else ""
            print(
                f"{where}: {result['steps']} losses{states} are bit-identical "
                f"({result['seconds']:.1f}s)"
            )


def cmd_ui(args) -> None:
    from .ui import serve

    serve(_open(args), args.port, args.no_browser)


def cmd_export(args) -> None:
    from .ui import page

    Path(args.out).write_text(page(_open(args)))
    print(f"wrote {args.out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hindstep", description=__import__("hindstep").__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, fn, help, replays=False, run=True):
        p = sub.add_parser(name, help=help, description=help)
        p.set_defaults(fn=fn)
        p.add_argument("--root", default=ROOT, help="where recordings are kept")
        p.set_defaults(trust_pickles=False, show_output=False)
        if run:
            p.add_argument("--run", help="number or path of a recording (default: the latest)")
        if replays:
            p.add_argument(
                "--trust-pickles",
                action="store_true",
                help="allow batches with custom classes; can execute code",
            )
            p.add_argument(
                "--tolerance",
                type=float,
                default=0.0,
                metavar="X",
                help="relative difference in loss to accept from replay (default: 0)",
            )
            p.add_argument(
                "--show-output",
                action="store_true",
                help="show what the script prints during replay",
            )
        return p

    p = command("run", cmd_run, "run a training script, the same as `python script.py`", run=False)
    p.add_argument("script")
    p.add_argument("args", nargs=argparse.REMAINDER)
    command("runs", cmd_runs, "list recordings", run=False)
    command("show", cmd_show, "summarise a recording and its unusual steps")
    p = command("why", cmd_why, "find the cause of a bad step", replays=True)
    p.add_argument("step", type=int, nargs="?", help="default: the first unusual loss")
    p.add_argument("--window", type=int, default=64, help="how many steps back to look")
    p = command("at", cmd_at, "replay to a step and look inside it", replays=True)
    p.add_argument("step", type=int)
    p.add_argument("--pdb", action="store_true", help="stop in the loop body with the debugger")
    p = command("fork", cmd_fork, "continue from a step with something changed", replays=True)
    p.add_argument("step", type=int)
    p.add_argument("--steps", type=int, help="how many steps to run (default: to the end)")
    p.add_argument("--lr", type=float, help="use this learning rate")
    p.add_argument("--lr-scale", type=float, default=1.0, help="multiply the learning rate")
    p.add_argument(
        "--drop",
        type=int,
        action="append",
        default=[],
        metavar="INDEX",
        help="replace this dataset example wherever it appears; repeatable",
    )
    command("verify", cmd_verify, "check that the whole recording replays exactly", replays=True)
    p = command("ui", cmd_ui, "open the timeline in a browser")
    p.add_argument("--port", type=int, default=7171)
    p.add_argument("--no-browser", action="store_true")
    p = command("export", cmd_export, "write the timeline to a single HTML file")
    p.add_argument("out")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except RunError as e:
        print(f"hindstep: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
