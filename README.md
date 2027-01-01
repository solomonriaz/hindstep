# hindstep

A time-travel debugger for PyTorch training runs.

The loss spiked at step 244. hindstep goes back to that step, runs it again with one thing changed
at a time, and tells you what caused it:

```
$ hindstep why
step 244: loss 5.162, normally around 0.4871

  ok      0.4854  same weights, batch from step 243
  ok      0.4855  only dataset example 2741 of step 244 replaced
  BAD      5.162  control: the 31 other examples replaced instead

Cause: 1 of 32 examples at step 244 (dataset index: 2741)
First abnormal output: 0 (RMS 29.22, with a healthy batch 0.6315)

35 steps replayed in 1.4s
```

That is real output from [`examples/bad_example.py`](examples/bad_example.py), where one of 4,096
images was never scaled from 0-255 to 0-1.

![The timeline: a loss curve with a spike at step 244, and a fork without the bad example that has no spike](docs/timeline.png)

## Use

Wrap your data loader and name the things your loop changes:

```python
import hindstep

for x, y in hindstep.steps(loader, model=model, optimizer=optimizer, scheduler=scheduler):
    loss = F.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
```

Run the script as usual. When something looks wrong:

| Command | What it does |
|---|---|
| `hindstep show` | lists steps with unusual losses |
| `hindstep why [STEP]` | finds the cause by experiment |
| `hindstep at STEP` | replays to a step and prints every module's output and gradient size |
| `hindstep at STEP --pdb` | stops in your own loop body, at that step, in the debugger |
| `hindstep fork STEP --drop 2741` | continues from there without an example, or with `--lr`, `--lr-scale` |
| `hindstep verify` | replays the whole run and checks that it is bit-identical |
| `hindstep ui` | opens the timeline in a browser |

Commands use the latest recording unless you pass `--run`. Recordings are in `.hindstep/`.

## Install

Not on PyPI yet.

```
git clone https://github.com/solomonriaz/hindstep
pip install ./hindstep
```

Needs Python 3.10 and PyTorch 2.4 or later.

## How it works

hindstep saves each batch and the random state before every step, and a full checkpoint now and then.
To replay, it runs your script again. When the script reaches the loop, the iterator restores a
checkpoint and decides what the loop body sees next, as often as it likes. So the code being tested
is your own, not a copy of it.

`why` then works like a careful person would. It puts a healthy batch on the same weights. If that
helps, the batch is to blame, and it narrows down which examples. If not, the weights were already
damaged, so it looks for the update that did it and tries a different batch and a smaller learning
rate there. If nothing helps, it says so. [docs/design.md](docs/design.md) has the details.

## How well it works

**Finding causes.** [`benchmarks/faults.py`](benchmarks/faults.py) trains small classifiers, breaks
each one in a known way, and checks the answer: 40 runs per fault.

| Fault | Right | Wrong | No spike* |
|---|---:|---:|---:|
| corrupt example, asked about its own step | 29 | 0 | 11 |
| corrupt example, asked 2-5 steps later | 35 | 0 | 5 |
| NaN target, asked one step later | 40 | 0 | 0 |
| one update at 300x the learning rate | 40 | 0 | 0 |
| no fault | 40 | 0 | 0 |

\* The fault did not move the loss out of its normal range, so there was nothing to explain.

These are small models with a single, clear fault. Real failures are messier; expect "inconclusive"
more often.

**Cost.** A 1.9M-parameter GPT on a 4-core CPU, 60 steps, three runs each
([`benchmarks/overhead.py`](benchmarks/overhead.py)): 11.5, 14.2 and 14.5 s without recording; 14.5,
14.6 and 15.3 s with it. The medians differ by 3%, less than the noise between runs. The recording
took 256 MB, nearly all of it checkpoints. `budget_gb` caps the size (10 by default). The same
benchmark on an Apple M4 GPU was too noisy to show a difference: 5.7, 7.1 and 12.9 s without
recording; 6.1, 6.6 and 8.8 s with it.

## Limits

- **One process.** Distributed training is not recorded yet.
- **Bit-identical replay needs the same machine and library versions**, and operations that are
  deterministic. On CPU everything tested so far is. On an Apple M4 GPU a small convolutional network
  is too, but the GPT example is not: the gradient of `nn.Embedding` rounds differently on every call
  there. `--tolerance 0.01` accepts that; 100 replayed steps stayed within 2.1e-7 of the recorded
  losses.
- **CUDA is untested.** The code is there, but nobody has run it yet. Reports are welcome.
- **State you do not mention is not restored**, such as a counter your loop keeps. `hindstep verify`
  and the check before every `why` exist to catch that. See [docs/replay.md](docs/replay.md).
- **Batches are stored**, so recordings contain your training data.

## Related work

[Flor](https://github.com/ucbrise/flor) pioneered record and replay for training, and uses it to add
log statements after the fact. [trainscope](https://pypi.org/project/trainscope/) records statistics
per layer and names the one that broke first; it covers more kinds of training than hindstep does.
hindstep is for the next question: would it still have happened without this?

## License

MIT
