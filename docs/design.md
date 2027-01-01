# Design

## Problem

A training run goes wrong at step 4,812. The loss curve says when, not why. The usual answer is to
add logging, start again and hope it happens twice. Statistics recorded during the run help, but they
only show what moved together. To know the cause you have to run the step again with one thing changed.

## Idea

hindstep wraps the data loader:

    for batch in hindstep.steps(loader, model=model, optimizer=opt):
        ...

An iterator decides what the loop body sees next and how often it runs. While recording, it saves the
batch and the random state before each step, and the full training state now and then. On replay the
script runs again from the top, but when it reaches the loop the iterator restores a checkpoint and
feeds the body whatever the investigation needs: the same step twice, a batch with one example
swapped, a step at a tenth of the learning rate. The code under test is always the user's own.

## Goals

- One changed line in a plain PyTorch script.
- Replay that is bit-identical on the same machine and software, and checked rather than assumed.
- Causes established by experiment, each with a control.
- "I don't know" as a possible answer.

Not goals: experiment tracking, distributed training (for now), replay across different hardware.

## Approaches considered

1. **Passive statistics.** Record norms per layer and look for the first jump. Cheap, but it can only
   correlate. Existing tools cover this well.
2. **A `train_step(state, batch)` function or Trainer class.** Easy to replay, but everyone has to
   restructure their script.
3. **Process snapshots (fork/CRIU).** Needs no cooperation, but does not work with GPU state and ties
   recordings to one machine's kernel.
4. **Owning the iterator.** Chosen. Almost no change to the script, and full control over replay. The
   cost: state hindstep is not told about is not restored, so `verify` exists to catch that.

## What is recorded

| When | What |
|---|---|
| before every step | the batch, dataset indices, RNG state (torch, CUDA, MPS, numpy, python) |
| after every step | loss, gradient norm, learning rate, metrics passed to `hindstep.log` |
| at loop start, then adaptively | parameters, buffers, gradients, optimizer and any extra state, plus a digest |

Checkpoints are spaced so that writing them stays near a target share of training time (5% by
default). Batches go in append-only packs. When the run exceeds its disk budget, checkpoints are
thinned first (replay gets longer, nothing is lost), then the oldest batches go.

## Finding a cause

Let *t* be the bad step, and "healthy" mean a loss inside the normal range of the steps before it.

1. Replay up to *t*. Every loss must match the recording bit for bit; otherwise stop and say so.
2. Keep the weights, swap in earlier healthy batches. If the loss is healthy, the weights were fine
   and **the batch at *t*** is to blame.
3. Otherwise the weights were already damaged. Evaluate batch *t* on the weights before each earlier
   step to find the update *s* that broke them, then swap the batch at *s*. If that heals step *t*,
   **the batch at *s*** is to blame.
4. If no swap helps, shrink the learning rate at *s*, then over the whole window. If that heals step
   *t*, **the step size** is to blame.
5. Otherwise report that the result is inconclusive.

When a batch is to blame, delta debugging finds a smallest set of examples whose replacement heals the
step. Replacing the same number of *other* examples is the control, and must not heal it.
Examples are replaced, not removed, so that shapes and random draws stay the same.

## Security

Replay executes the recorded script. Recordings are loaded with `weights_only=True`; batches holding
custom classes need `--trust-pickles`.
