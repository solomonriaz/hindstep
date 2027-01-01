# Exact replay

`hindstep verify` replays a recording and compares every loss, and every checkpoint's full state, bit
for bit. If it reports drift, one of these is usually why.

**State that hindstep does not know about.** Anything the loop body changes and later reads has to be
passed to `hindstep.steps`: schedulers, gradient scalers, EMA copies, `torch.Generator`s. Anything
with `state_dict` and `load_state_dict` works.

**Counters.** `for i, batch in enumerate(hindstep.steps(...))` counts from 0 during replay, whatever
the step. Use `hindstep.steps(..., enumerate=True)` or `hindstep.current_step()`.

**Nondeterministic operations.** Some GPU kernels give slightly different sums each time. Try
`torch.use_deterministic_algorithms(True)` in the script. If that does not help, `--tolerance 0.01`
accepts losses within 1% of the recorded ones, and the report says how far off they were. On Apple
GPUs (PyTorch 2.16, M4) the gradient of `nn.Embedding` is such an operation: it rounds differently on
every call, with or without hindstep.

**A changed script.** Replay runs the script as it is now. hindstep warns if it was edited.

**Thread settings.** On builds with MKL, `torch.set_num_threads(n)` can change results even when `n`
is already the current value. Call it in the script, or not at all, but not only some of the time.

## Loops

With an outer loop over epochs, each `hindstep.steps` call is a segment. Replaying a step in the third
epoch starts the script from the top, and the first two loops yield nothing. Code between the loops
still runs, so it has to cope with an epoch that had no steps. To avoid that, let hindstep do the
epochs:

    for batch in hindstep.steps(loader, epochs=10, model=model, optimizer=optimizer):

`why` looks back no further than the start of a segment, so this also gives it more to work with.

Since the script runs again, so do its side effects before the loop, such as starting an experiment
tracker. Code after the loop does not run.

If the loss is not what `backward()` is called on, or the loop stops before calling it, report it with
`hindstep.log(loss=loss)`. Other values passed to `log` are kept with the step.

Set `HINDSTEP=0` to turn recording off.
