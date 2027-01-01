import os
import runpy
import sys
import textwrap

import pytest

from hindstep import session
from hindstep.store import Run, find_run

PRELUDE = """
import torch, random
import numpy as np
from torch import nn
import hindstep
torch.manual_seed(0); random.seed(0); np.random.seed(0)

def data(n=640, bad=None, scale=1000.0):
    x = torch.randn(n, 8)
    y = x @ torch.linspace(-1, 1, 8)[:, None] + 0.3 * torch.randn(n, 1)
    if bad is not None:
        x[bad] *= scale
    return torch.utils.data.TensorDataset(x, y)

def load(ds, **kw):
    return torch.utils.data.DataLoader(ds, batch_size=16, shuffle=True, **kw)

def plain(ds):
    return torch.utils.data.DataLoader(ds, batch_size=16)
"""


@pytest.fixture
def record(tmp_path, monkeypatch):
    """Run a training script with recording on and return the recording."""
    monkeypatch.chdir(tmp_path)

    def run(body, expect=None, **open_kw):
        script = tmp_path / "train.py"
        script.write_text(PRELUDE + textwrap.dedent(body))
        monkeypatch.setattr(sys, "argv", [str(script)])
        monkeypatch.setattr(session, "_recorder", None)
        try:
            runpy.run_path(str(script), run_name="__main__")
        except Exception as e:
            if expect is None or not isinstance(e, expect):
                raise
        session._recorder.finish_step()
        assert os.getcwd() == str(tmp_path)
        return Run(find_run(None), **open_kw)

    return run
