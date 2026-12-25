"""The branch masks of `_atan_ratio` must tolerate being evaluated with different rounding."""
import os
import sys

import numpy as np
import pytest
import torch

from OkadaTorch import SRECTF


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compiled_equals_eager_where_the_arctangent_switches_form(dtype, monkeypatch):
    # Dip 45 and a surface rupture: |num| = |den| in the A5 arctangent along the
    # whole trace line.  In OkadaJAX one corner lost pi/4 (0.125 x slip) under jit.
    dip = torch.deg2rad(torch.tensor(45.0, dtype=dtype))
    sd, cd = torch.sin(dip), torch.cos(dip)
    y0 = np.asarray(50.0 * np.cos(np.pi / 4), {torch.float32: np.float32, torch.float64: np.float64}[dtype])
    x, y = (torch.tensor(a.ravel(), dtype=dtype) for a in np.meshgrid(
        [-1000.0, -100.0, -10.0, 110.0, 200.0], y0 + np.arange(-60, 61) * np.spacing(y0)))
    dep = torch.tensor(50.0 * np.sin(np.pi / 4), dtype=dtype)
    f = lambda x, y, dep, sd, cd: torch.stack(
        SRECTF(0.5, x, y, dep, 100.0, 50.0, sd, cd, 1.0, 0.0, 0.0, compute_strain=False))
    args = (x, y, dep, sd, cd)
    if "CONDA_PREFIX" not in os.environ:       # torch 2.7's CPU backend needs it in a conda build
        monkeypatch.setenv("CONDA_PREFIX", sys.prefix)
    eager = f(*args)
    assert (torch.compile(f)(*args) - eager).abs().max() < 1e-3
    assert (torch.func.vmap(f, in_dims=(0, 0, None, None, None), out_dims=1)(*args) - eager).abs().max() < 1e-3
