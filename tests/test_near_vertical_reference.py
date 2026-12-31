"""Near a vertical fault, against Okada's original formulae at 100 digits.

The A/B/C (1985) and AI/AJ/AK (1992) terms are computed in a form that does not
divide by cos(dip) (`OkadaTorch.utils._regular_terms`).  The reference is the
original inclined-fault forms, evaluated with mpmath where their 1/cos(dip)
cancellations cost nothing; see ``tests/golden/generate_near_vertical_reference.py``
for the cases and the keys of the file.  mpmath is not needed here.

SRECTF is compared as a whole: its per-corner terms are not Okada's (A1 and A5
differ by a term that does not depend on ET), only the sum is.  For DC3D the
six terms of `_UB` that changed are compared one by one, since there is no
mpmath DC3D: directly per corner where they are the same functions, and as the
difference of the two ET corners where they differ by an ET-independent term
(AI4 always; all six for sin(dip) < 0).
"""
import os

import numpy as np
import pytest
import torch

from OkadaTorch import SRECTF
from OkadaTorch.utils import _ub_dip_terms, fault_geometry

from conftest import GOLDEN_DIR

PATH = os.path.join(GOLDEN_DIR, "near_vertical_reference.npz")
TERMS = ["AI3", "AI4", "AK1", "AK3", "AJ3", "AJ6"]
# Measured: SRECTF 2.7e-13 (value) and 3.1e-12 (d/d(dip)); terms 7e-15 and 1.3e-13.
TOL64 = {"value": 1e-12, "ddip": 1e-11}
TOL64_TERMS = {"value": 1e-13, "ddip": 1e-12}


@pytest.fixture(scope="module")
def ref():
    if not os.path.exists(PATH):
        pytest.skip("run tests/golden/generate_near_vertical_reference.py first")
    return np.load(PATH)


def _dip_derivative(outputs, SD, CD):
    """d/d(dip) of each output, from the gradients in SD and CD."""
    out = []
    for o in outputs:
        gs, gc = torch.autograd.grad(o.sum(), (SD, CD), retain_graph=True)
        out.append(CD.detach() * gs - SD.detach() * gc)
    return torch.stack(out, 1).double().numpy()


def _srectf(args, dtype):
    a = torch.tensor(args, dtype=dtype)
    SD = a[:, 6].clone().requires_grad_(True)
    CD = a[:, 7].clone().requires_grad_(True)
    out = SRECTF(*a[:, :6].T, SD, CD, *a[:, 8:].T, compute_strain=True)
    return torch.stack(out, 1).detach().double().numpy(), _dip_derivative(out, SD, CD)


def _terms(args, dtype):
    a = torch.tensor(args, dtype=dtype)
    XI, Q = a[:, 0], a[:, 3]
    SD = a[:, 4].clone().requires_grad_(True)
    CD = a[:, 5].clone().requires_grad_(True)
    values, derivatives = [], []
    for ET in (a[:, 1], a[:, 2]):
        zero = torch.zeros_like(XI)
        C2 = fault_geometry(XI, ET, Q, SD, CD, zero, zero)
        RD = C2.R + C2.D
        T = _ub_dip_terms(XI, ET, Q, C2.R, RD, C2.RET, C2.XI2, C2.Q2, SD, CD,
                          1.0 / (C2.R * RD))
        values.append(torch.stack(T, 1).detach().double().numpy())
        derivatives.append(_dip_derivative(T, SD, CD))
    return np.stack(values, 1), np.stack(derivatives, 1)


def _group_err(got, ref):
    """Per case, |got - ref| relative to the largest |ref| of its group
    (displacements U1..U3, derivatives U11..U32)."""
    out = np.empty_like(ref)
    for g in (slice(0, 3), slice(3, 9)):
        out[:, g] = np.abs(got[:, g] - ref[:, g]) / np.abs(ref[:, g]).max(1, keepdims=True)
    return out.max(1)


def test_cases_cover_both_sides_of_vertical(ref):
    a = ref["srectf_args"]
    cd, sd = a[:, 7], a[:, 6]
    assert np.abs(cd).min() < 1e-16 and np.abs(cd).max() >= 0.1
    for c in (1e-12, 1e-6, 1e-1):
        for c_sign in (1, -1):
            for s_sign in (1, -1):
                assert np.any((cd == c_sign * c) & (np.sign(sd) == s_sign))


def test_srectf_float64(ref):
    value, ddip = _srectf(ref["srectf_args"], torch.float64)
    for what, got, want in (("value", value, ref["srectf_out"]),
                            ("ddip", ddip, ref["srectf_ddip"])):
        err = _group_err(got, want)
        i = err.argmax()
        assert err[i] < TOL64[what], (
            f"SRECTF {what}: rel. err {err[i]:.2e} at case {i}, args {ref['srectf_args'][i]}")


def test_srectf_float32_is_as_good_as_on_a_vertical_fault(ref):
    """float32 near vertical: as accurate as the same cases with cos(dip) = 0.

    Some cases are ill-conditioned in float32 whatever the dip (the four corners
    cancel; up to 3e-4 with cos(dip) = 0 exactly, the same with Okada's vertical
    forms), so the error is measured against that: float32 against float64 at
    cos(dip) = 0, the same code.  Before the change the inclined forms gave up to
    0.8 at |cos(dip)| = 1e-2..1e-1 and garbage closer to vertical.
    """
    args = ref["srectf_args"]
    vertical = args.copy()
    vertical[:, 6], vertical[:, 7] = np.sign(args[:, 6]), 0.0
    v64, d64 = _srectf(vertical, torch.float64)
    v32, d32 = _srectf(vertical, torch.float32)
    value, ddip = _srectf(args, torch.float32)
    for what, got, want, floor in (
            ("value", value, ref["srectf_out"], _group_err(v32, v64)),
            ("ddip", ddip, ref["srectf_ddip"], _group_err(d32, d64))):
        err = _group_err(got, want)
        excess = err - (1e-5 + 10.0 * floor)
        i = excess.argmax()
        assert excess[i] <= 0.0, (
            f"SRECTF float32 {what}: rel. err {err[i]:.2e} at case {i} "
            f"(cos(dip) = 0: {floor[i]:.2e}), args {args[i]}")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
def test_ub_terms(ref, dtype):
    args = ref["terms_args"]
    value, ddip = _terms(args, dtype)
    tol = TOL64_TERMS if dtype == torch.float64 else {"value": 1e-5, "ddip": 1e-4}
    upward = args[:, 4] > 0.0
    for what, got, want, want_dET in (
            ("value", value, ref["terms_out"], ref["terms_dET"]),
            ("ddip", ddip, ref["terms_ddip"], ref["terms_ddip_dET"])):
        # Scales: AI3 and AI4 are dimensionless, the others 1/length.
        scale_ai = np.maximum(np.abs(want[:, :, 0]).max(1), np.abs(want_dET[:, 1]))
        scale_ajk = np.abs(want_dET[:, 2:]).max(1)
        got_dET = got[:, 0] - got[:, 1]
        for j, name in enumerate(TERMS):
            scale = scale_ai if j < 2 else scale_ajk
            err = np.abs(got_dET[:, j] - want_dET[:, j]) / scale
            assert err.max() < tol[what], f"{name} {what}, ET difference: {err.max():.2e}"
            if name == "AI4":
                continue        # differs from Okada's per corner
            w = want[upward][:, :, j]
            err = np.abs(got[upward][:, :, j] - w) / np.abs(w).max(1, keepdims=True)
            assert err.max() < tol[what], f"{name} {what}, per corner: {err.max():.2e}"
