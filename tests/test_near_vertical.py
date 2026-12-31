"""Near-vertical and overturned faults through the wrapper (v0.3.0).

The A/B/C and AI/AJ/AK terms no longer divide by cos(dip) (see
`OkadaTorch.utils._regular_terms`), so a near-vertical dip is computed as given:
there is no rounding of |cos(dip)| < 1e-6 to a vertical fault any more, and no
surrogate gradient below |cos(dip)| = 1e-3.  sin(dip) < 0 is evaluated through
a mirror of the same formula.  The pointwise accuracy against Okada's original
formulae is in ``test_near_vertical_reference.py``.

Every fault here is buried: with sin(dip) < 0 the fault extends upwards from
`depth` (fault_origin="topleft"), and one that would reach above the surface is
flagged by the wrapper instead (IRET = 2, zero output).
"""
import numpy as np
import pytest
import torch

from conftest import PARAM_NAMES, make_coords, make_params
from test_gradients import _ad_grad, _assert_close, _fd_grad

T = lambda v: torch.tensor(float(v), dtype=torch.float64)


def _params(**over):
    p = {k: float(v) for k, v in make_params(torch.device("cpu")).items()}
    p.update(over)
    if np.sin(np.radians(p["dip"])) < 0.0:
        # Keep the fault below the surface: it extends `width * |sin(dip)|` above `depth`.
        p["depth"] = p["depth"] + p["width"]
    return {k: T(v) for k, v in p.items()}


def _compute(okada, coords, params):
    return torch.stack(okada.compute(coords, params, compute_strain=True)).numpy()


# ---------------------------------------------------------------------------
# No rounding to vertical
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("vertical,near", [(90.0, 89.9999999), (90.0, 90.0000001),
                                           (-90.0, -89.9999999), (270.0, 270.0000001)])
def test_a_near_vertical_dip_is_not_rounded(okada, with_z, vertical, near):
    """Off the singular set the result at |cos(dip)| = 1.7e-9 differs from the
    vertical fault by a few |cos(dip)|, and by exactly what d/d(dip) predicts.
    (With the old rounding of |cos(dip)| < 1e-6 the two were identical.)"""
    coords = make_coords(torch.device("cpu"), with_z=with_z, n=7)
    p0, p1 = _params(dip=vertical), _params(dip=near)
    u0, u1 = _compute(okada, coords, p0), _compute(okada, coords, p1)
    g = torch.stack(okada.gradient(coords, p0, arg="dip", compute_strain=True)).numpy()
    cos_dip = abs(np.cos(np.radians(near)))
    for group in (slice(0, 3), slice(3, 12)):          # displacements, derivatives
        scale = np.abs(u0[group]).max()
        du = u1[group] - u0[group]
        assert np.abs(du).max() < 5.0 * cos_dip * scale
        assert np.abs(du - g[group] * (near - vertical)).max() < 1e-3 * cos_dip * scale, \
            "the change from the vertical fault is not the first-order one"


# ---------------------------------------------------------------------------
# sin(dip) < 0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("dip", [30.0, 89.0, 89.99999, 90.0, 120.0, 179.0])
def test_overturned_description_of_the_same_fault(okada, with_z, dip):
    """dip + 180 with the same strike is the same plane, walked from the other
    edge: the reference edge moves to the lower edge of the original, the dip
    direction and the side the normal points to both turn round, so the
    strike-slip component changes sign (rake -> 180 - rake).  dip - 180 is the
    same angle again."""
    coords = make_coords(torch.device("cpu"), with_z=with_z, n=7)
    A = {k: float(v) for k, v in _params(dip=dip).items()}
    W, sd, cd = A["width"], np.sin(np.radians(dip)), np.cos(np.radians(dip))
    ss, cs = np.sin(np.radians(A["strike"])), np.cos(np.radians(A["strike"]))
    B = dict(A, dip=dip + 180.0, rake=180.0 - A["rake"], depth=A["depth"] + W * sd,
             x_fault=A["x_fault"] + W * cd * cs, y_fault=A["y_fault"] - W * cd * ss)
    C = dict(B, dip=dip - 180.0)
    uA = _compute(okada, coords, {k: T(v) for k, v in A.items()})
    scale = np.abs(uA).max()
    for other in (B, C):
        u = _compute(okada, coords, {k: T(v) for k, v in other.items()})
        assert np.abs(u - uA).max() < 1e-13 * scale, f"dip {other['dip']} vs {dip}"


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("dip", [0.0, 180.0, 360.0, -180.0])
def test_continuous_where_sin_dip_changes_sign(okada, with_z, dip):
    """sin(dip) < 0 takes the mirrored formula; at dip = 0 and 180 (a horizontal
    fault) the two must join: values within O(step) and every derivative, dip
    included, equal to a central difference that straddles the switch."""
    coords = make_coords(torch.device("cpu"), with_z=with_z, n=7)
    params = _params(dip=dip)
    params["depth"] = T(10.0)           # the same buried fault on both sides
    for name in PARAM_NAMES:
        _assert_close(_ad_grad(okada, coords, params, name),
                      _fd_grad(okada, coords, params, name), f"d/d({name}) at dip={dip}")
    u0 = _compute(okada, coords, params)
    for step in (1e-7, -1e-7):
        p = dict(params, dip=T(dip + step))
        g = torch.stack(okada.gradient(coords, params, arg="dip", compute_strain=True)).numpy()
        du = _compute(okada, coords, p) - u0
        assert np.abs(du - g * step).max() < 1e-12 * np.abs(u0).max(), f"dip {dip} {step:+g}"


# ---------------------------------------------------------------------------
# Second derivatives near vertical
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dip", [89.99997, 89.9999999, 90.0, 90.00003, 270.00003])
@pytest.mark.parametrize("other", ["dip", "depth", "strike"])
def test_hessian_near_vertical_matches_difference_of_gradient(okada, dip, other):
    """The old surrogate gradient made d/d(dip) wrong by up to 50% near
    89.99997 degrees, and second derivatives with it."""
    coords = make_coords(torch.device("cpu"), with_z=True)
    params = _params(dip=dip)
    h = okada.hessian(coords, params, arg1="dip", arg2=other, compute_strain=False)
    h = torch.stack(h)
    assert torch.isfinite(h).all()
    ad2 = (h[0] + 2.0 * h[1] + 3.0 * h[2]).sum().item()
    step = 1e-4 * max(abs(params[other].item()), 1.0)
    vals = []
    for s in (+1.0, -1.0):
        p = dict(params)
        p[other] = params[other] + s * step
        vals.append(_ad_grad(okada, coords, p, "dip"))
    _assert_close(ad2, (vals[0] - vals[1]) / (2.0 * step), f"d2/d(dip)d({other}) at dip={dip}")
