"""Stations close to the line of a fault edge that reaches (or nearly reaches) the surface.

Along the trace and its extension behind the start of the fault, terms such as
Y*Q/(R*(R+xi)) are of order one at a single corner and cancel between corners.
Rounding in R + xi, or a guard that drops the term at only one corner, leaves an
error of up to 0.3 x slip.  Reference: Okada (1985) evaluated with 110 digits.
Both routes to the surface are tested: `SRECTF` and `DC3D` at z = 0.
Fault: 100 x 50 km, slip (0.5, 0.7, 0.3); `dy` is the distance to the trace (km).
"""
import numpy as np
import pytest
import torch

from OkadaTorch import DC3D, SRECTF

# x, dy, depth of the top edge, dip, reference
DISP_FLOAT64 = [
    (-100.0, 3e-05, 0.0, 90.0, [1.431462656004775e-03, 6.914652270406563e-03, 3.885187174500525e-03]),
    (-10.0, 1e-05, 0.0, 45.0, [-8.908079514370563e-03, 2.307926509119479e-02, -2.903949708857414e-02]),
    (-1.0, 3e-06, 0.0, 90.0, [4.698074860332539e-02, 8.596606784424934e-02, 1.458110155793265e-02]),
    (0.0, 5e-06, 0.0, 90.0, [1.432442912611407e-01, 3.519497737404715e-01, -9.658353132494421e-02]),
    (1.0, 5e-06, 0.0, 45.0, [-1.708076236586099e-01, -1.703170140400612e-01, -1.308222658702511e-01]),
    (50.0, 5e-06, 0.0, 90.0, [-2.499999695343449e-01, -7.281692230637485e-02, -2.824762290216113e-01]),
    (50.0, 1e-07, 0.0, 90.0, [-2.499999993906869e-01, -7.281692036820794e-02, -2.824762753428849e-01]),
]
DISP_FLOAT32 = [
    (-100.0, 0.25, 0.0, 90.0, [1.378096618241886e-03, 6.927314021712679e-03, 3.869681099539263e-03]),
    (-10.0, 0.125, 0.5, 90.0, [1.964080470921389e-02, 3.971872903786464e-02, 1.137874386368462e-02]),
    (1.0, 0.125, 0.0, 90.0, [-1.727092008963452e-01, 1.298860861148770e-02, -2.682936741293375e-01]),
    (50.0, 0.125, 0.0, 90.0, [-2.492383616964595e-01, -7.286468382186835e-02, -2.812952055809287e-01]),
    (0.0, 0.0078125, 0.0, 90.0, [5.545927378939537e-02, 2.056451750488279e-01, -9.655731168572079e-02]),
]
# U11, U12, U21, U22, U31, U32.  dy = 0: on the line up to the rounding of y.
STRAIN_FLOAT64 = [
    (-10.0, 0.001, 0.0, 45.0, [-7.703318480703434e-04, -2.513418542351950e-03, 1.025339348015534e-03, -2.808656631874915e-03, -1.244528895790147e-03, -1.697345650534375e-03]),
    (-100.0, 0.01, 0.0, 90.0, [2.730052031058798e-05, -2.131751941557836e-04, 8.413073248568995e-05, 5.048718650908118e-05, 4.336931249332422e-05, -6.195857439371044e-05]),
    (-10.0, 0.0, 0.0, 16.0, [-8.467021054904833e-04, -1.288312840131755e-03, 9.146714277651537e-05, -1.475275621810283e-03, -9.394611901357947e-04, 4.764641823678249e-04]),
    (-10.0, 0.0, 0.0, 83.0, [8.190510352467724e-04, -3.116854063719189e-03, 1.851613682926038e-03, 2.605465354438796e-04, -1.064108475487483e-04, -4.480994386825865e-03]),
    (200.0, 0.0, 0.0, 16.0, [-2.540352056193756e-05, -9.843625888953904e-05, 3.917274683026465e-05, -3.316238729230645e-05, 1.595939936089957e-05, 4.099279079788185e-05]),
    (-1000.0, 1e-10, 0.0, 90.0, [1.389798835041414e-08, -6.779985751866177e-07, 3.213245841940172e-07, 1.927947505164296e-07, 1.923504003314847e-07, -3.093504833822681e-07]),
]


@pytest.fixture(params=["SRECTF", "DC3D"])
def route(request):
    return request.param


def _run(route, x, dy, top, dip, dtype):
    sd, cd = (1.0, 0.0) if dip == 90.0 else (float(np.sin(np.radians(dip))), float(np.cos(np.radians(dip))))
    a = [torch.tensor([v], dtype=dtype) for v in
         (0.5, x, 50.0 * cd + dy, 50.0 * sd + top, 100.0, 50.0, sd, cd, 0.5, 0.7, 0.3)]
    if route == "SRECTF":
        out = SRECTF(*a, compute_strain=True)
    else:
        dip = torch.tensor([dip], dtype=dtype)
        al, x, y, dep, L, W, _, _, *slip = a
        out, iret = DC3D(1.0 / (1.0 + al), x, y, 0.0 * x, dep, dip, 0.0 * L, L, 0.0 * W, W, *slip,
                         compute_strain=True)
        assert int(iret[0]) == 0
        out = [out[i] for i in (0, 1, 2, 3, 6, 4, 7, 5, 8)]
    return np.array([float(u[0]) for u in out])


@pytest.mark.parametrize("x,dy,top,dip,ref", DISP_FLOAT64)
def test_displacement_near_the_trace_line_float64(route, x, dy, top, dip, ref):
    assert np.abs(_run(route, x, dy, top, dip, torch.float64)[:3] - ref).max() < 1e-8


@pytest.mark.parametrize("x,dy,top,dip,ref", DISP_FLOAT32)
def test_displacement_near_the_trace_line_float32(route, x, dy, top, dip, ref):
    assert np.abs(_run(route, x, dy, top, dip, torch.float32)[:3] - ref).max() < 2e-5


@pytest.mark.parametrize("x,dy,top,dip,ref", STRAIN_FLOAT64)
def test_strain_near_the_trace_line_float64(route, x, dy, top, dip, ref):
    err = np.abs(_run(route, x, dy, top, dip, torch.float64)[3:] - ref).max()
    assert err < 1e-5 * np.abs(ref).max()


@pytest.mark.parametrize("dy", [0.0, 1e-16, 1e-13, 1e-11, 1e-9])
def test_strain_next_to_the_trace_line_is_finite_float32(route, dy):
    # 1/rho**4 overflows float32 at a rounding error's distance from the line
    assert np.isfinite(_run(route, -1.0, dy, 0.0, 90.0, torch.float32)).all()
