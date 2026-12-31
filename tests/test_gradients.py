"""Autodiff correctness: AD gradients must agree with central finite differences.

This is the only class of test that can detect A-1 and A-3 -- both of them return
a *plausible* value (zero) rather than raising or producing NaN, and both leave
the forward pass untouched, so every other test in this suite passes happily.

Tests marked ``xfail(strict=True)`` document known bugs.  When the bug is fixed
the test will XPASS, which pytest reports as a failure -- that is the signal to
delete the marker.
"""
import numpy as np
import pytest
import torch

from conftest import PARAM_NAMES, make_coords, make_params

# central difference error is O(h^2 f''') + O(eps |f| / h); with h ~ 1e-5 * scale
# and float64 this bottoms out around 1e-8 relative, so 1e-5 is a safe gate.
FD_TOL = 1e-5


def _functional(okada, coords, params, **kw):
    """A generic scalar functional of the output, so that one number carries
    information from all three displacement components at every station."""
    ux, uy, uz = okada.compute(coords, params, compute_strain=False, **kw)
    return (ux + 2.0 * uy + 3.0 * uz).sum()


def _ad_grad(okada, coords, params, name, **kw):
    p = {k: v.clone().detach().requires_grad_(k == name) for k, v in params.items()}
    return torch.autograd.grad(_functional(okada, coords, p, **kw), p[name])[0].item()


def _fd_grad(okada, coords, params, name, **kw):
    v0 = params[name].item()
    h = 1e-5 * max(abs(v0), 1.0)
    out = []
    for s in (+1.0, -1.0):
        p = {k: v.clone().detach() for k, v in params.items()}
        p[name] = torch.full_like(p[name], v0 + s * h)
        out.append(_functional(okada, coords, p, **kw).item())
    return (out[0] - out[1]) / (2.0 * h)


def _fd_grad_into_the_medium(okada, coords, params, name, **kw):
    """Second-order one-sided difference, stepping only towards +value.

    For `depth` at a fault that reaches the surface: a central difference would
    step above the surface, where the wrapper now returns zero (IRET = 2).
    """
    v0 = params[name].item()
    h = 1e-5 * max(abs(v0), 1.0)
    f = []
    for s in (0.0, 1.0, 2.0):
        p = {k: v.clone().detach() for k, v in params.items()}
        p[name] = torch.full_like(p[name], v0 + s * h)
        f.append(_functional(okada, coords, p, **kw).item())
    return (-3.0 * f[0] + 4.0 * f[1] - f[2]) / (2.0 * h)


def _assert_close(ad, fd, what):
    scale = max(abs(fd), abs(ad), 1e-12)
    err = abs(ad - fd) / scale
    assert err < FD_TOL, f"{what}: AD={ad!r} vs FD={fd!r} (rel. err {err:.3e})"


@pytest.mark.parametrize("name", PARAM_NAMES)
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_parameter_gradient_matches_finite_difference(okada, device, name, with_z):
    coords = make_coords(device, with_z=with_z)
    params = make_params(device)
    _assert_close(_ad_grad(okada, coords, params, name),
                  _fd_grad(okada, coords, params, name), f"d/d({name})")


@pytest.mark.parametrize("name", ["depth", "dip", "slip", "strike"])
def test_wrapper_gradient_method_matches_autograd(okada, device, name):
    """OkadaWrapper.gradient (forward-mode over jacfwd) must agree with the
    ordinary reverse-mode gradient of the same quantity."""
    coords = make_coords(device, with_z=True)
    params = make_params(device)
    g = okada.gradient(coords, params, arg=name, compute_strain=False)
    lumped = (g[0] + 2.0 * g[1] + 3.0 * g[2]).sum().item()
    _assert_close(lumped, _ad_grad(okada, coords, params, name), f"gradient(arg={name})")


@pytest.mark.parametrize("name", ["depth", "slip"])
def test_hessian_matches_finite_difference_of_gradient(okada, device, name):
    coords = make_coords(device, with_z=True)
    params = make_params(device)
    h = okada.hessian(coords, params, arg1=name, arg2=name, compute_strain=False)
    ad2 = (h[0] + 2.0 * h[1] + 3.0 * h[2]).sum().item()

    v0, step = params[name].item(), 1e-4 * max(abs(params[name].item()), 1.0)
    vals = []
    for s in (+1.0, -1.0):
        p = {k: v.clone().detach() for k, v in params.items()}
        p[name] = torch.full_like(p[name], v0 + s * step)
        vals.append(_ad_grad(okada, coords, p, name))
    _assert_close(ad2, (vals[0] - vals[1]) / (2.0 * step), f"d2/d({name})2")


# ---------------------------------------------------------------------------
# Known-bad cases.  See DEBUG_NOTES.md sections A-1 and A-3.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rake", [180.0, -180.0, 90.0, -90.0])
def test_gradient_wrt_rake_at_the_cardinal_rakes(okada, rake):
    """Only rake=0 actually triggers A-1.

    sin(180 deg) evaluates to -1.2e-16 and cos(90 deg) to 6.1e-17 -- not zero --
    so those blocks are never skipped and the gradient happens to come out right.
    Pinning that here keeps the xfail below honest about its true scope."""
    device = torch.device("cpu")
    coords, params = make_coords(device), make_params(device, rake=rake)
    _assert_close(_ad_grad(okada, coords, params, "rake"),
                  _fd_grad(okada, coords, params, "rake"), f"d/d(rake) at rake={rake}")


def test_gradient_wrt_rake_at_pure_strike_slip(okada):
    """A-1 regression.  rake=0 makes u_dip exactly 0.0; while the contributions
    were guarded by `if DISLn != 0.0`, that skipped the dip-slip block and lost
    its contribution to d/d(rake) -- which is the dominant term there."""
    device = torch.device("cpu")
    coords, params = make_coords(device), make_params(device, rake=0.0)
    _assert_close(_ad_grad(okada, coords, params, "rake"),
                  _fd_grad(okada, coords, params, "rake"), "d/d(rake) at rake=0")


def test_gradient_wrt_slip_at_zero_slip(okada):
    device = torch.device("cpu")
    coords, params = make_coords(device), make_params(device, slip=0.0)
    _assert_close(_ad_grad(okada, coords, params, "slip"),
                  _fd_grad(okada, coords, params, "slip"), "d/d(slip) at slip=0")


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_gradient_wrt_dip_at_vertical_fault(okada, with_z):
    """A-3 regression.  d(u)/d(dip) is continuous through dip=90, so the value
    at 90 must be close to the value just below it, and (since v0.3.0, with no
    rounding of a near-vertical dip) equal to a central difference across 90."""
    device = torch.device("cpu")
    coords = make_coords(device, with_z=with_z)
    near = _ad_grad(okada, coords, make_params(device, dip=89.5), "dip")
    params = make_params(device, dip=90.0)
    at90 = _ad_grad(okada, coords, params, "dip")
    assert abs(at90 - near) < 0.2 * max(abs(near), 1e-12), \
        f"d/d(dip): {near!r} at dip=89.5 but {at90!r} at dip=90.0"
    _assert_close(at90, _fd_grad(okada, coords, params, "dip"), "d/d(dip) at dip=90")


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("dip", [89.999, 89.9999, 89.99999, 90.0, 90.00001])
def test_gradient_wrt_dip_is_smooth_through_vertical(okada, with_z, dip):
    """A-3 regression, the wider half.

    The inclined-fault formulae compute d/d(dip) as the difference of two terms
    that each diverge like 1/cos(dip).  Between |cos dip| ~ 1e-5 and 1e-4 that
    cancellation used to destroy the result (45% wrong at 89.999, 16600% and
    sign-flipped at 89.9999) -- a band roughly 100x wider than the band
    |cos(dip)| < 1e-6, rounded to vertical then, where the gradient was simply
    zero."""
    device = torch.device("cpu")
    coords = make_coords(device, with_z=with_z)
    reference = _ad_grad(okada, coords, make_params(device, dip=89.5), "dip")
    got = _ad_grad(okada, coords, make_params(device, dip=dip), "dip")
    assert abs(got - reference) < 0.1 * abs(reference), \
        f"d/d(dip) at dip={dip} is {got!r} but {reference!r} at 89.5"


def test_a_vertical_fault_can_be_optimised(okada):
    """The practical symptom of A-3: an inversion initialised at exactly dip=90
    could not move, because the gradient there was exactly zero."""
    device = torch.device("cpu")
    coords = make_coords(device, n=8)
    truth = make_params(device, dip=72.0)
    with torch.no_grad():
        obs = okada.compute(coords, truth, compute_strain=False)

    dip = torch.tensor(90.0, device=device, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([dip], lr=0.5)
    for _ in range(200):
        p = dict(truth); p["dip"] = dip
        u = okada.compute(coords, p, compute_strain=False)
        loss = sum(((a - b) ** 2).sum() for a, b in zip(u, obs))
        opt.zero_grad(); loss.backward(); opt.step()
    assert abs(dip.item() - 72.0) < 0.1, \
        f"starting from dip=90 the optimiser reached {dip.item()}, expected ~72"



# ---------------------------------------------------------------------------
# Stations on the extension of a fault edge or of the fault plane
# ---------------------------------------------------------------------------
# One of XI, ET, Q is (snapped to) exactly zero there.  Okada sets the
# arctangents atan(XI*ET/(Q*R)) and atan(.../(XI*...)) to zero where their
# denominator vanishes; the derivative there is finite but used to come out as
# zero, and the snapping itself used to discard the gradient of XI, ET and Q.
# A grid station hits these lines whenever the fault corners lie on the grid.
# The fault: strike north, dipping east, top edge from (0, 0) to (0, 10) at depth 2.
EDGE_FAULT = dict(x_fault=0.0, y_fault=0.0, depth=2.0, length=10.0, width=5.0,
                  strike=0.0, dip=50.0, rake=30.0, slip=1.0)
TAN_DIP = float(np.tan(np.radians(50.0)))
EDGE_CASES = [
    # id,                                 dip,  x,             y,    z
    ("xi=0-start-surface",                50.0, -3.7,          0.0,  None),
    ("xi=0-end-surface",                  50.0, -3.7,          10.0, None),
    ("q=0-vertical-surface",              90.0, 0.0,           15.0, None),
    ("xi=0-start-depth",                  50.0, -3.7,          0.0,  -3.0),
    ("xi=0-end-depth",                    50.0, -3.7,          10.0, -3.0),
    ("eta=0-top-edge-depth",              50.0, -TAN_DIP,      4.3,  -3.0),
    ("q=0-below-bottom-edge-depth",       50.0, 6.0 / TAN_DIP, 4.3,  -8.0),
    ("eta=0-vertical-depth",              90.0, -3.7,          4.3,  -2.0),
    ("q=0-vertical-depth",                90.0, 0.0,           15.0, -3.0),
]


@pytest.mark.parametrize("dip,x,y,z", [pytest.param(*c[1:], id=c[0]) for c in EDGE_CASES])
def test_gradient_on_the_extension_of_a_fault_edge(okada, dip, x, y, z):
    T = lambda v: torch.tensor(v, dtype=torch.float64)
    coords = {"x": T([x]), "y": T([y])}
    if z is not None:
        coords["z"] = T([z])
    params = {k: T(v) for k, v in dict(EDGE_FAULT, dip=dip).items()}
    for name in PARAM_NAMES:
        _assert_close(_ad_grad(okada, coords, params, name),
                      _fd_grad(okada, coords, params, name), f"d/d({name})")


# In the plane of the fault *and* level with one of its ends (XI = Q = 0) both
# arguments of the arctangent in A5 / AI4 vanish.  The station is regular, but
# reverse mode returned nan there, and forward mode (like a mere zero derivative
# for sqrt(XI**2 + Q**2)) a finite but wrong derivative along the strike: by
# O(1) for an inclined fault, by a factor 1000 for a vertical one.
# With an oblique strike the line is reached only to rounding; the gradient must
# not depend on that.
END_LINE_CASES = [(dip, strike, along, z)
                  for dip, strike in ((90.0, 0.0), (90.0, 90.0), (90.0, 30.0),
                                      (50.0, 0.0), (50.0, 30.0), (130.0, 45.0))
                  for along in (0.0, 10.0) for z in (None, -1.0)] + [(90.0, 0.0, 0.0, -9.0)]


@pytest.mark.parametrize("dip,strike,along,z", END_LINE_CASES)
def test_gradient_in_the_fault_plane_level_with_a_fault_end(okada, dip, strike, along, z):
    vertical = dip == 90.0
    s, c = np.sin(np.radians(strike)), np.cos(np.radians(strike))
    # Up-dip continuation of the fault (its mirror image, for z < 0).
    across = 0.0 if vertical else (EDGE_FAULT["depth"] - (z or 0.0)) / np.tan(np.radians(dip))
    x, y = along * s - across * c, along * c + across * s
    T = lambda v: torch.tensor(v, dtype=torch.float64)
    coords = {"x": T([x]), "y": T([y])}
    if z is not None:
        coords["z"] = T([z])
    params = {k: T(v) for k, v in dict(EDGE_FAULT, dip=dip, strike=strike).items()}
    for name in PARAM_NAMES:
        fd = _fd_grad(okada, coords, params, name)
        g = okada.gradient(coords, params, arg=name, compute_strain=False)
        for mode, ad in (("reverse", _ad_grad(okada, coords, params, name)),
                         ("forward", float((g[0] + 2.0 * g[1] + 3.0 * g[2]).sum()))):
            _assert_close(ad, fd, f"d/d({name}) {mode}")


# On the along-strike extension of the trace of a surface rupture (ET = Q = 0), ET
# and Q used to be zero only up to rounding, and the derivatives at the two XI
# corners, ~1/distance to that line, did not cancel: the gradient was off by up to
# 100%, depending on how y*cos(dip) etc. happened to round.
TRACE_LINE_CASES = [(dip, strike, along) for dip in (20.0, 45.0, 90.0) for strike in (0.0, 30.0)
                    for along in (-100.0, -10.0, 11.0)]


@pytest.mark.parametrize("dip,strike,along", TRACE_LINE_CASES)
@pytest.mark.parametrize("z", [None, 0.0], ids=["surface", "depth"])
def test_gradient_on_the_extension_of_a_surface_trace(okada, dip, strike, along, z):
    s, c = np.sin(np.radians(strike)), np.cos(np.radians(strike))
    T = lambda v: torch.tensor(v, dtype=torch.float64)
    coords = {"x": T([along * s]), "y": T([along * c])}
    if z is not None:
        coords["z"] = T([z])
    params = {k: T(v) for k, v in dict(EDGE_FAULT, dip=dip, strike=strike, depth=0.0).items()}
    for name in PARAM_NAMES:
        # depth = 0: the fault reaches the surface, and depth < 0 is flagged
        # (IRET = 2, zero output), so the difference must not step upwards.
        fd = (_fd_grad_into_the_medium if name == "depth" else _fd_grad)(
            okada, coords, params, name)
        g = okada.gradient(coords, params, arg=name, compute_strain=False)
        for mode, ad in (("reverse", _ad_grad(okada, coords, params, name)),
                         ("forward", float((g[0] + 2.0 * g[1] + 3.0 * g[2]).sum()))):
            assert abs(ad - fd) < 1e-4 * max(abs(fd), abs(ad), 1e-5), \
                f"d/d({name}) {mode}: AD={ad!r} vs FD={fd!r}"


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_non_dip_gradients_on_a_vertical_fault(okada, with_z):
    """Until v0.2.2, near dip=90 the A-, B- and C-terms took their whole
    derivative from the inclined formula at a dip rotated 1e-3 rad away, so every
    parameter was off by about 1e-3 (surface) or 1e-4 (depth), up to 1% next to
    the plane of the fault.  The formulae are now exact there."""
    device = torch.device("cpu")
    coords = make_coords(device, with_z=with_z)
    params = make_params(device, dip=90.0)
    for name in PARAM_NAMES:
        _assert_close(_ad_grad(okada, coords, params, name),
                      _fd_grad(okada, coords, params, name), f"d/d({name}) at dip=90")


CONTINUATION_TOL = 1e-10


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_gradients_near_vertical_continue_those_further_out(okada, with_z):
    """The gradient is a smooth function of cos(dip), so a polynomial fitted to
    the gradients at 2e-3 <= |cos(dip)| <= 1e-2 predicts those closer to vertical.
    Until v0.2.2 every derivative below |cos(dip)| = 1e-3 came from a surrogate
    (good to about 1e-3), and the values lost digits to a 1/cos(dip)
    cancellation between 1e-6 and 1e-4; the formulae now hold there.  The
    tolerance covers the extrapolation error of the polynomial (measured 5e-12)."""
    device = torch.device("cpu")
    coords = make_coords(device, with_z=with_z)

    def gradients(cos_dip):
        params = make_params(device, dip=float(np.degrees(np.arccos(cos_dip))))
        p = {k: v.clone().detach().requires_grad_(True) for k, v in params.items()}
        g = torch.autograd.grad(_functional(okada, coords, p), [p[k] for k in PARAM_NAMES])
        return np.array([float(v) for v in g])

    nodes = np.array([2e-3, 4e-3, 6e-3, 8e-3, 1e-2])
    coef = np.polyfit(nodes, np.stack([gradients(c) for c in nodes]), len(nodes) - 1)
    for cos_dip in (9e-4, 1e-4, 1e-5, 1e-6, 1e-9, 0.0):
        got, ref = gradients(cos_dip), np.polyval(coef, cos_dip)
        for name, a, b in zip(PARAM_NAMES, got, ref):
            err = abs(a - b) / max(abs(a), abs(b), 1e-12)
            assert err < CONTINUATION_TOL, f"d/d({name}) at cos(dip)={cos_dip}: {a!r} vs {b!r} (rel. err {err:.3e})"

def test_source_parameters_can_be_vmapped(okada):
    """A-4 regression.  Batching over source parameters is what makes multi-fault
    models and parallel MCMC chains cheap; it needs setup() to be branch-free."""
    from torch.func import vmap
    device = torch.device("cpu")
    coords = make_coords(device)

    def f(rake):
        p = dict(make_params(device))
        p["rake"] = rake
        return okada.compute(coords, p, compute_strain=False)[0]

    out = vmap(f)(torch.tensor([70.0, 80.0, 90.0]))
    assert out.shape[0] == 3


# ---------------------------------------------------------------------------
# v0.3.0: the outputs of gradient()/hessian() stay in the autograd graph
# ---------------------------------------------------------------------------
def _leaves(params, coords):
    p = {k: v.clone().detach().requires_grad_(True) for k, v in params.items()}
    c = {k: v.clone().detach().requires_grad_(True) for k, v in coords.items()}
    return p, c


def _weighted(outputs):
    """A scalar of all outputs with unequal weights, so no component cancels."""
    return sum((o * (1.0 + 0.1 * i)).pow(2).sum() for i, o in enumerate(outputs))


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("arg", ["depth", "dip", "slip"])
def test_parameter_gradient_backpropagates_to_every_input(okada, with_z, arg):
    """gradient(arg=<parameter>) used to detach params[arg], so a loss built
    from its output gave params[arg].grad = None (the other inputs were fine).

    Reference: the same Jacobian by reverse mode (torch.autograd.functional,
    create_graph=True), and central differences for d(loss)/d(params[arg])."""
    device = torch.device("cpu")
    coords, params = make_coords(device, with_z=with_z, n=3), make_params(device)

    p, c = _leaves(params, coords)
    loss = _weighted(okada.gradient(c, p, arg, compute_strain=False))
    loss.backward()
    assert p[arg].grad is not None, f"params[{arg!r}] is cut off from the graph"

    q, d = _leaves(params, coords)

    def u_of(v):
        return tuple(okada.compute(d, dict(q, **{arg: v}), compute_strain=False))

    jac = torch.autograd.functional.jacobian(u_of, q[arg], create_graph=True)
    _weighted(jac).backward()
    def grad(t):   # reverse mode leaves .grad unset where u is linear (slip)
        return torch.zeros_like(t) if t.grad is None else t.grad

    for k in params:
        assert torch.allclose(grad(p[k]), grad(q[k]), rtol=1e-10, atol=1e-20), k
    for k in coords:
        assert torch.allclose(grad(c[k]), grad(d[k]), rtol=1e-10, atol=1e-20), k

    def loss_at(v):
        q = {k: x.clone() for k, x in params.items()}
        q[arg] = torch.full_like(q[arg], v)
        return _weighted(okada.gradient(coords, q, arg, compute_strain=False)).item()

    v0 = params[arg].item()
    h = 1e-5 * max(abs(v0), 1.0)
    fd = (loss_at(v0 + h) - loss_at(v0 - h)) / (2 * h)
    assert abs(p[arg].grad.item() - fd) <= FD_TOL * max(abs(fd), 1e-12)


@pytest.mark.parametrize("arg1,arg2", [("depth", "dip"), ("dip", "dip")])
def test_parameter_hessian_backpropagates_to_every_input(okada, arg1, arg2):
    device = torch.device("cpu")
    coords, params = make_coords(device, with_z=True, n=3), make_params(device)
    p, c = _leaves(params, coords)
    _weighted(okada.hessian(c, p, arg1, arg2, compute_strain=False)).backward()
    assert all(p[k].grad is not None for k in params)
    assert c["x"].grad is not None

    def loss_at(name, v):
        q = {k: x.clone() for k, x in params.items()}
        q[name] = torch.full_like(q[name], v)
        return _weighted(okada.hessian(coords, q, arg1, arg2, compute_strain=False)).item()

    for name in sorted({arg1, arg2, "slip"}):
        v0 = params[name].item()
        h = 1e-5 * max(abs(v0), 1.0)
        fd = (loss_at(name, v0 + h) - loss_at(name, v0 - h)) / (2 * h)
        assert abs(p[name].grad.item() - fd) <= FD_TOL * max(abs(fd), 1e-12), name


def test_mixed_coordinate_parameter_derivatives_come_from_gradient(okada):
    """What hessian() refers to for a coordinate x parameter pair: the strain
    outputs of gradient(arg=<parameter>) equal d/d(param) of d u / d x."""
    device = torch.device("cpu")
    coords, params = make_coords(device, with_z=True, n=3), make_params(device)
    via_gradient = okada.gradient(coords, params, "depth", compute_strain=True)[3:6]
    v0 = params["depth"].item()
    h = 1e-5 * v0

    def ux_x(v):   # d(ux, uy, uz)/dx from AD in x
        q = dict(params, depth=torch.tensor(v, dtype=torch.float64))
        return torch.stack(okada.gradient(coords, q, "x", compute_strain=False))

    fd = (ux_x(v0 + h) - ux_x(v0 - h)) / (2 * h)
    got = torch.stack(via_gradient)
    assert torch.allclose(got, fd, rtol=1e-5, atol=1e-5 * fd.abs().max().item())


# ---------------------------------------------------------------------------
# v0.3.0: a tensor Poisson's ratio
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_nu_can_be_a_vmap_batch_dimension(okada, with_z):
    """float(nu) used to fail under vmap ('calling .item() on a Tensor')."""
    from torch.func import vmap
    device = torch.device("cpu")
    coords, params = make_coords(device, with_z=with_z, n=3), make_params(device)
    nus = torch.tensor([0.2, 0.25, 0.3], dtype=torch.float64)
    out = vmap(lambda nu: torch.stack(okada.compute(coords, params, nu=nu)))(nus)
    for i, nu in enumerate(nus.tolist()):
        ref = torch.stack(okada.compute(coords, params, nu=nu))
        assert torch.allclose(out[i], ref, rtol=1e-13, atol=1e-18)


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_nu_gradient_matches_finite_differences(okada, with_z):
    """With strains, so that the surface-only uzz = -(uxx + uyy) nu / (1 - nu)
    is part of the derivative."""
    device = torch.device("cpu")
    coords, params = make_coords(device, with_z=with_z, n=3), make_params(device)

    def loss(nu):
        return _weighted(okada.compute(coords, params, compute_strain=True, nu=nu))

    nu = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    loss(nu).backward()
    h = 1e-6
    fd = (loss(0.25 + h).item() - loss(0.25 - h).item()) / (2 * h)
    assert abs(nu.grad.item() - fd) <= FD_TOL * abs(fd)
