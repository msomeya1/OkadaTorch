"""The public contract of OkadaWrapper: shapes, dtypes, devices, validation.

Most of these are cheap guards that would have caught the C-* and D-* issues in
DEBUG_NOTES.md.  The ones that currently fail are marked ``xfail(strict=True)``.
"""
import warnings

import numpy as np
import pytest
import torch

from conftest import make_coords, make_params


# ---------------------------------------------------------------------------
# shapes and containers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(7,), (3, 4), (2, 3, 4)])
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_output_shape_follows_coordinate_shape(okada, device, shape, with_z):
    x = torch.rand(shape, device=device, dtype=torch.float64) * 100 - 50
    y = torch.rand(shape, device=device, dtype=torch.float64) * 100 - 50
    coords = {"x": x, "y": y}
    if with_z:
        coords["z"] = -torch.rand(shape, device=device, dtype=torch.float64) * 10 - 1
    for strain, n in ((False, 3), (True, 12)):
        out = okada.compute(coords, make_params(device), compute_strain=strain)
        assert len(out) == n
        assert all(t.shape == shape for t in out)


def test_gradient_and_hessian_preserve_coordinate_shape(okada, device):
    coords = make_coords(device, with_z=True, n=4)
    params = make_params(device)
    for g in okada.gradient(coords, params, arg="x", compute_strain=False):
        assert g.shape == coords["x"].shape
    for h in okada.hessian(coords, params, arg1="x", arg2="y", compute_strain=False):
        assert h.shape == coords["x"].shape


@pytest.mark.parametrize("where,key", [("coords", "Z"), ("coords", "unused"),
                                       ("params", "widht"), ("params", "openning"),
                                       ("params", "dpeth")])
def test_unknown_keys_raise(okada, device, where, key):
    """Unknown keys used to be ignored, which is exactly what made a typo
    dangerous: 'Z' silently selected the surface formulation, 'widht' silently
    selected a point source, 'openning' silently dropped the tensile term."""
    coords, params = make_coords(device), make_params(device)
    target = coords if where == "coords" else params
    target[key] = torch.tensor(1.0, device=device, dtype=torch.float64)
    with pytest.raises(ValueError, match="unrecognized"):
        okada.compute(coords, params, compute_strain=False)


def test_inputs_are_not_mutated(okada, device):
    coords, params = make_coords(device), make_params(device)
    before_c = {k: v.clone() for k, v in coords.items()}
    before_p = {k: v.clone() for k, v in params.items()}
    okada.compute(coords, params, compute_strain=True)
    for k in coords:
        assert torch.equal(coords[k], before_c[k]), f"coords['{k}'] was mutated"
    for k in params:
        assert torch.equal(params[k], before_p[k]), f"params['{k}'] was mutated"


# ---------------------------------------------------------------------------
# device / dtype
# ---------------------------------------------------------------------------
def test_output_stays_on_the_input_device(okada, device):
    out = okada.compute(make_coords(device, with_z=True), make_params(device),
                        compute_strain=True)
    assert all(t.device == device for t in out)


def test_uniform_dtype_is_preserved(okada, device):
    coords = make_coords(device, dtype=torch.float64, with_z=True)
    params = make_params(device, dtype=torch.float64)
    out = okada.compute(coords, params, compute_strain=True)
    assert all(t.dtype == torch.float64 for t in out)


def test_float32_works_but_warns(okada, device):
    """D-2.  float32 is not rejected -- about 1e-5 on the displacements of a
    large fault, which is fine next to a neural network -- but it is a choice
    worth making knowingly, so it must not happen silently."""
    coords = make_coords(device, dtype=torch.float32, with_z=True)
    params = make_params(device, dtype=torch.float32)
    with pytest.warns(UserWarning, match="float32"):
        out = okada.compute(coords, params, compute_strain=True)
    assert all(t.dtype == torch.float32 for t in out)


# ---------------------------------------------------------------------------
# validation -- these describe the contract we *want*
# ---------------------------------------------------------------------------
def test_missing_required_keys_raise(okada, device):
    """ValueError rather than AssertionError: `python -O` strips assertions, and
    validation that disappears under -O is validation you cannot rely on."""
    coords, params = make_coords(device), make_params(device)
    with pytest.raises(ValueError, match="missing"):
        okada.compute({"x": coords["x"]}, params, compute_strain=False)
    with pytest.raises(ValueError, match="missing"):
        okada.compute(coords, {k: v for k, v in params.items() if k != "dip"},
                      compute_strain=False)


@pytest.mark.parametrize("method", ["compute", "gradient", "hessian"])
def test_all_three_methods_validate_identically(okada, device, method):
    """The three entry points used to repeat the same checks by hand, and had
    drifted apart; they now share one validator."""
    params = {k: v for k, v in make_params(device).items() if k != "slip"}
    kw = {"gradient": dict(arg="depth"), "hessian": dict(arg1="depth", arg2="dip")}
    with pytest.raises(ValueError, match="missing"):
        getattr(okada, method)(make_coords(device), params, compute_strain=False,
                               **kw.get(method, {}))


def test_mismatched_coordinate_shapes_raise(okada, device):
    coords = make_coords(device)
    coords["y"] = coords["y"][:-1]
    with pytest.raises(ValueError, match="same shape"):
        okada.compute(coords, make_params(device), compute_strain=False)


def test_invalid_gradient_arg_raises(okada, device):
    with pytest.raises(ValueError):
        okada.gradient(make_coords(device), make_params(device),
                       arg="not_a_parameter", compute_strain=False)


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("origin", ["TopLeft", "centre", "", "top-left"])
def test_invalid_fault_origin_raises_valueerror(okada, device, with_z, origin):
    """C-1 regression.  The DC3D branch raised ValueError but the SRECTF branch
    fell through to `return out` with `out` unbound, so the same typo produced a
    ValueError or an UnboundLocalError depending on whether `z` was given."""
    coords = make_coords(device, with_z=with_z)
    with pytest.raises(ValueError, match="fault_origin"):
        okada.compute(coords, make_params(device), compute_strain=False,
                      fault_origin=origin)


def test_invalid_fault_origin_is_caught_even_for_a_point_source(okada, device):
    """`fault_origin` is ignored for a point source, but a typo in it is still a
    typo -- silently accepting it would hide the mistake until the model is
    later changed to a rectangle."""
    with pytest.raises(ValueError, match="fault_origin"):
        okada.compute(make_coords(device), make_params(device, rect=False),
                      compute_strain=False, fault_origin="TopLeft")


@pytest.mark.parametrize("drop", ["length", "width"])
def test_partial_rectangle_parameters_raise(okada, device, drop):
    """C-2 regression.  Dropping one of length/width used to fall through to the
    point-source branch without a word, so a typo such as 'widht' silently
    changed which physical model was being fitted."""
    params = {k: v for k, v in make_params(device).items() if k != drop}
    with pytest.raises(ValueError, match="rectangular fault"):
        okada.compute(make_coords(device), params, compute_strain=False)


def test_a_point_source_still_needs_neither_length_nor_width(okada, device):
    """The other half of C-2: dropping *both* is the legitimate way to ask for a
    point source and must keep working."""
    out = okada.compute(make_coords(device), make_params(device, rect=False),
                        compute_strain=False)
    assert len(out) == 3 and all(torch.isfinite(t).all() for t in out)


def test_hessian_reports_the_actual_problem(okada, device):
    """C-3.  An arg that is simply absent used to be rejected with the
    "both must be of the same kind" message, pointing at the wrong mistake."""
    coords, params = make_coords(device), make_params(device)   # no "z"
    with pytest.raises(ValueError, match="not a key"):
        okada.hessian(coords, params, arg1="x", arg2="z", compute_strain=False)
    with pytest.raises(ValueError, match="both be"):
        okada.hessian(coords, params, arg1="x", arg2="depth", compute_strain=False)


@pytest.mark.parametrize("nu", [0.5, -1.0, 1.5, 1.0, 100.0])
def test_invalid_poisson_ratio_raises(okada, device, nu):
    """C-4 regression.  nu=0.5 used to return all zeros (1-2nu = 0) and nu=1.5
    a plausible-looking but meaningless field, both without a word."""
    with pytest.raises(ValueError, match="Poisson"):
        okada.compute(make_coords(device), make_params(device),
                      compute_strain=True, nu=nu)


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.3, 0.49])
def test_valid_poisson_ratios_are_accepted(okada, device, nu):
    out = okada.compute(make_coords(device), make_params(device),
                        compute_strain=True, nu=nu)
    assert all(torch.isfinite(t).all() for t in out)


def test_positive_z_is_flagged_rather_than_rejected(okada, device):
    """Deliberate: z > 0 is reported through IRET, not by raising.

    Raising would need `bool((z > 0).any())`, a host synchronisation, and a
    graph containing one cannot be captured by torch.compile's CUDA-graph mode
    -- which is where the 20x speed-up in DEBUG_NOTES.md section 5 comes from.
    The station is zeroed and flagged instead, exactly as the original FORTRAN
    does, and `return_iret=True` makes it visible."""
    coords = make_coords(device, with_z=True)
    coords["z"] = torch.abs(coords["z"])
    out, iret = okada.compute(coords, make_params(device), compute_strain=False,
                              return_iret=True)
    assert torch.all(iret == 2)
    assert all(torch.all(t == 0.0) for t in out)


@pytest.mark.parametrize("coord_dtype,param_dtype",
                         [(torch.float32, torch.float64),
                          (torch.float64, torch.float32)])
def test_mixed_dtypes_are_promoted(okada, device, coord_dtype, param_dtype):
    """D-2 regression.  `coords` used to win outright, so float64 parameters were
    quietly demoted.  Promotion fixes that without rejecting the mixture, which
    is what `torch.from_numpy` plus `torch.tensor(30.0)` naturally produces."""
    coords = make_coords(device, dtype=coord_dtype, with_z=True)
    params = make_params(device, dtype=param_dtype)
    out = okada.compute(coords, params, compute_strain=True)
    assert all(t.dtype == torch.float64 for t in out)


def test_promotion_gives_the_float64_answer(okada, device):
    """Promoting must produce the float64 answer for the values supplied, not
    merely a float64-typed container holding a float32 computation."""
    coords = make_coords(device, dtype=torch.float64, with_z=True)
    p32 = make_params(device, dtype=torch.float32)
    mixed = okada.compute(coords, p32, compute_strain=True)
    ref = okada.compute(coords, {k: v.double() for k, v in p32.items()},
                        compute_strain=True)
    assert all(torch.equal(a, b) for a, b in zip(mixed, ref))


def test_promotion_keeps_the_gradient(okada, device):
    """The cast to the promoted dtype has to stay inside the autograd graph."""
    coords = make_coords(device, dtype=torch.float64)
    params = make_params(device, dtype=torch.float32)
    params["slip"] = params["slip"].clone().requires_grad_(True)
    ux, _, _ = okada.compute(coords, params, compute_strain=False)
    ux.sum().backward()
    grad = params["slip"].grad
    assert grad is not None and grad.dtype == torch.float32
    assert torch.isfinite(grad).all() and grad != 0.0


def test_mixed_devices_are_rejected(okada):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    with pytest.raises(ValueError, match="one device"):
        okada.compute(make_coords(dev), make_params(torch.device("cpu")),
                      compute_strain=False)


def test_scalar_python_floats_are_accepted(okada, device):
    """C-6 regression.  `strike=30.0` used to fail with a TypeError from inside
    torch.deg2rad, several frames below the user's call."""
    coords = make_coords(device)
    params = {k: float(v) for k, v in make_params(device).items()}
    out = okada.compute(coords, params, compute_strain=False)
    assert all(t.device == device and t.dtype == coords["x"].dtype for t in out)


def test_python_floats_give_the_same_answer_as_tensors(okada, device):
    coords = make_coords(device, with_z=True)
    tensors = make_params(device)
    floats = {k: float(v) for k, v in tensors.items()}
    a = okada.compute(coords, tensors, compute_strain=True)
    b = okada.compute(coords, floats, compute_strain=True)
    for u, v in zip(a, b):
        assert torch.equal(u, v)


@pytest.mark.parametrize("method", ["compute", "gradient", "hessian"])
def test_all_three_methods_accept_python_floats(okada, device, method):
    params = {k: float(v) for k, v in make_params(device).items()}
    kw = {"gradient": dict(arg="x"), "hessian": dict(arg1="x", arg2="y")}
    out = getattr(okada, method)(make_coords(device), params, compute_strain=False,
                                 **kw.get(method, {}))
    assert all(torch.isfinite(t).all() for t in out)


def test_scalar_coordinates_are_accepted(okada, device):
    """A single station given as plain numbers, the smallest sensible call."""
    params = make_params(device)
    out = okada.compute({"x": 12.0, "y": -34.0}, params, compute_strain=False)
    assert all(t.ndim == 0 for t in out)


def _integer_coords(device, with_z):
    """`make_coords` rounded to whole km, as float and as int64 tensors."""
    coords = {k: v.round() for k, v in make_coords(device, with_z=with_z).items()}
    return coords, {k: v.to(torch.int64) for k, v in coords.items()}


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_integer_coordinates_do_not_truncate_float_parameters(okada, device, with_z):
    """Integer coordinate tensors used to fix the working dtype for everyone, so
    `depth=6.5, dip=57.3` were cast to 6 and 57 and gave that fault's answer."""
    floats, ints = _integer_coords(device, with_z)
    params = {k: float(v) for k, v in make_params(device, dip=57.3).items()}
    got = okada.compute(ints, params, compute_strain=True)
    ref = okada.compute(floats, params, compute_strain=True)
    assert all(t.dtype == torch.get_default_dtype() for t in got)
    assert all(torch.equal(a, b) for a, b in zip(got, ref))


def test_integer_coordinates_do_not_truncate_numpy_parameters(okada, device):
    """The same with numpy scalars and 0-d arrays, which are cast, not promoted."""
    floats, ints = _integer_coords(device, with_z=True)
    params = {k: np.float64(v) for k, v in make_params(device, dip=57.3).items()}
    params["depth"] = np.array(params["depth"])
    got = okada.compute(ints, params, compute_strain=False)
    ref = okada.compute(floats, params, compute_strain=False)
    assert all(torch.equal(a, b) for a, b in zip(got, ref))


# ---------------------------------------------------------------------------
# C-5: the tensile and isotropic source components
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("rect", [False, True], ids=["point", "rect"])
def test_opening_is_accepted_and_changes_the_field(okada, device, with_z, rect):
    coords = make_coords(device, with_z=with_z)
    params = make_params(device, rect=rect)
    base = okada.compute(coords, params, compute_strain=True)
    with_open = okada.compute(coords, dict(params, opening=torch.tensor(
        2.0, device=device, dtype=torch.float64)), compute_strain=True)
    assert all(torch.isfinite(t).all() for t in with_open)
    assert not torch.allclose(torch.stack(base), torch.stack(with_open))


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
@pytest.mark.parametrize("rect", [False, True], ids=["point", "rect"])
def test_opening_defaults_to_zero(okada, device, with_z, rect):
    """Backwards compatibility: omitting `opening` must reproduce the old answer."""
    coords = make_coords(device, with_z=with_z)
    params = make_params(device, rect=rect)
    a = okada.compute(coords, params, compute_strain=True)
    b = okada.compute(coords, dict(params, opening=torch.zeros(
        (), device=device, dtype=torch.float64)), compute_strain=True)
    for u, v in zip(a, b):
        assert torch.equal(u, v)


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_source_components_superpose(okada, device, with_z):
    """The Okada solution is linear in the source, so a mixed source must equal
    the sum of its parts.  This is what makes `opening` safe to add: it cannot
    interact with `slip`/`rake`."""
    coords = make_coords(device, with_z=with_z)
    Z = lambda: torch.zeros((), device=device, dtype=torch.float64)
    shear = make_params(device, slip=3.0, rake=70.0)
    mixed = okada.compute(coords, dict(shear, opening=torch.tensor(
        2.0, device=device, dtype=torch.float64)), compute_strain=True)
    only_shear = okada.compute(coords, dict(shear, opening=Z()), compute_strain=True)
    only_open = okada.compute(coords, dict(shear, slip=Z(), opening=torch.tensor(
        2.0, device=device, dtype=torch.float64)), compute_strain=True)
    for m, a, b in zip(mixed, only_shear, only_open):
        assert torch.allclose(m, a + b, rtol=1e-10, atol=1e-14)


def test_opening_is_differentiable(okada, device):
    coords = make_coords(device, with_z=True)
    params = make_params(device)
    params["opening"] = torch.tensor(1.5, device=device, dtype=torch.float64,
                                     requires_grad=True)
    ux, uy, uz = okada.compute(coords, params, compute_strain=False)
    g = torch.autograd.grad((ux + uy + uz).sum(), params["opening"])[0]
    assert torch.isfinite(g).all() and g.item() != 0.0


def test_opening_agrees_between_the_1985_and_1992_paths(okada, device):
    coords = make_coords(device)
    params = make_params(device, rect=True)
    params["opening"] = torch.tensor(2.0, device=device, dtype=torch.float64)
    a = okada.compute(coords, params, compute_strain=True)
    b = okada.compute(dict(coords, z=torch.zeros_like(coords["x"])), params,
                      compute_strain=True)
    for u, v in zip(a, b):
        assert torch.allclose(u, v, rtol=1e-9, atol=1e-12)


def test_inflation_works_for_a_point_source_at_depth(okada, device):
    coords = make_coords(device, with_z=True)
    params = make_params(device, rect=False)
    params["inflation"] = torch.tensor(1.0, device=device, dtype=torch.float64,
                                       requires_grad=True)
    out = okada.compute(coords, params, compute_strain=True)
    assert all(torch.isfinite(t).all() for t in out)
    g = torch.autograd.grad(torch.stack(out).sum(), params["inflation"])[0]
    assert g.item() != 0.0


def test_inflation_is_rejected_where_no_kernel_supports_it(okada, device):
    """DC3D (rectangular) has no isotropic term, and SPOINT (surface point
    source) has only three components -- only DC3D0 has all four."""
    infl = torch.tensor(1.0, device=device, dtype=torch.float64)
    with pytest.raises(ValueError, match="point source"):
        okada.compute(make_coords(device, with_z=True),
                      dict(make_params(device, rect=True), inflation=infl),
                      compute_strain=False)
    with pytest.raises(ValueError, match="requires 'z'"):
        okada.compute(make_coords(device),
                      dict(make_params(device, rect=False), inflation=infl),
                      compute_strain=False)


# ---------------------------------------------------------------------------
# v0.3.0: supported dtypes, scalar parameters, tensor Poisson's ratio
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16,
                                   torch.complex64, torch.complex128])
@pytest.mark.parametrize("where", ["coords", "params"])
def test_half_precision_and_complex_inputs_are_rejected(okada, device, dtype, where):
    """bfloat16 used to return an all-zero field and float16 errors of percent
    to tens of percent (or NaN), under a warning that promised about 2e-5;
    complex inputs failed deep inside torch.deg2rad."""
    coords, params = make_coords(device, with_z=True), make_params(device)
    if where == "coords":
        coords["x"] = coords["x"].to(dtype)
        name = "coords['x']"
    else:
        params["slip"] = params["slip"].to(dtype)
        name = "params['slip']"
    with pytest.raises(ValueError, match="float32 or float64") as exc:
        okada.compute(coords, params, compute_strain=False)
    assert f"{name}: {dtype}" in str(exc.value)


def test_float64_and_float32_remain_accepted(okada, device):
    for dtype in (torch.float32, torch.float64):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = okada.compute(make_coords(device, dtype=dtype),
                                make_params(device, dtype=dtype), compute_strain=False)
        assert all(t.dtype == dtype for t in out)


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 1)])
def test_non_scalar_parameters_are_rejected(okada, device, shape):
    """A (N,) parameter used to pair station i with source i without a word,
    and a (2, 1) one changed the shape of the output."""
    coords, params = make_coords(device, n=3), make_params(device)
    params["depth"] = params["depth"].expand(shape).clone()
    with pytest.raises(ValueError, match="scalar") as exc:
        okada.compute(coords, params, compute_strain=False)
    assert "depth" in str(exc.value) and "torch.func.vmap" in str(exc.value)


def test_non_scalar_python_and_numpy_parameters_are_rejected(okada, device):
    coords = make_coords(device, n=3)
    for value in ([6.5, 7.0], np.array([6.5, 7.0])):
        params = make_params(device)
        params["depth"] = value
        with pytest.raises(ValueError, match="scalar"):
            okada.compute(coords, params, compute_strain=False)


@pytest.mark.parametrize("method", ["gradient", "hessian"])
def test_gradient_and_hessian_reject_non_scalar_parameters(okada, device, method):
    params = make_params(device)
    params["dip"] = params["dip"].reshape(1)
    kw = {"gradient": dict(arg="depth"), "hessian": dict(arg1="depth", arg2="dip")}
    with pytest.raises(ValueError, match="scalar"):
        getattr(okada, method)(make_coords(device, n=3), params,
                               compute_strain=False, **kw[method])


def test_scalar_check_and_tensor_nu_compile_without_graph_breaks(okada, device):
    """The scalar check is static (`ndim`), and a tensor `nu` is no longer read
    with float(), which used to break the graph at `Tensor.item`."""
    coords, params = make_coords(device, n=3), make_params(device)
    nu = torch.tensor(0.27, device=device, dtype=torch.float64)

    def f(coords, params, nu):
        return torch.stack(okada.compute(coords, params, compute_strain=True, nu=nu))

    torch._dynamo.reset()
    try:
        compiled = torch.compile(f, backend="eager", fullgraph=True)(coords, params, nu)
    finally:
        torch._dynamo.reset()
    assert torch.equal(compiled, f(coords, params, nu))


def test_tensor_nu_is_not_range_checked_but_a_python_nu_is(okada, device):
    """Documented: reading a tensor's value would break vmap and torch.compile,
    so only a Python number is checked."""
    coords, params = make_coords(device, n=3), make_params(device)
    okada.compute(coords, params, compute_strain=False,
                  nu=torch.tensor(0.6, device=device, dtype=torch.float64))
    with pytest.raises(ValueError, match="Poisson"):
        okada.compute(coords, params, compute_strain=False, nu=0.6)


def test_tensor_nu_gives_the_python_nu_answer(okada, device):
    coords, params = make_coords(device, with_z=True, n=3), make_params(device)
    for with_z in (False, True):
        c = coords if with_z else {k: v for k, v in coords.items() if k != "z"}
        a = okada.compute(c, params, compute_strain=True, nu=0.3)
        b = okada.compute(c, params, compute_strain=True,
                          nu=torch.tensor(0.3, device=device, dtype=torch.float64))
        # equal up to rounding: a Python nu folds into scalar arithmetic
        for u, v in zip(a, b):
            assert torch.allclose(u, v, rtol=1e-14, atol=1e-14 * u.abs().max().item())


def test_tensor_nu_on_cuda_does_not_synchronise(okada):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    coords, params = make_coords(dev, n=3), make_params(dev)
    nu = torch.tensor(0.25, device=dev, dtype=torch.float64)
    okada.compute(coords, params, compute_strain=False, nu=nu)
    torch.cuda.synchronize(dev)
    torch.cuda.set_sync_debug_mode("error")
    try:
        okada.compute(coords, params, compute_strain=False, nu=nu)
    except RuntimeError as exc:
        pytest.fail(f"a tensor nu synchronises with the host: {exc}")
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------
# v0.3.0: a source above the surface is flagged with IRET = 2
# ---------------------------------------------------------------------------
def _stations_with_epicentre(device, with_z):
    """A few stations, one of them exactly above the source reference point
    (x_fault, y_fault) = (3, -11) of `make_params`, where a source above the
    surface used to give NaN with IRET = 0."""
    coords = {"x": torch.tensor([3.0, 50.0, -20.0, 3.0], device=device),
              "y": torch.tensor([-11.0, 30.0, 40.0, -60.0], device=device)}
    if with_z:
        coords["z"] = torch.tensor([0.0, -1.0, -3.0, 0.0], device=device)
    return coords


ABOVE_SURFACE_CASES = {
    # name: (rect, fault_origin, overrides)
    "point":            (False, "topleft", dict(depth=-1.0)),
    "rect-topleft":     (True,  "topleft", dict(depth=-2.0)),
    "rect-center":      (True,  "center",  dict(depth=10.0)),   # top at 10 - 23 sin 57
    "rect-negative-sd": (True,  "topleft", dict(depth=5.0, dip=-57.0)),  # "lower" edge up
}


@pytest.mark.parametrize("case", sorted(ABOVE_SURFACE_CASES))
@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_source_above_the_surface_is_flagged(okada, device, case, with_z):
    rect, origin, over = ABOVE_SURFACE_CASES[case]
    coords = _stations_with_epicentre(device, with_z)
    params = {k: v.clone().requires_grad_(True)
              for k, v in make_params(device, rect=rect, **over).items()}
    for strain in (False, True):
        out, iret = okada.compute(coords, params, compute_strain=strain,
                                  fault_origin=origin, return_iret=True)
        assert torch.all(iret == 2), iret
        assert all(torch.all(u == 0.0) for u in out)
        # also without return_iret
        plain = okada.compute(coords, params, compute_strain=strain, fault_origin=origin)
        assert all(torch.all(u == 0.0) for u in plain)
        # NaN must not leak into the gradient from the discarded computation
        grads = torch.autograd.grad(sum(u.sum() for u in out), list(params.values()),
                                    allow_unused=True)
        for k, g in zip(params, grads):
            assert g is None or (torch.isfinite(g).all() and g == 0.0), k


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_source_above_the_surface_has_finite_coordinate_derivatives(okada, device, with_z):
    coords = _stations_with_epicentre(device, with_z)
    params = make_params(device, rect=False, depth=-1.0)
    for arg in ("x", "y"):
        assert all(torch.all(g == 0.0) for g in okada.gradient(coords, params, arg))
    assert all(torch.all(h == 0.0)
               for h in okada.hessian(coords, params, "depth", "dip", compute_strain=False))


@pytest.mark.parametrize("with_z", [False, True], ids=["surface", "depth"])
def test_a_fault_that_just_reaches_the_surface_is_computed(okada, device, with_z):
    """Top edge at z = 0 exactly (topleft, depth = 0), or up to rounding
    (center, depth = width/2 * sin(dip)), is computed as before."""
    coords = make_coords(device, with_z=with_z, n=4)
    for dip in np.arange(5.0, 90.0, 7.3):
        width = 46.0
        cases = [("topleft", 0.0),
                 ("center", width / 2 * np.sin(np.radians(dip)))]
        for origin, depth in cases:
            params = make_params(device, dip=float(dip), depth=float(depth), width=width)
            out, iret = okada.compute(coords, params, compute_strain=False,
                                      fault_origin=origin, return_iret=True)
            assert not torch.any(iret == 2), (dip, origin)
            assert any(torch.any(u != 0.0) for u in out)


def test_a_point_source_at_zero_depth_is_not_flagged(okada, device):
    out, iret = okada.compute(make_coords(device, with_z=True),
                              make_params(device, rect=False, depth=0.0),
                              compute_strain=False, return_iret=True)
    assert not torch.any(iret == 2)


def test_above_surface_sources_in_a_vmap_batch_are_zeroed_individually(okada, device):
    from torch.func import vmap
    coords = _stations_with_epicentre(device, with_z=True)
    base = make_params(device, rect=False)
    depths = torch.tensor([-1.0, 5.0, -2.0, 8.0], device=device)

    def one(d):
        out, iret = okada.compute(coords, dict(base, depth=d), compute_strain=True,
                                  return_iret=True)
        return torch.stack(out), iret

    out, iret = vmap(one)(depths)
    for i, d in enumerate(depths.tolist()):
        if d < 0:
            assert torch.all(iret[i] == 2) and torch.all(out[i] == 0.0)
        else:
            ref, ref_iret = one(depths[i])
            assert torch.equal(iret[i], ref_iret)
            assert torch.allclose(out[i], ref, rtol=1e-13, atol=1e-18)


# ---------------------------------------------------------------------------
# v0.3.0: NumPy inputs take part in the dtype promotion
# ---------------------------------------------------------------------------
class _default_dtype:
    """Run with torch's stock default dtype (the suite sets float64)."""
    def __init__(self, dtype):
        self.dtype = dtype

    def __enter__(self):
        self.saved = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)

    def __exit__(self, *exc):
        torch.set_default_dtype(self.saved)


_PY_PARAMS = dict(x_fault=3.0, y_fault=-11.0, depth=6.5, strike=189.0,
                  dip=57.0, rake=101.0, slip=5.62, length=218.0, width=46.0)


def test_numpy_float64_coordinates_are_computed_in_float64():
    """These used to be cast to the default dtype (float32), so 123456.789 became
    123456.7890625 -- unlike torch.as_tensor and unlike OkadaJAX."""
    from OkadaTorch import OkadaWrapper
    x = np.array([123456.789, -20.0, 35.5])
    y = np.array([-40.0, 12.25, 7.0])
    with _default_dtype(torch.float32), warnings.catch_warnings():
        warnings.simplefilter("error")      # no float32 warning
        out = OkadaWrapper().compute({"x": x, "y": y}, dict(_PY_PARAMS),
                                     compute_strain=False)
    assert all(u.dtype == torch.float64 for u in out)
    ref = OkadaWrapper().compute({"x": torch.from_numpy(x), "y": torch.from_numpy(y)},
                                 dict(_PY_PARAMS), compute_strain=False)
    assert all(torch.equal(a, b) for a, b in zip(out, ref))


def test_numpy_float32_coordinates_are_computed_in_float32_and_warn():
    from OkadaTorch import OkadaWrapper
    x = np.array([10.0, -20.0], dtype=np.float32)
    with _default_dtype(torch.float64), pytest.warns(UserWarning, match="float32"):
        out = OkadaWrapper().compute({"x": x, "y": x}, dict(_PY_PARAMS),
                                     compute_strain=False)
    assert all(u.dtype == torch.float32 for u in out)


def test_numpy_float64_and_float32_tensors_are_promoted(device):
    from OkadaTorch import OkadaWrapper
    x = np.array([10.0, -20.0])
    params = make_params(device, dtype=torch.float32)
    out = OkadaWrapper().compute({"x": x, "y": x}, params, compute_strain=False)
    assert all(u.dtype == torch.float64 and u.device == device for u in out)


def test_numpy_scalars_take_part_in_the_promotion():
    from OkadaTorch import OkadaWrapper
    x = torch.tensor([10.0, -20.0], dtype=torch.float32)
    params = dict(_PY_PARAMS, depth=np.float64(6.5))
    out = OkadaWrapper().compute({"x": x, "y": x}, params, compute_strain=False)
    assert all(u.dtype == torch.float64 for u in out)


@pytest.mark.parametrize("default", [torch.float32, torch.float64])
def test_python_numbers_alone_use_the_default_dtype(default):
    from OkadaTorch import OkadaWrapper
    with _default_dtype(default), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = OkadaWrapper().compute({"x": 10.0, "y": -20.0}, dict(_PY_PARAMS),
                                     compute_strain=False)
    assert all(u.dtype == default for u in out)


def test_numpy_integer_coordinates_use_the_default_dtype():
    from OkadaTorch import OkadaWrapper
    x = np.array([10, -20])
    out = OkadaWrapper().compute({"x": x, "y": x}, dict(_PY_PARAMS), compute_strain=False)
    assert all(u.dtype == torch.get_default_dtype() for u in out)


@pytest.mark.parametrize("dtype", [np.float16, np.complex128])
def test_numpy_half_precision_and_complex_are_rejected(dtype):
    from OkadaTorch import OkadaWrapper
    x = np.array([10.0, -20.0], dtype=dtype)
    with pytest.raises(ValueError, match="float32 or float64"):
        OkadaWrapper().compute({"x": x, "y": x.real.astype(np.float64)},
                               dict(_PY_PARAMS), compute_strain=False)
