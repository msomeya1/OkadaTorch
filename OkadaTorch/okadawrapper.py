import functools
import sys
import warnings

import torch
from torch.func import jacfwd, vmap
from .okada1985 import SPOINT, SRECTF
from .okada1992 import DC3D0, DC3D
from .geometry import setup, rotate_vector, rotate_tensor


COORDINATE_AXIS = {"x": 0, "y": 1, "z": 2}   # position of each coordinate in _fn

REQUIRED_COORDS  = ("x", "y")
OPTIONAL_COORDS  = ("z",)
REQUIRED_PARAMS  = ("x_fault", "y_fault", "depth", "strike", "dip", "rake", "slip")
RECTANGLE_PARAMS = ("length", "width")
# Third and fourth source components; the kernels always supported them, only
# the wrapper hard-coded them to zero.
OPTIONAL_PARAMS  = ("opening", "inflation")
FAULT_ORIGINS    = ("topleft", "center")

KNOWN_COORDS = REQUIRED_COORDS + OPTIONAL_COORDS
KNOWN_PARAMS = REQUIRED_PARAMS + RECTANGLE_PARAMS + OPTIONAL_PARAMS

# Bounded by the requirement that the elastic energy be positive definite.
# nu = 0.5 is the incompressible limit, where the 1985 medium constant 1 - 2*nu
# vanishes; the formulae stay finite there, so it would not fail on its own.
NU_RANGE = (-1.0, 0.5)

# The floating dtypes the kernels are accurate in.  float16 and bfloat16 are not
# merely less precise: bfloat16 returns an all-zero field and float16 is off by
# percent to tens of percent (or NaN), far from the float32 error the warning
# describes.  Complex inputs have no meaning here.
SUPPORTED_DTYPES = (torch.float32, torch.float64)


# Relative tolerance, in units of the working dtype's eps, below which a source
# that reaches the surface counts as touching it rather than poking above it.
# Same order as the kernels' REL_EPS_FACTOR (utils.py); kept separate so that
# the wrapper does not depend on a private constant of the kernels.
SURFACE_REL_EPS_FACTOR = 1.0e2


def _source_above_surface(depth, width, sd, fault_origin):
    """Flag a source whose shallowest point is above the surface.

    Returns `(above, depth)`: `above` is a 0-dim bool tensor, and `depth` is the
    caller's depth, except where `above` holds, where it is replaced by a depth
    that puts the whole source below the surface.  The kernels are then run on
    that harmless geometry and their output discarded: a source above the
    surface gives isolated NaNs, which would reach the gradient through the
    discarded branch of `torch.where` if they were merely masked afterwards.

    Everything is a tensor operation, so there is no host synchronisation, no
    graph break under torch.compile, and each source of a torch.func.vmap batch
    is judged on its own.

    A point source is above the surface if `depth < 0`.  A rectangle is judged
    by both of its along-dip edges -- with `sin(dip) < 0` the "lower" one is the
    shallower -- with a tolerance relative to the fault's size, so that a fault
    that just reaches the surface (`fault_origin="center"`,
    `depth = width/2 * sin(dip)`) is not rejected for a rounding error.
    """
    if width is None:                                        # point source
        shallowest = depth
        scale = torch.abs(depth).detach()
        above = depth < 0.0
    else:
        if fault_origin == "topleft":
            ends = (depth, depth + width * sd)
        else:   # "center"
            ends = (depth - width * sd / 2, depth + width * sd / 2)
        shallowest = torch.minimum(*ends)
        scale = torch.maximum(torch.abs(depth), torch.abs(width)).detach()
        tol = SURFACE_REL_EPS_FACTOR * torch.finfo(depth.dtype).eps * scale
        above = shallowest < -tol
    # Shifted so that the shallowest point lies `scale` (> 0 whenever `above`)
    # below the surface.
    safe = depth - shallowest.detach() + scale
    return above, torch.where(above, safe, depth)


def _input_dtype(v):
    """The torch dtype an input brings to the promotion, or None.

    Tensors bring their dtype, and so do NumPy arrays and NumPy scalars -- a
    float64 array used to be cast to the default dtype, float32 unless changed,
    so 123456.789 silently became 123456.7890625.  Plain Python numbers bring
    none (as in torch's own promotion, they adapt to the tensors around them).
    """
    if torch.is_tensor(v):
        return v.dtype
    # NumPy is not a dependency: if it has not been imported, no input can be
    # a NumPy object.
    np = sys.modules.get("numpy")
    if np is not None and isinstance(v, (np.ndarray, np.generic)):
        try:
            return torch.from_numpy(np.empty(0, dtype=v.dtype)).dtype
        except TypeError:
            raise ValueError(
                f"NumPy dtype {v.dtype} has no torch equivalent; pass float64 "
                f"or float32.") from None
    return None


def _common_dtype(dtypes):
    """The dtype every input is cast to, using torch's own promotion rule.

    `torch.from_numpy` gives float64 while `torch.tensor(30.0)` gives float32, so
    a mixture is what the ordinary numpy-to-torch idiom produces.  Promoting
    cannot lose precision; it was demotion -- the old behaviour, where `coords`
    decided for everyone -- that silently did.  An all-integer (or boolean)
    input is lifted to the default floating dtype, or a parameter such as
    `depth=2.9` would be truncated to 2 by the cast.
    """
    if not dtypes:
        return torch.get_default_dtype()
    dtype = functools.reduce(torch.promote_types, dtypes)
    if not (dtype.is_floating_point or dtype.is_complex):
        dtype = torch.get_default_dtype()
    return dtype


def _validate(coords, params, fault_origin="topleft", nu=0.25):
    """Check the inputs, normalise them, and report which kernel applies.

    Returns `(coords, params, is_rectangular)` with recognised Python scalars
    promoted to tensors -- `torch.deg2rad` rejects plain floats, which used to
    make `strike=30.0` a TypeError from deep inside the kernel.

    Raises `ValueError` rather than using `assert`, which `python -O` removes.
    """
    # Unrecognised keys are rejected: the previous contract -- ignore them --
    # turned 'Z' into a silent switch to the surface formulation and 'widht'
    # into a silent switch to a point source.
    for label, mapping, known in (("coords", coords, KNOWN_COORDS),
                                  ("params", params, KNOWN_PARAMS)):
        unknown = sorted(k for k in mapping if k not in known)
        if unknown:
            raise ValueError(
                f"'{label}' has unrecognized keys {unknown}. Allowed keys are "
                f"{list(known)}.")

    missing = [k for k in REQUIRED_COORDS if k not in coords]
    if missing:
        raise ValueError(
            f"'coords' is missing {missing}. Required keys are "
            f"{list(REQUIRED_COORDS)}; 'z' is optional and selects the "
            f"Okada (1992) formulation.")

    missing = [k for k in REQUIRED_PARAMS if k not in params]
    if missing:
        raise ValueError(
            f"'params' is missing {missing}. Required keys are "
            f"{list(REQUIRED_PARAMS)}.")

    # Every key is known by now: unrecognized ones were rejected above.
    supplied = [v for mapping in (coords, params)
                for v in mapping.values() if torch.is_tensor(v)]
    # Tensors and NumPy inputs take part in the promotion; Python numbers do not.
    # A plain loop, not a comprehension with `:=`: before Python 3.12 that makes
    # `d` a closure cell, which torch.compile cannot trace.
    dtypes = {}
    for label, mapping in (("coords", coords), ("params", params)):
        for k, v in mapping.items():
            d = _input_dtype(v)
            if d is not None:
                dtypes[f"{label}[{k!r}]"] = d

    # Half precision and complex inputs are refused rather than promoted: a
    # float16/bfloat16 coordinate has already lost its digits before it gets
    # here, and the usual source -- a network under autocast -- is better made
    # explicit.  Integer and boolean inputs remain fine (see `_common_dtype`).
    bad = {k: d for k, d in dtypes.items()
           if (d.is_floating_point or d.is_complex) and d not in SUPPORTED_DTYPES}
    if bad:
        raise ValueError(
            f"OkadaTorch computes in float32 or float64 only, got "
            f"{', '.join(f'{k}: {d}' for k, d in bad.items())}. float16 and "
            f"bfloat16 are not accurate enough for these formulae (bfloat16 can "
            f"return an all-zero field, float16 errors of percent to tens of "
            f"percent, or NaN), and complex inputs are not meaningful. Cast the "
            f"inputs with .double() (recommended) or .float().")

    # One device throughout -- unlike dtypes, these cannot be reconciled without
    # guessing which one the caller meant.  Mixing was accepted silently, and a
    # 0-dim CPU parameter reaches a CUDA kernel as a scalar, which rounds
    # differently from the same value held on the device.
    devices = {v.device for v in supplied}
    if len(devices) > 1:
        raise ValueError(
            f"all inputs must be on one device, got "
            f"{sorted(str(d) for d in devices)}.")
    device = devices.pop() if devices else torch.device("cpu")

    used_dtype = _common_dtype(list(dtypes.values()))
    if used_dtype not in SUPPORTED_DTYPES:
        # Only reachable through the default dtype, for all-integer input.
        raise ValueError(
            f"OkadaTorch computes in float32 or float64 only, but the inputs "
            f"resolve to {used_dtype} (torch.get_default_dtype() is "
            f"{torch.get_default_dtype()}). Pass floating-point tensors, or set "
            f"the default dtype to torch.float64.")

    def _cast(mapping):
        def one(v):
            if torch.is_tensor(v):
                # `.to` keeps the autograd graph; `torch.as_tensor` is only for
                # the plain Python numbers, which have none.
                return v if v.dtype == used_dtype else v.to(used_dtype)
            return torch.as_tensor(v, dtype=used_dtype, device=device)
        return {k: one(v) for k, v in mapping.items()}

    coords = _cast(coords)
    params = _cast(params)

    # One source per call.  A (N,) parameter used to be broadcast silently
    # against the stations -- station i paired with source i -- and a (2, 1)
    # one changed the shape of the output.  `ndim` is static, so this check is
    # free under torch.compile, and inside torch.func.vmap each example is
    # 0-dim, so batching over sources is unaffected.
    shaped = {k: tuple(v.shape) for k, v in params.items() if v.ndim != 0}
    if shaped:
        raise ValueError(
            f"every value of 'params' must be a scalar (0-dim), got shapes "
            f"{shaped}. One call evaluates one source; for several sources, map "
            f"`compute` over them with torch.func.vmap (and sum over the batch "
            f"dimension for their combined field), as in the 'Multiple sources' "
            f"section of docs/OkadaWrapper.md.")

    if used_dtype == torch.float32:
        warnings.warn(
            f"OkadaTorch is running in {used_dtype}. On a large fault this "
            f"costs up to about 2e-5 (relative) on the displacements and their "
            f"gradients, which is usually fine alongside a neural network, but the "
            f"error grows for a small fault far from the stations. Prefer float64 "
            f"for such a fault, for one that is shallow compared with its own "
            f"dimensions, or when the gradients themselves are the result.",
            stacklevel=3)

    shapes = {k: tuple(coords[k].shape) for k in ("x", "y", "z") if k in coords}
    if len(set(shapes.values())) > 1:
        raise ValueError(f"all coordinates must have the same shape, got {shapes}.")

    # A rectangle needs both of length/width and a point source needs neither.
    # Supplying exactly one used to fall through to the point-source branch
    # without a word, so a typo such as 'widht' silently changed the model.
    given = [k for k in RECTANGLE_PARAMS if k in params]
    if len(given) == 1:
        absent = [k for k in RECTANGLE_PARAMS if k not in params]
        raise ValueError(
            f"'params' contains {given} but not {absent}. A rectangular fault "
            f"needs both of {list(RECTANGLE_PARAMS)}; a point source needs "
            f"neither. Supplying only one is ambiguous.")

    if "inflation" in params:
        if len(given) == 2:
            raise ValueError(
                "'inflation' is the isotropic (volume-change) component of a "
                "point source; the rectangular kernels have no such term. Drop "
                "'inflation', or drop 'length'/'width' to model a point source.")
        if "z" not in coords:
            raise ValueError(
                "'inflation' requires 'z' in 'coords'. The Okada (1985) surface "
                "routine SPOINT has only three source components (strike-slip, "
                "dip-slip, tensile); the isotropic one exists only in the (1992) "
                "routine DC3D0. Pass z = 0 to evaluate that at the surface.")

    if fault_origin not in FAULT_ORIGINS:
        raise ValueError(
            f"'fault_origin' must be one of {list(FAULT_ORIGINS)}, "
            f"got {fault_origin!r}. (It is ignored for a point source, but is "
            f"still checked so that a typo cannot pass unnoticed.)")

    # A tensor `nu` is not checked: reading its value (`float(nu)`) fails when
    # it is a batch dimension of torch.func.vmap, breaks the torch.compile
    # graph, and on CUDA forces a host synchronisation.  A tensor `nu` is
    # typically one being estimated, whose range is the caller's to enforce.
    lo, hi = NU_RANGE
    if not torch.is_tensor(nu) and not (lo < float(nu) < hi):
        raise ValueError(
            f"Poisson's ratio must satisfy {lo} < nu < {hi}, got {nu!r}. "
            f"This is the range in which the elastic energy is positive "
            f"definite; nu = {hi} is the incompressible limit, where the "
            f"Okada (1985) medium constant 1 - 2*nu vanishes.")

    return coords, params, len(given) == 2




class OkadaWrapper:
    """
    Convenient wrapper class to use functions 
    `SPOINT`, `SRECTF`, `DC3D0` and `DC3D`.

    The class holds no state; it exists to give the three methods a common home.
    """

    def compute(self, coords:dict, params:dict, 
                compute_strain:bool=True, is_degree:bool=True, fault_origin:str="topleft", nu:float=0.25,
                return_iret:bool=False):
        """
        Perform forward computations; given the source parameters, 
        the displacements and/or their spatial derivatives 
        at the station are calculated.

        Multiple station coordinates can be specified, but only one set of
        source parameters.  For multiple sources, map this method over them
        with `torch.func.vmap` and sum (see "Multiple sources" in
        docs/OkadaWrapper.md).

        Parameters
        ----------
        coords : dict of torch.Tensor
            `"x"` and `"y"` are required keys, 
            and `"z"` is optional; giving it selects the Okada (1992)
            formulation. Unrecognised keys are rejected.
            Each value must be torch.Tensor of the same shape (`dim` is arbitrary).

        params : dict of torch.Tensor
            `"x_fault"`, `"y_fault"`, `"depth"`, `"strike"`, `"dip"`, `"rake"`
            and `"slip"` are required keys, and `"length"` and `"width"` 
            are optional and
            select a rectangular fault (both) or a point source (neither).
            `"opening"` (tensile / dike opening, in the same units as `"slip"`)
            and `"inflation"` (isotropic point source; needs `"z"` and no
            `"length"`/`"width"`) are optional too and default to zero.
            Unrecognised keys are rejected.
            Each value must be a scalar: a 0-dim torch.Tensor or a plain
            Python number; anything else raises `ValueError`.
            Floating-point inputs in `coords` and `params` must be float32 or
            float64 (float16, bfloat16 and complex raise `ValueError`).
            Tensors, NumPy arrays and NumPy scalars are promoted to a common
            dtype (a float64 NumPy array gives a float64 result); Python
            numbers follow the others, or use torch.get_default_dtype() when
            nothing else is given.  Integer inputs are converted to floating
            point.

        compute_strain : bool, default True
            Option to calculate the spatial derivative of the displacement.

        is_degree : bool, default True
            Flag if `"strike"`, `"dip"` and `"rake"`
            are in degree or not (= in radian).

        fault_origin : str, default "topleft"
            In the case of a rectangular fault,
            this flag specifies which point the fault location parameter refers to
            (ignored for a point source).
            If `fault_origin` is "topleft", then `"x_fault"`, `"y_fault"` and `"depth"` in `params`
            represent the coordinates of the top left corner of the rectangle.
            If `fault_origin` is "center", then `"x_fault"`, `"y_fault"` and `"depth"` in `params`
            represent the coordinates of the rectangle's center.
            Other strings cannot be specified.

        nu : float or torch.Tensor, default 0.25
            Poisson's ratio.  A Python number must satisfy -1 < nu < 0.5.
            A tensor `nu` (for example one that requires grad, or a
            torch.func.vmap batch dimension) is not range-checked, since
            reading its value would break vmap and torch.compile.

        return_iret : bool, default False
            Also return the per-station return code.
            `IRET=0` means normal, `IRET=1` means singular (the station
            coincides with the source, or lies on an edge of the fault),
            `IRET=2` means the station or the source is above the surface:
            a positive `z`, or a source whose shallowest point is above
            `z = 0` (a point source with negative `"depth"`, or a rectangle
            whose upper edge is above the surface; one that just reaches it is
            computed as usual).  For such a source every station is flagged.
            Stations with `IRET != 0` are returned as exactly zero, following
            the original FORTRAN; without this flag there is no way to tell
            those apart from a station whose displacement is genuinely zero.
            (The low-level functions SPOINT, SRECTF, DC3D0 and DC3D do not
            check the source depth.)


        Returns
        -------
        list of torch.Tensor
            If `compute_strain` is `True`, return is a list of 12 tensors 
            (3 displacements and 9 spatial derivatives):
            [ux, uy, uz, uxx, uyx, uzx, uxy, uyy, uzy, uxz, uyz, uzz]
            If `False`, return is a list of 3 tensors (displacements only):
            [ux, uy, uz]
            The shape of each tensor is same as that of `coords["x"]` etc.

        iret : torch.Tensor (int), returned only if `return_iret` is `True`
            Return code, with the same shape as `coords["x"]`.
        """

        coords, params, is_rectangular = _validate(coords, params, fault_origin, nu)

        x, y = coords["x"], coords["y"]
        x_fault, y_fault, depth = params["x_fault"], params["y_fault"], params["depth"]
        strike, dip, rake = params["strike"], params["dip"], params["rake"]
        slip = params["slip"]
        opening = params.get("opening", 0.0)      # tensile / dike opening
        inflation = params.get("inflation", 0.0)  # isotropic point source


        # ---- 1. setup ----
        ss, cs, sd, cd, u_strike, u_dip = setup(strike, dip, rake, slip, is_degree)
        # A source above the surface is run at a harmless depth and reported
        # like a station above it: zero output, IRET = 2 at every station.
        above, depth = _source_above_surface(
            depth, params["width"] if is_rectangular else None, sd, fault_origin)
        xx =  (x - x_fault) * ss + (y - y_fault) * cs
        yy = -(x - x_fault) * cs + (y - y_fault) * ss 


        alpha_1985 = 1 - 2.0 * nu         # MYU/(LAMBDA+MYU), equal to 1/2 if Poisson medium
        alpha_1992 = 1 / (2.0 * (1 - nu)) # (LAMBDA+MYU)/(LAMBDA+2*MYU), equal to 2/3 if Poisson medium

        # ---- 2. model switch ----
        if is_rectangular:
            # rectangular fault 
            length, width = params["length"], params["width"]

            if "z" in coords:
                # DC3D
                z = coords["z"]
                if fault_origin == "topleft":
                    out, iret = DC3D(
                        alpha_1992, xx, yy, z, depth, dip, 0.0, length, -width, 0.0, 
                        u_strike, u_dip, opening, compute_strain, is_degree
                    )
                else:   # "center"
                    out, iret = DC3D(
                        alpha_1992, xx, yy, z, depth, dip, -length/2, +length/2, -width/2, +width/2, 
                        u_strike, u_dip, opening, compute_strain, is_degree
                    )
            else:
                # SRECTF
                if fault_origin == "topleft":
                    yy = yy + width * cd
                    dep = depth + width * sd
                    out, iret = SRECTF(
                        alpha_1985, xx, yy, dep, length, width, sd, cd, 
                        u_strike, u_dip, opening, compute_strain, return_iret=True
                    )
                else:   # "center"
                    xx = xx + length / 2
                    yy = yy + width * cd / 2
                    dep = depth + width * sd / 2
                    out, iret = SRECTF(
                        alpha_1985, xx, yy, dep, length, width, sd, cd, 
                        u_strike, u_dip, opening, compute_strain, return_iret=True
                    )

        else:
            # point source
            if "z" in coords:
                # DC3D0
                z = coords["z"]
                out, iret = DC3D0(
                    alpha_1992, xx, yy, z, depth, dip, 
                    u_strike, u_dip, opening, inflation, compute_strain, is_degree
                )
            else:
                # SPOINT
                out, iret = SPOINT(
                    alpha_1985, xx, yy, depth, sd, cd, 
                    u_strike, u_dip, opening, compute_strain, return_iret=True
                )

        iret = iret.masked_fill(above, 2)
        out = [u.masked_fill(above, 0.0) for u in out]

        # ---- 3. inversely rotate coordinate ----
        if compute_strain:
            if "z" in coords:
                ux, uy, uz, uxx, uyx, uzx, uxy, uyy, uzy, uxz, uyz, uzz = out
            else:
                ux, uy, uz, uxx, uxy, uyx, uyy, uzx, uzy = out
                # derived from surface boundary condition (Okada 1985; eq.42)
                uxz = -uzx
                uyz = -uzy
                uzz = -(uxx + uyy) * nu / (1 - nu) 
            ux, uy, uz = rotate_vector(
                ux, uy, uz, ss, cs
            )
            uxx, uyx, uzx, uxy, uyy, uzy, uxz, uyz, uzz = rotate_tensor(
                uxx, uyx, uzx, uxy, uyy, uzy, uxz, uyz, uzz, ss, cs
            )
            result = [ux, uy, uz, uxx, uyx, uzx, uxy, uyy, uzy, uxz, uyz, uzz]
        else:
            ux, uy, uz = out 
            ux, uy, uz = rotate_vector(
                ux, uy, uz, ss, cs
            )
            result = [ux, uy, uz]

        # Rotating a zero vector/tensor leaves it zero, so the stations flagged
        # by `iret` are still exactly zero here.
        return (result, iret) if return_iret else result
        


    def gradient(self, coords:dict, params:dict, arg:str, 
                 compute_strain:bool=True, is_degree:bool=True, fault_origin:str="topleft", nu:float=0.25):
        """
        Calculate gradient with respect to specified `arg` 
        (one of coordinates or parameters) at the station, 
        given the source parameters.

        Currently, only a single `arg` can be specified.
        If you want to get gradient with respect to multiple args, 
        you need to call this method multiple times.

        
        Parameters
        ----------
        coords : dict of torch.Tensor
            `"x"` and `"y"` are required keys, 
            and `"z"` is optional; giving it selects the Okada (1992)
            formulation. Unrecognised keys are rejected.
            Each value must be torch.Tensor of the same shape (`dim` is arbitrary).

        params : dict of torch.Tensor
            `"x_fault"`, `"y_fault"`, `"depth"`, `"strike"`, `"dip"`, `"rake"` 
            and `"slip"` are required keys, and `"length"` and `"width"` 
            are optional and
            select a rectangular fault (both) or a point source (neither).
            `"opening"` (tensile / dike opening, in the same units as `"slip"`)
            and `"inflation"` (isotropic point source; needs `"z"` and no
            `"length"`/`"width"`) are optional too and default to zero.
            Unrecognised keys are rejected.
            Each value must be a scalar (0-dim), as in `compute`.

        arg : str
            Name of the variable to be differentiated. 
            This should be a key of `coords` or `params`.

        compute_strain : bool, default True
            Option to calculate the spatial derivative of the displacement.

        is_degree : bool, default True
            Flag if `"strike"`, `"dip"` and `"rake"` 
            are in degree or not (= in radian). 

        fault_origin : str, default "topleft"
            In the case of a rectangular fault,
            this flag specifies which point the fault location parameter refers to 
            (ignored for a point source).
            If `fault_origin` is "topleft", then `"x_fault"`, `"y_fault"` and `"depth"` in `params` 
            represent the coordinates of the top left corner of the rectangle.
            If `fault_origin` is "center", then `"x_fault"`, `"y_fault"` and `"depth"` in `params` 
            represent the coordinates of the rectangle's center.
            Other strings cannot be specified.    

        nu : float or torch.Tensor, default 0.25
            Poisson's ratio; see `compute`.


        Returns
        -------
        list of torch.Tensor
            Same as the `compute` method, 
            but each tensor is differentiated by `arg`.
        """

        coords, params, _ = _validate(coords, params, fault_origin, nu)

        if ("z" in coords) and (arg in ["x", "y", "z"]):
            x, y, z = coords["x"], coords["y"], coords["z"]
            xx, yy, zz = x.flatten(), y.flatten(), z.flatten()
            argnum = COORDINATE_AXIS[arg]

            def _fn(x, y, z):
                coords2 = {"x": x, "y": y, "z": z}
                return self.compute(coords2, params, compute_strain, is_degree, fault_origin, nu)

            _fn_grad = vmap(jacfwd(_fn, argnums=argnum))
            grads = _fn_grad(xx, yy, zz)

            return [g.reshape(x.shape) for g in grads]

        elif ("z" not in coords) and (arg in ["x", "y"]):
            x, y = coords["x"], coords["y"]
            xx, yy = x.flatten(), y.flatten()
            argnum = COORDINATE_AXIS[arg]

            def _fn(x, y):
                coords2 = {"x": x, "y": y}
                return self.compute(coords2, params, compute_strain, is_degree, fault_origin, nu)
            
            _fn_grad = vmap(jacfwd(_fn, argnums=argnum))
            grads = _fn_grad(xx, yy)

            return [g.reshape(x.shape) for g in grads]
        elif arg in params:
            p = params[arg]

            def _fn(p):
                params2 = params.copy()
                params2[arg] = p
                return self.compute(coords, params2, compute_strain, is_degree, fault_origin, nu)

            # `p` is not detached: the result stays in the autograd graph of
            # every input, `params[arg]` included, so a loss built from it can
            # be back-propagated (it used to give `params[arg].grad = None`).
            return jacfwd(_fn)(p)
        else:
            raise ValueError(
                f"arg={arg!r} is not differentiable here: it must be a key of "
                f"'coords' {sorted(coords)} or of 'params' {sorted(params)}.")
            
            



    def hessian(self, coords:dict, params:dict, arg1:str, arg2:str, 
                compute_strain:bool=True, is_degree:bool=True, fault_origin:str="topleft", nu:float=0.25):
        """
        Calculate hessian (2nd-order derivatives) with respect to 
        specified `arg1` and `arg2` at the station, 
        given the source parameters.

        
        Parameters
        ----------        
        coords : dict of torch.Tensor
            `"x"` and `"y"` are required keys, 
            and `"z"` is optional; giving it selects the Okada (1992)
            formulation. Unrecognised keys are rejected.
            Each value must be torch.Tensor of the same shape (`dim` is arbitrary).

        params : dict of torch.Tensor
            `"x_fault"`, `"y_fault"`, `"depth"`, `"strike"`, `"dip"`, `"rake"` 
            and `"slip"` are required keys, and `"length"` and `"width"` 
            are optional and
            select a rectangular fault (both) or a point source (neither).
            `"opening"` (tensile / dike opening, in the same units as `"slip"`)
            and `"inflation"` (isotropic point source; needs `"z"` and no
            `"length"`/`"width"`) are optional too and default to zero.
            Unrecognised keys are rejected.
            Each value must be a scalar (0-dim), as in `compute`.

        arg1, arg2 : str
            Names of the variable to be differentiated. 
            These should be keys of `coords` or `params`.
            Both `arg1` and `arg2` must be variables of the same kind;
            both must be `coords` or both must be `params`.
            The mixed derivatives (one coordinate, one parameter) of the
            displacement are available instead from
            `gradient(..., arg=<parameter>, compute_strain=True)`: its last nine
            outputs are the parameter derivatives of the displacement gradient.

        compute_strain : bool, default True
            Option to calculate the spatial derivative of the displacement.

        is_degree : bool, default True
            Flag if `"strike"`, `"dip"` and `"rake"`
            are in degree or not (= in radian).

        fault_origin : str, default "topleft"
            In the case of a rectangular fault,
            this flag specifies which point the fault location parameter refers to
            (ignored for a point source).
            If `fault_origin` is "topleft", then `"x_fault"`, `"y_fault"` and `"depth"` in `params`
            represent the coordinates of the top left corner of the rectangle.
            If `fault_origin` is "center", then `"x_fault"`, `"y_fault"` and `"depth"` in `params`
            represent the coordinates of the rectangle's center.
            Other strings cannot be specified.

        nu : float or torch.Tensor, default 0.25
            Poisson's ratio; see `compute`.


        Returns
        -------
        list of torch.Tensor
            Same as the `compute` method, 
            but each tensor is differentiated by `arg1` and `arg2`.
        """


        coords, params, _ = _validate(coords, params, fault_origin, nu)

        # Report the *actual* problem: an arg that is simply absent used to be
        # rejected with the "both must be of the same kind" message, which sent
        # the reader looking for the wrong mistake.
        for label, arg in (("arg1", arg1), ("arg2", arg2)):
            if (arg not in coords) and (arg not in params):
                raise ValueError(
                    f"{label}={arg!r} is not a key of 'coords' {sorted(coords)} "
                    f"or of 'params' {sorted(params)}.")
        if not ((arg1 in coords and arg2 in coords)
                or (arg1 in params and arg2 in params)):
            raise ValueError(
                f"arg1={arg1!r} and arg2={arg2!r} must both be coordinates or "
                f"both be source parameters; mixed second derivatives "
                f"(coordinate x parameter) are not supported here. They are "
                f"what gradient(..., arg=<parameter>, compute_strain=True) "
                f"returns as its last nine outputs.")


        if ("z" in coords) and (arg1 in ["x", "y", "z"]) and (arg2 in ["x", "y", "z"]):
            x, y, z = coords["x"], coords["y"], coords["z"]
            xx, yy, zz = x.flatten(), y.flatten(), z.flatten()

            argnum1, argnum2 = COORDINATE_AXIS[arg1], COORDINATE_AXIS[arg2]

            def _fn(x, y, z):
                coords2 = {"x": x, "y": y, "z": z}
                return self.compute(coords2, params, compute_strain, is_degree, fault_origin, nu)
            
            _fn_hessian = vmap(jacfwd(jacfwd(_fn, argnums=argnum2), argnums=argnum1))
            hessians = _fn_hessian(xx, yy, zz)

            return [h.reshape(x.shape) for h in hessians]

        elif ("z" not in coords) and (arg1 in ["x", "y"]) and (arg2 in ["x", "y"]):
            x, y = coords["x"], coords["y"]
            xx, yy = x.flatten(), y.flatten()

            argnum1, argnum2 = COORDINATE_AXIS[arg1], COORDINATE_AXIS[arg2]

            def _fn(x, y):
                coords2 = {"x": x, "y": y}
                return self.compute(coords2, params, compute_strain, is_degree, fault_origin, nu)
            
            _fn_hessian = vmap(jacfwd(jacfwd(_fn, argnums=argnum2), argnums=argnum1))
            hessians = _fn_hessian(xx, yy)

            return [h.reshape(x.shape) for h in hessians]

        else:   # both are source parameters (the checks above leave nothing else)
            # Not detached, as in `gradient`: the result stays differentiable
            # with respect to every input, `params[arg1]`/`params[arg2]` included.
            if arg1 == arg2:
                def _fn(p):
                    params2 = params.copy()
                    params2[arg1] = p
                    return self.compute(coords, params2, compute_strain, is_degree, fault_origin, nu)

                return jacfwd(jacfwd(_fn))(params[arg1])
            else:
                def _fn(p1, p2):
                    params2 = params.copy()
                    params2[arg1] = p1
                    params2[arg2] = p2
                    return self.compute(coords, params2, compute_strain, is_degree, fault_origin, nu)

                return jacfwd(jacfwd(_fn, argnums=1), argnums=0)(params[arg1], params[arg2])
