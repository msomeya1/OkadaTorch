import math
from typing import NamedTuple

import torch
from torch import Tensor

PI2 = 2.0 * torch.pi

# --- thresholds -------------------------------------------------------------
# Length comparisons are relative, not absolute.  A fixed `|xi| < 1e-6` means
# "within a millimetre" in kilometres and "within a micron" in metres, so the
# same fault used to give different answers depending on the unit chosen (and
# `R * (R + xi)` was compared against a length, though it is an area).  Scaling
# with the machine epsilon of the working dtype also keeps the guards alive in
# float32, where a float64-sized tolerance never fires.
#
# The factor has to stay small enough to be a noise floor in float32 as well:
# 1e4 works out to 1.2e-3 there, which snaps coordinates over hundreds of metres
# on a 200 km fault and costs three digits of accuracy.
REL_EPS_FACTOR = 1.0e2


def _rel_eps(reference):
    """Relative tolerance for length comparisons, tied to the working precision.

    Tied to the dtype so that the same code guards float32 and float64: a fixed
    float64-sized tolerance sits below the float32 resolution and never fires.
    """
    return REL_EPS_FACTOR * torch.finfo(reference.dtype).eps


def _length_scale(*values, reference):
    """Largest magnitude among `values`, as a tensor like `reference`.

    Detached: a tolerance must not contribute to the gradient.
    """
    out = None
    for v in values:
        v = torch.abs(torch.as_tensor(v, dtype=reference.dtype,
                                      device=reference.device).detach())
        out = v if out is None else torch.maximum(out, v)
    return out


def _as_tensor_like(value, reference):
    """Return `value` as a tensor sharing `reference`'s dtype and device.

    A no-op for tensors, so autograd history is preserved.  Needed because the
    branchless formulation feeds scalars such as `CD` to `torch.where`, which
    requires its condition to be a tensor.
    """
    if torch.is_tensor(value):
        return value
    return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)


def _safe_div(numerator, denominator, keep, fill=0.0):
    """`numerator / denominator` where `keep` is true, `fill` elsewhere.

    `torch.where(keep, n / d, fill)` looks equivalent and is not: `torch.where`
    evaluates both arguments, so the discarded branch still divides by zero and
    its `inf` reaches the backward pass as `0 * inf = nan`.  Sanitising the
    denominator first leaves the selected values bit-identical.
    """
    denominator = torch.as_tensor(denominator)
    safe = torch.where(keep, denominator, torch.ones_like(denominator))
    return torch.where(keep, numerator / safe, torch.full_like(safe, fill))


def _atan_ratio(numerator, denominator):
    """`atan(numerator / denominator)`, zero where `denominator` is zero.

    Okada sets these arctangents to zero where the denominator vanishes (the
    mean of the two one-sided limits, +-pi/2).  The derivative, however, is
    finite there: d/d(den) atan(num/den) = -num / (num**2 + den**2).  Where
    |num| > |den| use atan(u) = sign(u) pi/2 - atan(1/u), which takes the
    same value but differentiates without dividing by the denominator.
    """
    abs_num, abs_den = torch.abs(numerator), torch.abs(denominator)
    # Each form is kept a factor of 2 past the switch at |num| = |den|, so that
    # both are valid there; the strict `<` also excludes a zero denominator.
    # A compiler may evaluate a mask once per use with different rounding
    # (fused multiply-add; XLA does, in OkadaJAX).  If the selecting mask
    # `|num| > |den|` also guarded the divisions, a tie could select the form
    # whose division had been blanked, an error of pi/4 (0.125 x slip).
    direct = torch.atan(_safe_div(
        numerator, denominator, abs_num < 2.0 * abs_den))
    inverse = (torch.sign(numerator) * torch.sign(denominator) * (torch.pi / 2)
               - torch.atan(_safe_div(
                   denominator, numerator, abs_den < 2.0 * abs_num)))
    return torch.where(abs_num > abs_den, inverse, direct)


def _safe_log(value, keep, fill=0.0):
    """`log(value)` where `keep` is true, `fill` elsewhere.  See `_safe_div`."""
    value = torch.as_tensor(value)
    safe = torch.where(keep, value, torch.ones_like(value))
    return torch.where(keep, torch.log(safe), torch.full_like(safe, fill))


# --- one formula for every dip ------------------------------------------------
# Okada's inclined-fault forms of the A/B/C (1985) and AI/AJ/AK (1992) terms
# divide by cos(dip), up to 1/cos**3, and the divergences cancel between terms,
# which loses all precision near a vertical fault (and the derivative in dip
# even sooner).  The forms below are the same functions without the division,
# valid for every dip, cos(dip) = 0 included, so there is no separate
# vertical-fault branch and no rounding of a near-vertical dip.  With
# s = |sin(dip)|, c = cos(dip),
#   k = c / (1 + s),  w = Q + k ET',  v = ET' - k Q,  t = -c w / (R + ET'),
#   Q1 = R + ET' - k Q,  u = -k XI / Q1,
# (ET' = sigma ET, sigma = sign(sin(dip)); see `_regular_terms`), and
#   L1(t) = (log1p(t) - t) / t**2,   L(t) = log1p(t) / t,
#   T2(u) = (atan(u) - u) / u**3,    T(u) = atan(u) / u,
# all finite at t = 0, u = 0.  A5, A1 and AI4 differ from Okada's by a term
# that does not depend on ET (A5 carries +-pi/c per corner in Okada's form);
# it cancels between the two ET corners, so the per-corner values differ but
# the displacements and strains do not.
#
# Series of T2 and L1 (see `_T2_T`, `_L1_L`) for small arguments: the direct
# forms cancel there, and each derivative loses another digit or so.  The
# switches are where the direct forms are good to ~1e-15 (float64) in the value
# and the first two derivatives; the number of terms is what the series needs
# at the switch for AUX_TOL (float64) or AUX_TOL32.
AUX_SWITCH_T2 = 0.2      # |u| below this: series for T2(u) = (atan(u) - u) / u**3
AUX_SWITCH_L1 = 0.1      # |z| below this: series for S3(z), z = t / (2 + t)
AUX_TOL = 1.0e-13
AUX_TOL32 = 3.0e-8


def _n_terms(dtype, x_max):
    """Number of series terms for truncation error AUX_TOL (float64) at x_max."""
    tol = AUX_TOL if dtype == torch.float64 else AUX_TOL32
    return max(1, math.ceil(math.log(tol) / math.log(x_max)))


def _T2_T(u):
    """T2(u) = (atan(u) - u) / u**3 and T(u) = atan(u) / u, both finite at 0.

    Series below |u| = AUX_SWITCH_T2, direct forms above.  A compiler may
    evaluate a comparison once per use with different rounding (see
    `_atan_ratio`), so the guards that keep each branch finite are a factor 2
    wider than the switch, and whichever branch is selected is valid there.
    """
    au = torch.abs(u)
    small = au < AUX_SWITCH_T2
    us = torch.where(au < 2.0 * AUX_SWITCH_T2, u, torch.zeros_like(u))
    x = us * us
    n_t = _n_terms(u.dtype, AUX_SWITCH_T2**2)
    ser = torch.full_like(u, (-1.0) ** n_t / (2 * n_t + 1))
    for n in reversed(range(n_t - 1)):
        ser = ser * x + (-1.0) ** (n + 1) / (2 * n + 3)
    ul = torch.where(au > 0.5 * AUX_SWITCH_T2, u, torch.ones_like(u))
    at = torch.atan(ul)
    T2 = torch.where(small, ser, (at - ul) / ul**3)
    T = torch.where(small, 1.0 + x * ser, at / ul)
    return T2, T


def _L1_L(t):
    """L1(t) = (log1p(t) - t) / t**2 and L(t) = log1p(t) / t, for t > -1.

    With z = t / (2 + t), log1p(t) = 2 atanh(z) and
    L1 = -1/(2 + t) + 2 t / (2 + t)**3 * S3,  S3 = (atanh(z) - z) / z**3,
    which has no cancellation; S3 is a series in z**2 for |z| < AUX_SWITCH_L1.
    Elsewhere the direct forms.  Guards as in `_T2_T`.
    """
    tp2 = 2.0 + t
    itp2 = 1.0 / tp2
    z = t * itp2
    az = torch.abs(z)
    small = az < AUX_SWITCH_L1
    near = az < 2.0 * AUX_SWITCH_L1
    zero = torch.zeros_like(t)
    zs = torch.where(near, z, zero)
    x = zs * zs
    n_t = _n_terms(t.dtype, AUX_SWITCH_L1**2)
    ser = torch.full_like(t, 1.0 / (2 * n_t + 1))
    for n in reversed(range(n_t - 1)):
        ser = ser * x + 1.0 / (2 * n + 3)
    ts = torch.where(near, t, zero)
    L1s = itp2 * (2.0 * ts * itp2**2 * ser - 1.0)
    tl = torch.where(az > 0.5 * AUX_SWITCH_L1, t, torch.ones_like(t))
    lg = torch.log1p(tl)
    L1 = torch.where(small, L1s, (lg - tl) / tl**2)
    L = torch.where(small, 1.0 + ts * L1s, lg / tl)
    return L1, L


class RegularTerms(NamedTuple):
    sigma: Tensor     # +1 for sin(dip) >= 0, -1 below (mirror)
    sp: Tensor        # |sin(dip)|
    ETp: Tensor       # sigma * ET
    reg: Tensor       # on the regular set of the (mirrored) formula
    one_s: Tensor     # 1 + |sin(dip)|
    K: Tensor         # cos(dip) / (1 + |sin(dip)|)
    RE_s: Tensor      # R + ETp (a positive dummy off the regular set)
    iRE: Tensor       # 1 / (R + ETp), 0 off the regular set
    DLE: Tensor       # log(R + ETp), 0 off the regular set
    W: Tensor
    V: Tensor
    WR: Tensor        # W / (R + ETp), 0 off the regular set
    L1t: Tensor
    Lt: Tensor
    iQ1: Tensor       # 1 / Q1, 0 where Q1 = 0 or off the regular set
    XQ1: Tensor
    T2u: Tensor
    a5: Tensor        # A5 / ALP of the mirrored formula, before the factor sigma
    CD_s: Tensor      # cos(dip), 1 where it is 0
    dA5: Tensor       # continuation of A5 where Q1 < 0 (see below)


def _regular_terms(XI, ET, Q, R, RET, ret_nonzero, XQ2, SD, CD):
    """Quantities shared by the A/AI terms of `_SRECTG` and `_UB` (no 1/cos(dip)).

    For sin(dip) < 0 the formula is evaluated at the mirror (ET, SD) -> (-ET, -SD)
    and the terms are multiplied by +1 or sigma; R, Q, XI, cos(dip) and R + D
    are unchanged by the mirror.  Everything that the A/B/C terms divide by is
    zeroed off the regular set (Okada's singular line XI = Q = 0, ET < 0 and
    its immediate neighbourhood, `ret_nonzero`), so those terms come out 0 there.
    """
    one = torch.ones_like(R)
    zero = torch.zeros_like(R)
    SD = _as_tensor_like(SD, R)
    CD = _as_tensor_like(CD, R)
    sigma = torch.copysign(torch.ones_like(SD), SD)
    pos = sigma > 0.0
    sp = sigma * SD
    ETp = sigma * ET
    # R + ET' for the mirror is R - ET, without cancellation for ET > 0.
    et_pos = ET > 0.0
    RpET = torch.where(et_pos, R + ET, one)
    REm = torch.where(et_pos, XQ2 / RpET, R - ET)
    reg = torch.where(pos, ret_nonzero, REm > 0.0)
    # The denominators are guarded by their own sign, not by `reg`: a compiler
    # may round the two uses of a mask differently (see `_atan_ratio`), and a
    # point that `reg` selects must never have had its denominator replaced.
    RE_raw = torch.where(pos, RET, REm)
    RE_s = torch.where(RE_raw > 0.0, RE_raw, one)
    iRE = torch.where(reg, 1.0 / RE_s, zero)
    DLEp = torch.where(reg, torch.log(RE_s), zero)

    one_s = 1.0 + sp
    K = CD / one_s
    W = Q + K * ETp
    V = ETp - K * Q
    WR = W * iRE
    t = (-CD) * WR
    L1t, Lt = _L1_L(torch.where(t > -1.0, t, zero))
    Q1 = RE_s - K * Q
    # Q1 < 0 happens only where cos(dip) is not small (k Q > R + ET').  The
    # formulas stay valid there with atan(u) on its principal branch; the
    # continuous function (2/c) atan2(-k XI, Q1) differs from that by the
    # constant -(2 pi / c) sign(XI), added below (`dA5`).
    q1_nonzero = Q1 != 0.0
    iQ1 = torch.where(reg & q1_nonzero, 1.0 / torch.where(q1_nonzero, Q1, one), zero)
    XQ1 = XI * iQ1
    T2u, Tu = _T2_T(-K * XQ1)
    a5 = (-2.0 / one_s) * XQ1 * Tu
    CD_s = torch.where(CD == 0.0, torch.ones_like(CD), CD)
    dA5 = torch.where(reg & (Q1 < 0.0), torch.sign(XI) * ((-2.0 * torch.pi) / CD_s), zero)
    a5 = a5 + dA5
    return RegularTerms(sigma, sp, ETp, reg, one_s, K, RE_s, iRE, DLEp, W, V, WR,
                        L1t, Lt, iQ1, XQ1, T2u, a5, CD_s, dA5)


def _a1_like(REG, XI, RD, Q, sign):
    """A1 / ALP (sign = +1) or AI4 / sigma (sign = -1) of the mirrored formula.

    Zero off the regular set (iQ1 = 0 there).  Where Q1 < 0, the same constant
    as in A5 through A1 = -XI/(RD c) - (s/c) A5 and AI4 = XI s/(RD c) + A5/c.
    """
    K_, s_, E_, one_s = REG.K, REG.sp, REG.ETp, REG.one_s
    if sign > 0:
        out = (-XI * (K_ * (REG.RE_s + 2.0 * s_ * E_) + (2.0 * s_ - 1.0) * Q)
               / (one_s * RD) * REG.iQ1
               + 2.0 * s_ * K_ / one_s**2 * REG.XQ1**3 * REG.T2u)
        return out - s_ / REG.CD_s * REG.dA5
    out = (XI * ((2.0 - s_) * Q + 2.0 * K_ * E_ - K_ * (s_ + 2.0) * REG.RE_s)
           / (one_s * RD) * REG.iQ1
           - 2.0 * K_ / one_s**2 * REG.XQ1**3 * REG.T2u)
    return out + REG.dA5 / REG.CD_s


def _lam_gam(REG, RD):
    """LAM and GAM, with A4 = LAM + k DLE' and A3 = sigma (GAM - DLE'/(1 + s')).

    LAM = -(w/RE') L(t) and GAM = ET'/((1+s') RD) + s' w**2/(RD RE')
    + s' (w/RE')**2 L1(t); 0 off the regular set.
    """
    WR = REG.WR
    LAM = -WR * REG.Lt
    GAM = (torch.where(REG.reg, REG.ETp, torch.zeros_like(REG.ETp)) / (REG.one_s * RD)
           + REG.sp * WR * REG.W / RD + REG.sp * WR**2 * REG.L1t)
    return LAM, GAM


def _snap(value, scale):
    """Round `value` to exactly zero when it is negligible compared with `scale`.

    `scale` is the length the comparison is relative to, so that a station a
    rounding error away from a fault edge is classified the same as one exactly
    on it whatever unit the caller uses.
    """
    value = torch.as_tensor(value)
    # value + (-value) is exactly zero, and the gradient passes through: the
    # formulas downstream are differentiated at zero instead of seeing a constant.
    return value + _snap_offset(value, scale)


def _snap_offset(value, scale):
    """What `_snap` adds to `value`; constant w.r.t. autograd."""
    value = value.detach()
    return torch.where(torch.abs(value) < _rel_eps(value) * scale,
                       -value, torch.zeros_like(value))


def _on_fault_edge(XI0, XI1, ET0, ET1, Q, scale):
    """Okada's singular-case test: does the station lie on an edge of the fault?

    The condition the original `DC3D` uses to set `IRET = 1`, reused for
    `SPOINT` / `SRECTF`, which have no return code of their own, so that a fault
    reaching the surface behaves the same through either formulation.  `scale`
    is the fault dimensions.
    """
    return _is_edge(*(_snap(v, scale) for v in (XI0, XI1, ET0, ET1, Q)))


def _is_edge(xi0, xi1, et0, et1, q):
    """The test of `_on_fault_edge`, on coordinates that are already snapped."""
    return torch.logical_and(q == 0.0, torch.logical_or(
        torch.logical_and(xi0 * xi1 <= 0.0, et0 * et1 == 0.0),
        torch.logical_and(et0 * et1 <= 0.0, xi0 * xi1 == 0.0),
    ))


def _dummy_where(flag, *tensors, value=1.0):
    """Replace flagged elements with a harmless constant.

    Zeroing a singular station's output repairs its value but not its gradient:
    `torch.where` hands zero back to the discarded branch, which then evaluates
    `0 * d(nan)/dx`.  Giving those stations a dummy geometry keeps every
    intermediate finite instead.  `xi = eta = q = 1` clears every guard.
    """
    return [torch.where(flag, torch.full_like(t, value), t) for t in tensors]


def _blank_where(flag, tensors):
    """Return `tensors` with the flagged elements set to zero."""
    return [torch.where(flag, torch.zeros_like(t), t) for t in tensors]


def _SRECTG(ALP, XI, ET, Q, SD, CD, DISL1, DISL2, DISL3, compute_strain,
            xi_line=0.0, et_line=0.0):
    """
    Indefinite integral of surface displacements, strains and tilts
    due to finite fault in a semi-infinite medium.

    Parameters
    ----------
    ALP : float or torch.Tensor
        Medium constant. myu/(lambda+myu)
    XI, ET, Q : torch.Tensor
        Fault coordinate.
    SD, CD : float or torch.Tensor
        Sin, Cosine of dip-angle. 
        Any dip, vertical included (no special values are needed there).
    DISL1, DISL2, DISL3 : float or torch.Tensor
        Strike-, dip- and tensile-dislocation.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.
    xi_line, et_line : float or array
        Squared distances to the lines ET = Q = 0 and XI = Q = 0 below which their
        negative extensions count as reached (see `SRECTF`).

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 6 spatial derivatives:
        [U1, U2, U3, U11, U12, U21, U22, U31, U32]
        If `False`, U is a list of 3 displacements only:
        [U1, U2, U3]

        U1, U2, U3 : torch.Tensor
            Displacement. unit = (unit of dislocation) 
        U11, U12, U21, U22 : torch.Tensor
            Strain. unit = (unit of dislocation) / (unit of XI,ET,Q)
        U31, U32 : torch.Tensor
            Tilt. unit = (unit of dislocation) / (unit of XI,ET,Q)

    Notes
    -----
    Original FORTRAN code was written by Y.Okada in Jan. 1985.
    PyTorch implementation by M.Someya in 2025.
    """

    # Initialization
    if compute_strain:
        U1, U2, U3, U11, U12, U21, U22, U31, U32 = [torch.zeros_like(XI) for _ in range(9)]
    else:
        U1, U2, U3 = [torch.zeros_like(XI) for _ in range(3)]


    XI2 = XI**2
    ET2 = ET**2
    Q2 = Q**2 
    R2 = XI2 + ET2 + Q2 
    R = torch.sqrt(R2)
    D = ET * SD - Q * CD
    Y = ET * CD + Q * SD
    # R + ET and R + XI without cancellation.  For ET < 0 (XI < 0) use
    # (XI**2 + Q**2) / (R - ET) and (ET**2 + Q**2) / (R - XI), the same
    # quantities computed to full precision.
    one = torch.ones_like(R)
    et_neg, xi_neg = ET < 0.0, XI < 0.0
    RpET = R + ET
    RmET = torch.where(et_neg, R - ET, one)        # 1 where unused, never 0
    XQ2 = XI2 + Q2
    RET = torch.where(et_neg, XQ2 / RmET, RpET)
    RpXI = R + XI
    RmXI = torch.where(xi_neg, R - XI, one)
    RXI = torch.where(xi_neg, (ET2 + Q2) / RmXI, RpXI)
    RD = R + D

    SD = _as_tensor_like(SD, R)
    CD = _as_tensor_like(CD, R)

    ret_nonzero = (RET > 0.0) & (XQ2 >= et_line)
    TT = _atan_ratio(XI * ET, Q * R)        # zero at Q == 0, as in the FORTRAN
    RE = _safe_div(1.0, RET, ret_nonzero)
    DLE = torch.where(ret_nonzero,
                    torch.log(torch.where(ret_nonzero, RET, one)), -torch.log(RmET))
    # RRX = 1/(R(R+XI)) diverges on the negative extension of the fault edge.
    # Y*Q*RRX and D*Q*RRX stay of order one there and cancel between the two XI
    # corners, so both corners must drop them together: `xi_line` comes from the
    # nearer corner and is shared.  Dropping them within sqrt(eps) * (distance to
    # the nearer corner) of the line changes the displacement by O(eps) and
    # removes the eps/rho rounding noise from the strain.
    rho2 = ET2 + Q2
    rrx_regular = ~xi_neg | (rho2 > xi_line)        # implies RXI > 0
    RRX = _safe_div(1.0, R * RXI, rrx_regular)

    RRE = RE / R

    # A, B and C terms -- one formula valid for every dip, cos(dip) = 0 included
    # (see `_regular_terms`).  No branch on the dip: the same expressions are
    # evaluated for an inclined and a vertical fault.
    REG = _regular_terms(XI, ET, Q, R, RET, ret_nonzero, XQ2, SD, CD)
    s_, E_ = REG.sp, REG.ETp
    one_s, K_, RE_s, W, V, iRE = REG.one_s, REG.K, REG.RE_s, REG.W, REG.V, REG.iRE
    ALPsg = ALP * REG.sigma

    # Mirror parity: A4, A1, C1, B1 even; A3, A5, C3, B2 odd (times sigma).
    # All of them are zero off the regular set (iRE, iQ1 and RRDr vanish there).
    LAM, GAM = _lam_gam(REG, RD)
    A4 = ALP * (LAM + K_ * REG.DLE)
    A3 = ALPsg * (GAM - REG.DLE / one_s)
    A5 = ALPsg * REG.a5
    A1 = ALP * _a1_like(REG, XI, RD, Q, +1)
    A2 = -ALP * DLE - A3


    if compute_strain:
        RRD = 1.0 / (R * RD)
        AXI = (2.0 * R + XI) * RRX**2 / R
        AET = (2.0 * R + ET) * RRE**2 / R
        R3 = R**3

        RRDr = torch.where(REG.reg, RRD, torch.zeros_like(RRD))
        QWV = Q * W * iRE + V                 # (Q*W + V*(R+ET')) / (R+ET')
        C1 = XI * RRDr * (K_ + s_ * W * iRE)
        C3 = -RRDr * QWV
        B2 = XI * RRDr / RD * (V + s_ * K_ * W + s_**2 * W**2 * iRE + CD * Q
                               - s_ * (s_ * E_ + RE_s) / one_s)
        B1 = RRDr / RD * (W * (R - s_ * QWV)
                          - (CD * (Q2 + E_ * RE_s) + s_ * Q * R) / one_s)
        B1 = ALP * B1
        B2 = ALPsg * B2
        C1 = ALP * C1
        C3 = ALPsg * C3

        B3 = -ALP * XI * RRE - B2
        B4 = -ALP * (CD / R + Q * SD * RRE) - B1
        C2 = ALP * (-SD / R + Q * CD * RRE) - C3



    # STRIKE-SLIP CONTRIBUTION
    UN = DISL1 / PI2
    REQ = RRE * Q
    U1 = U1 - UN * (REQ * XI + TT          + A1 * SD)
    U2 = U2 - UN * (REQ * Y  + Q * CD * RE + A2 * SD)
    U3 = U3 - UN * (REQ * D  + Q * SD * RE + A4 * SD)

    if compute_strain:
        U11 = U11 + UN * (XI2 * Q * AET - B1 * SD)
        # D / rho2 cancels between the two XI corners like the terms in RRX.
        # D / (ET2 + Q2) is 0/0 for a station on the fault-edge line (ET = Q = 0).
        # The original FORTRAN never evaluates it there because the whole
        # strike-slip block sits behind `IF(DISL1.NE.0)`; now that the block is
        # unconditional the division has to be guarded explicitly, otherwise
        # DISL1 = 0 would turn a finite result into 0 * nan.
        et2q2_nonzero = rho2 > xi_line
        U12 = U12 + UN * (XI2 * XI * (_safe_div(D, rho2, et2q2_nonzero) / R3
                                      - AET * SD) - B2 * SD)
        U21 = U21 + UN * (XI * Q / R3 * CD + (XI * Q2 * AET - B2) * SD)
        U22 = U22 + UN * (Y * Q / R3 * CD + (Q * SD * (Q2 * AET - 2.0 * RRE) - (XI2 + ET2) / R3 * CD - B4) * SD)
        U31 = U31 + UN * (-XI * Q2 * AET * CD + (XI * Q / R3 - C1) * SD)
        U32 = U32 + UN * (D * Q / R3 * CD + (XI2 * Q * AET * CD - SD / R + Y * Q / R3 - C2) * SD)


    # DIP-SLIP CONTRIBUTION
    UN = DISL2 / PI2
    SDCD = SD * CD
    U1 = U1 - UN * (Q / R                 - A3 * SDCD)
    U2 = U2 - UN * (Y * Q * RRX + CD * TT - A1 * SDCD)
    U3 = U3 - UN * (D * Q * RRX + SD * TT - A5 * SDCD)

    if compute_strain:
        U11 = U11 + UN * (XI * Q / R3                + B3 * SDCD)
        U12 = U12 + UN * (Y * Q / R3  - SD / R       + B1 * SDCD)
        U21 = U21 + UN * (Y * Q / R3  + Q * CD * RRE + B1 * SDCD)
        U22 = U22 + UN * (Y**2  * Q * AXI - (2.0 * Y * RRX + XI * CD * RRE) * SD + B2 * SDCD)
        U31 = U31 + UN * (D * Q / R3  + Q * SD * RRE + C3 * SDCD)
        U32 = U32 + UN * (Y * D * Q * AXI - (2.0 * D * RRX + XI * SD * RRE) * SD + C1 * SDCD)


    # TENSILE-FAULT CONTRIBUTION
    UN = DISL3 / PI2
    SDSD = SD**2
    U1 = U1 + UN * (Q2 * RRE                                - A3 * SDSD)
    U2 = U2 + UN * (-D * Q * RRX - SD * (XI * Q * RRE - TT) - A1 * SDSD)
    U3 = U3 + UN * ( Y * Q * RRX + CD * (XI * Q * RRE - TT) - A5 * SDSD)

    if compute_strain:
        U11 = U11 - UN * (XI * Q2 * AET                    + B3 * SDSD)
        U12 = U12 - UN * (-D * Q / R3 - XI2 * Q * AET * SD + B1 * SDSD)
        U21 = U21 - UN * (Q2 * (CD / R3 + Q * AET * SD)    + B1 * SDSD)
        U22 = U22 - UN * ((Y * CD - D * SD) * Q2 * AXI - 2.0 * Q * SD * CD * RRX - (XI * Q2 * AET - B2) * SDSD)
        U31 = U31 - UN * (Q2 * (SD / R3 - Q * AET * CD) + C3 * SDSD)
        U32 = U32 - UN * ((Y * SD + D * CD) * Q2 * AXI + XI * Q2 * AET * SD * CD - (2.0 * Q * RRX - C1) * SDSD)



    if compute_strain:
        return [U1, U2, U3, U11, U12, U21, U22, U31, U32]
    else:
        return [U1, U2, U3]





def _UA0(X, Y, D, POT1, POT2, POT3, POT4, C0, C1, compute_strain):
    """
    Displacement and strain at depth (Part-A) 
    due to buried point source in a semi-infinite medium.

    Parameters
    ----------
    X, Y, D : torch.Tensor
        Station coordinates in fault system.
    POT1, POT2, POT3, POT4 : float or torch.Tensor
        Strike-, dip-, tensile- and inflate-potency.
    C0, C1
        `MediumConstants` and `PointGeometry` bundles.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 9 spatial derivatives:
        [UX, UY, UZ, UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ]
        If `False`, U is a list of 3 displacements only:
        [UX, UY, UZ]
    """

    # Initialization
    N_variable = 12 if compute_strain else 3
    U = [torch.zeros_like(X) for _ in range(N_variable)]
    DU = [None] * N_variable


    ALP1, ALP2, SD, CD = C0.ALP1, C0.ALP2, C0.SD, C0.CD
    P, Q, S, T, XY, X2, R3, QR = C1.P, C1.Q, C1.S, C1.T, C1.XY, C1.X2, C1.R3, C1.QR


    if compute_strain:
        S2D, C2D = C0.S2D, C0.C2D
        R5, QRX, A3, A5, B3, C3 = C1.R5, C1.QRX, C1.A3, C1.A5, C1.B3, C1.C3 
        UY, VY, WY, UZ, VZ, WZ = C1.UY, C1.VY, C1.WY, C1.UZ, C1.VZ, C1.WZ   


    # STRIKE-SLIP CONTRIBUTION
    DU[ 0] =  ALP1 * Q / R3      + ALP2 * X2    * QR
    DU[ 1] =  ALP1 * X / R3 * SD + ALP2 * XY    * QR
    DU[ 2] = -ALP1 * X / R3 * CD + ALP2 * X * D * QR

    if compute_strain:
        DU[ 3] = X * QR * (-ALP1 + ALP2 * (1.0 + A5))
        DU[ 4] =  ALP1 * A3 / R3 * SD + ALP2 * Y * QR * A5
        DU[ 5] = -ALP1 * A3 / R3 * CD + ALP2 * D * QR * A5
        DU[ 6] =  ALP1 * (SD / R3 - Y * QR) + ALP2 * 3.0 * X2 / R5 * UY
        DU[ 7] = 3.0 * X / R5 * (-ALP1 * Y * SD + ALP2 * (Y * UY + Q))
        DU[ 8] = 3.0 * X / R5 * ( ALP1 * Y * CD + ALP2 * D * UY)
        DU[ 9] = ALP1 * (CD / R3 + D * QR) + ALP2 * 3.0 * X2 / R5 * UZ
        DU[10] = 3.0 * X / R5 * ( ALP1 * D * SD + ALP2 * Y * UZ)
        DU[11] = 3.0 * X / R5 * (-ALP1 * D * CD + ALP2 * (D * UZ - Q))

    for I in range(N_variable):
        U[I] = U[I] + POT1 / PI2 * DU[I]



    # DIP-SLIP CONTRIBUTION
    DU[ 0] =                  ALP2 * X * P * QR
    DU[ 1] =  ALP1 * S / R3 + ALP2 * Y * P * QR
    DU[ 2] = -ALP1 * T / R3 + ALP2 * D * P * QR

    if compute_strain:
        DU[ 3] =                                         ALP2 * P * QR * A5
        DU[ 4] = -ALP1 * 3.0 * X * S / R5              - ALP2 * Y * P * QRX
        DU[ 5] =  ALP1 * 3.0 * X * T / R5              - ALP2 * D * P * QRX
        DU[ 6] =                                         ALP2 * 3.0 * X / R5 * VY
        DU[ 7] =  ALP1 * (S2D / R3 - 3.0 * Y * S / R5) + ALP2 * (3.0 * Y / R5 * VY + P * QR)
        DU[ 8] = -ALP1 * (C2D / R3 - 3.0 * Y * T / R5) + ALP2 * 3.0 * D / R5 * VY
        DU[ 9] =                                         ALP2 * 3.0 * X / R5 * VZ
        DU[10] =  ALP1 * (C2D / R3 + 3.0 * D * S / R5) + ALP2 * 3.0 * Y / R5 * VZ
        DU[11] =  ALP1 * (S2D / R3 - 3.0 * D * T / R5) + ALP2 * (3.0 * D / R5 * VZ - P * QR)
    
    for I in range(N_variable):
        U[I] = U[I] + POT2 / PI2 * DU[I]



    # TENSILE-FAULT CONTRIBUTION
    DU[ 0] = ALP1 * X / R3 - ALP2 * X * Q * QR
    DU[ 1] = ALP1 * T / R3 - ALP2 * Y * Q * QR
    DU[ 2] = ALP1 * S / R3 - ALP2 * D * Q * QR

    if compute_strain:
        DU[ 3] =  ALP1 * A3 / R3                       - ALP2 * Q * QR * A5
        DU[ 4] = -ALP1 * 3.0 * X * T / R5              + ALP2 * Y * Q * QRX
        DU[ 5] = -ALP1 * 3.0 * X * S / R5              + ALP2 * D * Q * QRX
        DU[ 6] = -ALP1 * 3.0 * XY / R5                 - ALP2 * X * QR * WY
        DU[ 7] =  ALP1 * (C2D / R3 - 3.0 * Y * T / R5) - ALP2 * (Y * WY + Q) * QR
        DU[ 8] =  ALP1 * (S2D / R3 - 3.0 * Y * S / R5) - ALP2 * D * QR * WY
        DU[ 9] =  ALP1 * 3.0 * X * D / R5              - ALP2 * X * QR * WZ
        DU[10] = -ALP1 * (S2D / R3 - 3.0 * D * T / R5) - ALP2 * Y * QR * WZ
        DU[11] =  ALP1 * (C2D / R3 + 3.0 * D * S / R5) - ALP2 * (D * WZ - Q) * QR

    for I in range(N_variable):
        U[I] = U[I] + POT3 / PI2 * DU[I]



    # INFLATE SOURCE CONTRIBUTION
    DU[ 0] = -ALP1 * X / R3
    DU[ 1] = -ALP1 * Y / R3
    DU[ 2] = -ALP1 * D / R3

    if compute_strain:
        DU[ 3] = -ALP1 * A3 / R3
        DU[ 4] =  ALP1 * 3.0 * XY / R5
        DU[ 5] =  ALP1 * 3.0 * X * D / R5
        DU[ 6] =  DU[4]
        DU[ 7] = -ALP1 * B3 / R3
        DU[ 8] =  ALP1 * 3.0 * Y * D / R5
        DU[ 9] = -DU[5]
        DU[10] = -DU[8]
        DU[11] =  ALP1 * C3 / R3
        
    for I in range(N_variable):
        U[I] = U[I] + POT4 / PI2 * DU[I]


    return U



def _UB0(X, Y, D, Z, POT1, POT2, POT3, POT4, C0, C1, compute_strain):
    """
    Displacement and strain at depth (Part-B) 
    due to buried point source in a semi-infinite medium.

    Parameters
    ----------
    X, Y, D, Z : torch.Tensor
        Station coordinates in fault system.
    POT1, POT2, POT3, POT4 : float or torch.Tensor
        Strike-, dip-, tensile- and inflate-potency.
    C0, C1
        `MediumConstants` and `PointGeometry` bundles.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 9 spatial derivatives:
        [UX, UY, UZ, UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ]
        If `False`, U is a list of 3 displacements only:
        [UX, UY, UZ]
    """

    # Initialization
    N_variable = 12 if compute_strain else 3
    U = [torch.zeros_like(X) for _ in range(N_variable)]
    DU = [None] * N_variable

    ALP3, SD, SDSD, SDCD = C0.ALP3, C0.SD, C0.SDSD, C0.SDCD
    P, Q, XY, X2, Y2 = C1.P, C1.Q, C1.XY, C1.X2, C1.Y2
    R, R2, R3, QR = C1.R, C1.R2, C1.R3, C1.QR
    
    C = D + Z
    RD = R + D
    D12 = 1.0 / (R * RD**2)
    D32 = D12 * (2.0 * R + D) / R2
    D33 = D12 * (3.0 * R + D) / (R2 * RD)

    FI1 = Y * (D12 - X2 * D33)
    FI2 = X * (D12 - Y2 * D33)
    FI3 = X / R3 - FI2
    FI4 = -XY * D32
    FI5 = 1.0 / (R * RD) - X2 * D32


    if compute_strain:
        D2, R5, QRX, A3, A5, B3, C3 = C1.D2, C1.R5, C1.QRX, C1.A3, C1.A5, C1.B3, C1.C3 
        UY, VY, WY, UZ, VZ, WZ = C1.UY, C1.VY, C1.WY, C1.UZ, C1.VZ, C1.WZ
        D53 = D12 * (8.0 * R2 + 9.0 * R * D + 3.0 * D2) / (R2**2 * RD)
        D54 = D12 * (5.0 * R2 + 4.0 * R * D + D2) / R3 * D12
        FJ1 = -3.0 * XY * (D33 - X2 * D54)
        FJ2 = 1.0 / R3 - 3.0 * D12 + 3.0 * X2 * Y2 * D54
        FJ3 = A3 / R3 - FJ2
        FJ4 = -3.0 * XY / R5 - FJ1
        FK1 = -Y * (D32 - X2 * D53)
        FK2 = -X * (D32 - Y2 * D53)
        FK3 = -3.0 * X * D / R5 - FK2



    # STRIKE-SLIP CONTRIBUTION
    DU[ 0] = -X2 * QR    - ALP3 * FI1 * SD
    DU[ 1] = -XY * QR    - ALP3 * FI2 * SD
    DU[ 2] = -C * X * QR - ALP3 * FI4 * SD

    if compute_strain:
        DU[ 3] = -X * QR * (1.0 + A5)         - ALP3 * FJ1 * SD
        DU[ 4] = -Y * QR * A5                 - ALP3 * FJ2 * SD
        DU[ 5] = -C * QR * A5                 - ALP3 * FK1 * SD
        DU[ 6] = -3.0 * X2 / R5 * UY          - ALP3 * FJ2 * SD
        DU[ 7] = -3.0 * XY / R5 * UY - X * QR - ALP3 * FJ4 * SD
        DU[ 8] = -3.0 * C * X / R5 * UY       - ALP3 * FK2 * SD
        DU[ 9] = -3.0 * X2 / R5 * UZ          + ALP3 * FK1 * SD
        DU[10] = -3.0 * XY / R5 * UZ          + ALP3 * FK2 * SD
        DU[11] =  3.0 * X / R5 * (-C * UZ + ALP3 * Y * SD)

    for I in range(N_variable):
        U[I] = U[I] + POT1 / PI2 * DU[I]


    # DIP-SLIP CONTRIBUTION
    DU[ 0] = -X * P * QR + ALP3 * FI3 * SDCD
    DU[ 1] = -Y * P * QR + ALP3 * FI1 * SDCD
    DU[ 2] = -C * P * QR + ALP3 * FI5 * SDCD

    if compute_strain:
        DU[ 3] = -P * QR * A5                + ALP3 * FJ3 * SDCD
        DU[ 4] =  Y * P * QRX                + ALP3 * FJ1 * SDCD
        DU[ 5] =  C * P * QRX                + ALP3 * FK3 * SDCD
        DU[ 6] = -3.0 * X / R5 * VY          + ALP3 * FJ1 * SDCD
        DU[ 7] = -3.0 * Y / R5 * VY - P * QR + ALP3 * FJ2 * SDCD
        DU[ 8] = -3.0 * C / R5 * VY          + ALP3 * FK1 * SDCD
        DU[ 9] = -3.0 * X / R5 * VZ          - ALP3 * FK3 * SDCD
        DU[10] = -3.0 * Y / R5 * VZ          - ALP3 * FK1 * SDCD
        DU[11] = -3.0 * C / R5 * VZ          + ALP3 * A3 / R3 * SDCD

    for I in range(N_variable):
        U[I] = U[I] + POT2 / PI2 * DU[I]


    # TENSILE-FAULT CONTRIBUTION
    DU[ 0] = X * Q * QR - ALP3 * FI3 * SDSD
    DU[ 1] = Y * Q * QR - ALP3 * FI1 * SDSD
    DU[ 2] = C * Q * QR - ALP3 * FI5 * SDSD

    if compute_strain:
        DU[ 3] =  Q * QR * A5       - ALP3 * FJ3 * SDSD
        DU[ 4] = -Y * Q * QRX       - ALP3 * FJ1 * SDSD
        DU[ 5] = -C * Q * QRX       - ALP3 * FK3 * SDSD
        DU[ 6] =  X * QR * WY       - ALP3 * FJ1 * SDSD
        DU[ 7] =  QR * (Y * WY + Q) - ALP3 * FJ2 * SDSD
        DU[ 8] =  C * QR * WY       - ALP3 * FK1 * SDSD
        DU[ 9] =  X * QR * WZ       + ALP3 * FK3 * SDSD
        DU[10] =  Y * QR * WZ       + ALP3 * FK1 * SDSD
        DU[11] =  C * QR * WZ       - ALP3 * A3 / R3 * SDSD

    for I in range(N_variable):
        U[I] = U[I] + POT3 / PI2 * DU[I]


    # INFLATE SOURCE CONTRIBUTION
    DU[ 0] = ALP3 * X / R3
    DU[ 1] = ALP3 * Y / R3
    DU[ 2] = ALP3 * D / R3

    if compute_strain:
        DU[ 3] =  ALP3 * A3 / R3
        DU[ 4] = -ALP3 * 3.0 * XY / R5
        DU[ 5] = -ALP3 * 3.0 * X * D / R5
        DU[ 6] =  DU[4]
        DU[ 7] =  ALP3 * B3 / R3
        DU[ 8] = -ALP3 * 3.0 * Y * D / R5
        DU[ 9] = -DU[5]
        DU[10] = -DU[8]
        DU[11] = -ALP3 * C3 / R3

    for I in range(N_variable):
        U[I] = U[I] + POT4 / PI2 * DU[I]


    return U



def _UC0(X, Y, D, Z, POT1, POT2, POT3, POT4, C0, C1, compute_strain):
    """
    Displacement and strain at depth (Part-C) 
    due to buried point source in a semi-infinite medium.

    Parameters
    ----------
    X, Y, D, Z : torch.Tensor
        Station coordinates in fault system.
    POT1, POT2, POT3, POT4 : float or torch.Tensor
        Strike-, dip-, tensile- and inflate-potency.
    C0, C1
        `MediumConstants` and `PointGeometry` bundles.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 9 spatial derivatives:
        [UX, UY, UZ, UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ]
        If `False`, U is a list of 3 displacements only:
        [UX, UY, UZ]
    """

    # Initialization
    N_variable = 12 if compute_strain else 3
    U = [torch.zeros_like(X) for _ in range(N_variable)]
    DU = [None] * N_variable


    ALP4, ALP5, SD, CD, SDSD, SDCD, S2D, C2D = C0.ALP4, C0.ALP5, C0.SD, C0.CD, C0.SDSD, C0.SDCD, C0.S2D, C0.C2D
    P, Q, S, T = C1.P, C1.Q, C1.S, C1.T
    R2, R3, R5, R7, QR, QRX, A3, A5, C3 = C1.R2, C1.R3, C1.R5, C1.R7, C1.QR, C1.QRX, C1.A3, C1.A5, C1.C3 

    C = D + Z
    QR5 = 5.0 * Q / R2


    if compute_strain:
        XY, X2, Y2, D2 = C1.XY, C1.X2, C1.Y2, C1.D2
        Q2 = Q**2
        A7 = 1.0 - 7.0 * X2 / R2
        B5 = 1.0 - 5.0 * Y2 / R2
        B7 = 1.0 - 7.0 * Y2 / R2
        C5 = 1.0 - 5.0 * D2 / R2
        C7 = 1.0 - 7.0 * D2 / R2
        D7 = 2.0 - 7.0 * Q2 / R2
        QR7 = 7.0 * Q / R2
        DR5 = 5.0 * D / R2


    # STRIKE-SLIP CONTRIBUTION
    DU[ 0] = -ALP4 * A3 / R3 * CD + ALP5 * C * QR * A5
    DU[ 1] = 3.0 * X / R5 * ( ALP4 * Y * CD + ALP5 * C * (SD - Y * QR5))
    DU[ 2] = 3.0 * X / R5 * (-ALP4 * Y * SD + ALP5 * C * (CD + D * QR5))

    if compute_strain:
        DU[ 3] = ALP4 * 3.0 * X / R5 * (2.0 + A5) * CD - ALP5 * C * QRX * (2.0 + A7)
        DU[ 4] = 3.0 / R5 * ( ALP4 * Y * A5 * CD + ALP5 * C * (A5 * SD - Y * QR5 * A7))
        DU[ 5] = 3.0 / R5 * (-ALP4 * Y * A5 * SD + ALP5 * C * (A5 * CD + D * QR5 * A7))
        DU[ 6] = DU[4]
        DU[ 7] = 3.0 * X / R5 * ( ALP4 * B5 * CD - ALP5 * 5.0 * C / R2 * (2.0 * Y * SD + Q * B7))
        DU[ 8] = 3.0 * X / R5 * (-ALP4 * B5 * SD + ALP5 * 5.0 * C / R2 * (D * B7 * SD - Y * C7 * CD))
        DU[ 9] = 3.0 / R5      * (-ALP4 * D * A5 * CD + ALP5 * C * (A5 * CD + D * QR5 * A7))
        DU[10] = 15.0 * X / R7 * ( ALP4 * Y * D * CD  + ALP5 * C * (D * B7 * SD - Y * C7 * CD))
        DU[11] = 15.0 * X / R7 * (-ALP4 * Y * D * SD  + ALP5 * C * (2.0* D * CD - Q * C7))

    for I in range(N_variable):
        U[I] = U[I] + POT1 / PI2 * DU[I]


    # DIP-SLIP CONTRIBUTION
    DU[ 0] =  ALP4 * 3.0 * X * T / R5              - ALP5 * C * P * QRX
    DU[ 1] = -ALP4 / R3 * (C2D - 3.0 * Y * T / R2) + ALP5 * 3.0 * C / R5 * (S - Y * P * QR5)
    DU[ 2] = -ALP4 * A3 / R3 * SDCD                + ALP5 * 3.0 * C / R5 * (T + D * P * QR5)

    if compute_strain:
        DU[ 3] = ALP4 * 3.0 * T / R5 * A5                        - ALP5 * 5.0 * C * P * QR / R2 * A7
        DU[ 4] = 3.0 * X / R5 * (ALP4 * (C2D - 5.0 * Y * T / R2) - ALP5 * 5.0 * C / R2 * (S - Y * P * QR7))
        DU[ 5] = 3.0 * X / R5 * (ALP4 * (2.0 + A5) * SDCD        - ALP5 * 5.0 * C / R2 * (T + D * P * QR7))
        DU[ 6] = DU[4]
        DU[ 7] = 3.0 / R5 *     ( ALP4 * (2.0 * Y * C2D + T * B5)      + ALP5 * C * (S2D - 10.0 * Y * S / R2 - P * QR5 * B7))
        DU[ 8] = 3.0 / R5 *     ( ALP4 * Y * A5 * SDCD                 - ALP5 * C * ((3.0 + A5) * C2D + Y * P * DR5 * QR7))
        DU[ 9] = 3.0 * X / R5 * (-ALP4 * (S2D - T * DR5)               - ALP5 * 5.0 * C / R2 * (T + D * P * QR7))
        DU[10] = 3.0 / R5 *     (-ALP4 * (D * B5 * C2D + Y * C5 * S2D) - ALP5 * C * ((3.0 + A5) * C2D + Y * P * DR5 * QR7))
        DU[11] = 3.0 / R5 *     (-ALP4 * D * A5 * SDCD                 - ALP5 * C * (S2D - 10.0 * D * T / R2 + P * QR5 * C7))

    for I in range(N_variable):
        U[I] = U[I] + POT2 / PI2 * DU[I]


    # TENSILE-FAULT CONTRIBUTION
    DU[ 0] = 3.0 * X / R5 * (-ALP4 * S + ALP5 * (C * Q * QR5 - Z))
    DU[ 1] =  ALP4 / R3 * (S2D - 3.0 * Y * S / R2) + ALP5 * 3.0 / R5 * (C * (T - Y + Y * Q * QR5) - Y * Z)
    DU[ 2] = -ALP4 / R3 * (1.0 - A3 * SDSD)        - ALP5 * 3.0 / R5 * (C * (S - D + D * Q * QR5) - D * Z)

    if compute_strain:
        DU[ 3] = -ALP4 * 3.0 * S / R5 * A5 + ALP5 * (C * QR * QR5 * A7 - 3.0 * Z / R5 * A5)
        DU[ 4] = 3.0 * X / R5 * (-ALP4 * (S2D - 5.0 * Y * S / R2)     - ALP5 * 5.0 / R2 * (C * (T - Y + Y * Q * QR7) - Y * Z))
        DU[ 5] = 3.0 * X / R5 * ( ALP4 * (1.0 - (2.0 + A5) * SDSD)    + ALP5 * 5.0 / R2 * (C * (S - D + D * Q * QR7) - D * Z))
        DU[ 6] = DU[4]
        DU[ 7] = 3.0 / R5 *     (-ALP4 * (2.0 * Y * S2D + S * B5)     - ALP5 * (C * (2.0 * SDSD + 10.0 * Y * (T - Y) / R2 - Q * QR5 * B7) + Z * B5))
        DU[ 8] = 3.0 / R5 *     ( ALP4 * Y * (1.0 - A5 * SDSD)        + ALP5 * (C * (3.0 + A5) * S2D - Y * DR5 * (C * D7 + Z)))
        DU[ 9] = 3.0 * X / R5 * (-ALP4 * (C2D+ S * DR5)               + ALP5 * (5.0 * C / R2 * (S - D + D * Q *QR7) - 1.0 - Z * DR5))
        DU[10] = 3.0 / R5 *     ( ALP4 * (D * B5 * S2D - Y* C5 * C2D) + ALP5 * (C * ((3.0 + A5) * S2D - Y * DR5 * D7) - Y * (1.0 + Z * DR5)))
        DU[11] = 3.0 / R5 *     (-ALP4 * D * (1.0 - A5 * SDSD)        - ALP5 * (C * (C2D + 10.0 * D * (S - D) / R2 - Q * QR5 * C7) + Z * (1.0 + C5)))

    for I in range(N_variable):
        U[I] = U[I] + POT3 / PI2 * DU[I]


    # INFLATE SOURCE CONTRIBUTION
    DU[ 0] = ALP4 * 3.0 * X * D / R5
    DU[ 1] = ALP4 * 3.0 * Y * D / R5
    DU[ 2] = ALP4 * C3 / R3

    if compute_strain:
        DU[ 3] =  ALP4 * 3.0 * D / R5 * A5
        DU[ 4] = -ALP4 * 15.0 * XY * D / R7
        DU[ 5] = -ALP4 * 3.0 * X / R5 * C5
        DU[ 6] = DU[4]
        DU[ 7] =  ALP4 * 3.0 * D / R5 * B5
        DU[ 8] = -ALP4 * 3.0 * Y / R5 * C5
        DU[ 9] = DU[5]
        DU[10] = DU[8]
        DU[11] =  ALP4 * 3.0 * D / R5 * (2.0 + C5)
    
    for I in range(N_variable):
        U[I] = U[I] + POT4 / PI2 * DU[I]


    return U






def _UA(XI, ET, Q, DISL1, DISL2, DISL3, C0, C2, compute_strain):
    """
    Displacement and strain at depth (Part-A) 
    due to buried finite fault in a semi-infinite medium.

    Parameters
    ----------
    XI, ET, Q : torch.Tensor
        Station coordinates in fault system.
    DISL1, DISL2, DISL3 : float or torch.Tensor
        Strike-, dip-, tensile-dislocations.
    C0, C2
        `MediumConstants` and `FaultGeometry` bundles.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 9 spatial derivatives:
        [UX, UY, UZ, UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ]
        If `False`, U is a list of 3 displacements only:
        [UX, UY, UZ]
    """

    # Initialization
    N_variable = 12 if compute_strain else 3
    U = [torch.zeros_like(XI) for _ in range(N_variable)]
    DU = [None] * N_variable

    ALP1, ALP2 = C0.ALP1, C0.ALP2
    R, TT, ALX, ALE, X11, Y11 = C2.R, C2.TT, C2.ALX, C2.ALE, C2.X11, C2.Y11
    QX = Q * X11
    QY = Q * Y11


    if compute_strain:
        SD, CD = C0.SD, C0.CD
        XI2, Q2, R3, Y, D, Y32 = C2.XI2, C2.Q2, C2.R3, C2.Y, C2.D, C2.Y32
        EY, EZ, FY, FZ, GY, GZ, HY, HZ = C2.EY, C2.EZ, C2.FY, C2.FZ, C2.GY, C2.GZ, C2.HY, C2.HZ
        XY = XI * Y11


    # STRIKE-SLIP CONTRIBUTION
    DU[ 0] = TT / 2.0   + ALP2 * XI * QY
    DU[ 1] =              ALP2 * Q / R
    DU[ 2] = ALP1 * ALE - ALP2 * Q * QY

    if compute_strain:
        DU[ 3] = -ALP1 * QY                 - ALP2 * XI2 * Q * Y32
        DU[ 4] =                            - ALP2 * XI * Q / R3
        DU[ 5] =  ALP1 * XY                 + ALP2 * XI * Q2 * Y32
        DU[ 6] =  ALP1 * XY * SD            + ALP2 * XI * FY + D / 2.0 * X11
        DU[ 7] =                              ALP2 * EY
        DU[ 8] =  ALP1 * (CD / R + QY * SD) - ALP2 * Q * FY
        DU[ 9] =  ALP1 * XY * CD            + ALP2 * XI * FZ + Y / 2.0 * X11
        DU[10] =                              ALP2 * EZ
        DU[11] = -ALP1 * (SD / R - QY * CD) - ALP2 * Q * FZ

    for I in range(N_variable):
        U[I] = U[I] + DISL1 / PI2 * DU[I]
    

    # DIP-SLIP CONTRIBUTION
    DU[ 0] =              ALP2 * Q / R
    DU[ 1] = TT / 2.0   + ALP2 * ET * QX
    DU[ 2] = ALP1 * ALX - ALP2 * Q * QX

    if compute_strain:
        DU[ 3] =                                 - ALP2 * XI * Q / R3
        DU[ 4] =  -QY / 2.0                      - ALP2 * ET * Q / R3
        DU[ 5] =  ALP1 / R                       + ALP2 * Q2 / R3
        DU[ 6] =                                   ALP2 * EY
        DU[ 7] =  ALP1 * D * X11 + XY / 2.0 * SD + ALP2 * ET * GY
        DU[ 8] =  ALP1 * Y * X11                 - ALP2 * Q * GY
        DU[ 9] =                                   ALP2 * EZ
        DU[10] =  ALP1 * Y * X11 + XY / 2.0 * CD + ALP2 * ET * GZ
        DU[11] = -ALP1 * D * X11                 - ALP2 * Q * GZ

    for I in range(N_variable):
        U[I] = U[I] + DISL2 / PI2 * DU[I]

    
    # TENSILE-FAULT CONTRIBUTION
    DU[ 0] = -ALP1 * ALE - ALP2 * Q * QY
    DU[ 1] = -ALP1 * ALX - ALP2 * Q * QX
    DU[ 2] =  TT / 2.0   - ALP2 * (ET * QX + XI * QY)

    if compute_strain:
        DU[ 3] = -ALP1 * XY                  + ALP2 * XI * Q2 * Y32
        DU[ 4] = -ALP1 / R                   + ALP2 * Q2 / R3
        DU[ 5] = -ALP1 * QY                  - ALP2 * Q * Q2 * Y32
        DU[ 6] = -ALP1 * (CD / R + QY * SD)  - ALP2 * Q * FY
        DU[ 7] = -ALP1 * Y * X11             - ALP2 * Q * GY
        DU[ 8] =  ALP1 * (D * X11 + XY * SD) + ALP2 * Q * HY
        DU[ 9] =  ALP1 * (SD / R - QY * CD)  - ALP2 * Q * FZ
        DU[10] =  ALP1 * D * X11             - ALP2 * Q * GZ
        DU[11] =  ALP1 * (Y * X11 + XY * CD) + ALP2 * Q * HZ

    for I in range(N_variable):
        U[I] = U[I] + DISL3 / PI2 * DU[I]


    return U



def _ub_dip_terms(XI, ET, Q, R, RD, RET, XI2, Q2, SD, CD, D11=None):
    """AI3, AI4 and (given D11 = 1/(R*RD), else None) AK1, AK3, AJ3, AJ6 of `_UB`.

    The terms of `_UB` that Okada writes with 1/cos(dip), in the form of
    `_regular_terms`: valid for every dip, vertical included.  AI4 differs from
    Okada's by a term that does not depend on ET (see the comment above
    `_n_terms`); AI3, AK1, AK3, AJ3 and AJ6 are the same functions (for
    sin(dip) < 0 all six up to such a term).  `RD` is R + D, `RET` is R + ET,
    0 where KET == 1.
    """
    ret_nonzero = RET > 0.0
    REG = _regular_terms(XI, ET, Q, R, RET, ret_nonzero, XI2 + Q2, SD, CD)
    sg, s_, E_ = REG.sigma, REG.sp, REG.ETp
    one_s, K_, RE_s, W, V, iRE = REG.one_s, REG.K, REG.RE_s, REG.W, REG.V, REG.iRE
    LAM, GAM = _lam_gam(REG, RD)
    AI3 = sg * (GAM - REG.DLE / one_s)
    AI4 = sg * _a1_like(REG, XI, RD, Q, -1)
    if D11 is None:
        return AI3, AI4, None, None, None, None

    D11r = torch.where(REG.reg, D11, torch.zeros_like(D11))
    QWV = Q * W * iRE + V                 # (Q*W + V*(R+ET')) / (R+ET')
    AK1 = XI * D11r * (K_ + s_ * W * iRE)
    AK3 = -D11r * QWV
    AJ3 = XI * D11r / RD * ((RE_s + s_ * E_) / one_s - K_ * W - s_ * V
                            - s_ * W**2 * iRE)
    AJ6 = D11r / RD * ((Q * R - CD * (Q2 + E_ * RE_s)) / one_s + W * QWV
                       + s_ * (2.0 * Q * V - W * (RE_s + E_) + CD * (W**2 + V**2)))
    # Mirror parity: AK1, AJ3 even; AK3, AJ6 odd.
    return AI3, AI4, AK1, sg * AK3, AJ3, sg * AJ6


def _UB(XI, ET, Q, DISL1, DISL2, DISL3, C0, C2, compute_strain):
    """
    Displacement and strain at depth (Part-B) 
    due to buried finite fault in a semi-infinite medium.

    Parameters
    ----------
    XI, ET, Q : torch.Tensor
        Station coordinates in fault system.
    DISL1, DISL2, DISL3 : float or torch.Tensor
        Strike-, dip-, tensile-dislocations.
    C0, C2
        `MediumConstants` and `FaultGeometry` bundles.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 9 spatial derivatives:
        [UX, UY, UZ, UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ]
        If `False`, U is a list of 3 displacements only:
        [UX, UY, UZ]
    """

    # Initialization
    N_variable = 12 if compute_strain else 3
    U = [torch.zeros_like(XI) for _ in range(N_variable)]
    DU = [None] * N_variable

    ALP3, SD, CD, SDSD, SDCD = C0.ALP3, C0.SD, C0.CD, C0.SDSD, C0.SDCD
    XI2, Q2, R, Y, D, TT = C2.XI2, C2.Q2, C2.R, C2.Y, C2.D, C2.TT
    X11, Y11, RET = C2.X11, C2.Y11, C2.RET
        
    RD = R + D

    SD = _as_tensor_like(SD, R)
    CD = _as_tensor_like(CD, R)

    # One formula for every dip; see `_ub_dip_terms`.
    D11 = 1.0 / (R * RD) if compute_strain else None
    AI3, AI4, AK1, AK3, AJ3, AJ6 = _ub_dip_terms(XI, ET, Q, R, RD, RET, XI2, Q2,
                                                 SD, CD, D11)

    AI1 = -XI / RD * CD - AI4 * SD
    AI2 = torch.log(RD) + AI3 * SD
    QX = Q * X11
    QY = Q * Y11


    if compute_strain:
        R3, Y32 = C2.R3, C2.Y32
        EY, EZ, FY, FZ, GY, GZ, HY, HZ = C2.EY, C2.EZ, C2.FY, C2.FZ, C2.GY, C2.GZ, C2.HY, C2.HZ

        AJ2 = XI * Y / RD * D11
        AJ5 = -(D + Y**2 / RD) * D11

        XY = XI * Y11
        AK2 = 1.0 / R + AK3 * SD
        AK4 = XY * CD - AK1 * SD
        AJ1 = AJ5 * CD - AJ6 * SD
        AJ4 = -XY - AJ2 * CD + AJ3 * SD



    # STRIKE-SLIP CONTRIBUTION
    DU[ 0] = -XI * QY - TT - ALP3 * AI1 * SD
    DU[ 1] = -Q / R        + ALP3 * Y / RD * SD
    DU[ 2] =  Q * QY       - ALP3 * AI2 * SD

    if compute_strain:
        DU[ 3] =  XI2 * Q * Y32     - ALP3 * AJ1 * SD
        DU[ 4] =  XI * Q / R3       - ALP3 * AJ2 * SD
        DU[ 5] = -XI * Q2 * Y32     - ALP3 * AJ3 * SD
        DU[ 6] = -XI * FY - D * X11 + ALP3 * (XY + AJ4) * SD
        DU[ 7] = -EY                + ALP3 * (1.0 / R + AJ5) * SD
        DU[ 8] =  Q * FY            - ALP3 * (QY - AJ6) * SD
        DU[ 9] = -XI * FZ - Y * X11 + ALP3 * AK1 * SD
        DU[10] = -EZ                + ALP3 * Y * D11 * SD
        DU[11] =  Q*FZ              + ALP3 * AK2 * SD

    for I in range(N_variable):
        U[I] = U[I] + DISL1 / PI2 * DU[I]


    # DIP-SLIP CONTRIBUTION
    DU[ 0] = -Q / R        + ALP3 * AI3 * SDCD
    DU[ 1] = -ET * QX - TT - ALP3 * XI / RD * SDCD
    DU[ 2] =  Q * QX       + ALP3 * AI4 * SDCD

    if compute_strain:
        DU[ 3] =  XI * Q / R3       + ALP3 * AJ4 * SDCD
        DU[ 4] =  ET * Q / R3 + QY  + ALP3 * AJ5 * SDCD
        DU[ 5] = -Q2 / R3           + ALP3 * AJ6 * SDCD
        DU[ 6] = -EY                + ALP3 * AJ1 * SDCD
        DU[ 7] = -ET * GY - XY * SD + ALP3 * AJ2 * SDCD
        DU[ 8] =  Q*GY              + ALP3 * AJ3 * SDCD
        DU[ 9] = -EZ                - ALP3 * AK3 * SDCD
        DU[10] = -ET * GZ - XY * CD - ALP3 * XI * D11 * SDCD
        DU[11] =  Q * GZ            - ALP3 * AK4 * SDCD

    for I in range(N_variable):
        U[I] = U[I] + DISL2 / PI2 * DU[I]


    # TENSILE-FAULT CONTRIBUTION
    DU[ 0] = Q * QY                 - ALP3 * AI3 * SDSD
    DU[ 1] = Q * QX                 + ALP3 * XI / RD * SDSD
    DU[ 2] = ET * QX + XI * QY - TT - ALP3 * AI4 * SDSD

    if compute_strain:
        DU[ 3] = -XI * Q2 * Y32 - ALP3 * AJ4 * SDSD
        DU[ 4] = -Q2 / R3       - ALP3 * AJ5 * SDSD
        DU[ 5] =  Q * Q2 * Y32  - ALP3 * AJ6 * SDSD
        DU[ 6] =  Q * FY        - ALP3 * AJ1 * SDSD
        DU[ 7] =  Q * GY        - ALP3 * AJ2 * SDSD
        DU[ 8] = -Q * HY        - ALP3 * AJ3 * SDSD
        DU[ 9] =  Q * FZ        + ALP3 * AK3 * SDSD
        DU[10] =  Q * GZ        + ALP3 * XI * D11 * SDSD
        DU[11] = -Q * HZ        + ALP3 * AK4 * SDSD

    for I in range(N_variable):
        U[I] = U[I] + DISL3 / PI2 * DU[I]


    return U



def _UC(XI, ET, Q, Z, DISL1, DISL2, DISL3, C0, C2, compute_strain):
    """
    Displacement and strain at depth (Part-C) 
    due to buried finite fault in a semi-infinite medium.

    Parameters
    ----------
    XI, ET, Q, Z : torch.Tensor
        Station coordinates in fault system.
    DISL1, DISL2, DISL3 : float or torch.Tensor
        Strike-, dip-, tensile-dislocations.
    C0, C2
        `MediumConstants` and `FaultGeometry` bundles.
    compute_strain : bool
        Option to calculate the spatial derivative of the displacement.
        New in the PyTorch implementation.

    Returns
    -------
    U : list of torch.Tensor
        If `compute_strain` is `True`, 
        U is a list of 3 displacements and 9 spatial derivatives:
        [UX, UY, UZ, UXX, UYX, UZX, UXY, UYY, UZY, UXZ, UYZ, UZZ]
        If `False`, U is a list of 3 displacements only:
        [UX, UY, UZ]
    """

    # Initialization
    N_variable = 12 if compute_strain else 3
    U = [torch.zeros_like(XI) for _ in range(N_variable)]
    DU = [None] * N_variable

    ALP4, ALP5, SD, CD  = C0.ALP4, C0.ALP5, C0.SD, C0.CD, 
    XI2, Q2, R, R3, Y, D = C2.XI2, C2.Q2, C2.R, C2.R3, C2.Y, C2.D
    X11, Y11, X32, Y32 = C2.X11, C2.Y11, C2.X32, C2.Y32

    C = D + Z 
    H = Q * CD - Z
    Z32 = SD / R3 - H * Y32
    XY = XI * Y11
    QY = Q * Y11


    if compute_strain:
        SDSD, CDCD, SDCD = C0.SDSD, C0.CDCD, C0.SDCD
        ET2, R2, R5 = C2.ET2, C2.R2, C2.R5
        X53 = (8.0 * R2 + 9.0 * R * XI + 3.0 * XI2) * X11**3 / R2
        Y53 = (8.0 * R2 + 9.0 * R * ET + 3.0 * ET2) * Y11**3 / R2
        Z53 = 3.0 * SD / R5 - H * Y53
        Y0 = Y11 - XI2 * Y32
        Z0 = Z32 - XI2 * Z53
        PPY = CD / R3 + Q * Y32 * SD
        PPZ = SD / R3 - Q * Y32 * CD
        QQ = Z * Y32 + Z32 + Z0
        QQY = 3.0 * C * D / R5 - QQ * SD
        QQZ = 3.0 * C * Y / R5 - QQ * CD + Q * Y32
        QR = 3.0 * Q / R5
        CDR = (C + D) / R3
        YY0 = Y / R3 - Y0 * CD



    # STRIKE-SLIP CONTRIBUTION
    DU[ 0] = ALP4 * XY * CD                  - ALP5 * XI * Q * Z32
    DU[ 1] = ALP4 * (CD / R + 2.0 * QY * SD) - ALP5 * C * Q / R3
    DU[ 2] = ALP4 * QY * CD                  - ALP5 * (C * ET / R3 - Z * Y11 + XI2 * Z32)

    if compute_strain:
        DU[ 3] =  ALP4 * Y0 * CD                                     - ALP5 * Q * Z0
        DU[ 4] = -ALP4 * XI * (CD / R3 + 2.0 * Q * Y32 * SD)         + ALP5 * C * XI * QR
        DU[ 5] = -ALP4 * XI * Q * Y32 * CD                           + ALP5 * XI * (3.0 * C * ET / R5 - QQ)
        DU[ 6] = -ALP4 * XI * PPY * CD                               - ALP5 * XI * QQY
        DU[ 7] =  ALP4 * 2.0 * (D / R3 - Y0 * SD) * SD - Y / R3 * CD - ALP5 * (CDR * SD - ET / R3 - C * Y * QR)
        DU[ 8] = -ALP4 * Q / R3 + YY0 * SD                           + ALP5 * (CDR * CD + C * D * QR - (Y0 * CD + Q * Z0) * SD)
        DU[ 9] =  ALP4 * XI * PPZ * CD                               - ALP5 * XI * QQZ
        DU[10] =  ALP4 * 2.0 * (Y / R3 - Y0 * CD) * SD + D / R3 * CD - ALP5 * (CDR * CD + C * D * QR)
        DU[11] =  YY0 * CD                                           - ALP5 * (CDR * SD - C * Y * QR - Y0 * SDSD + Q * Z0 * CD)

    for I in range(N_variable):
        U[I] = U[I] + DISL1 / PI2 * DU[I]


    # DIP-SLIP CONTRIBUTION
    DU[ 0] =  ALP4 * CD / R - QY * SD - ALP5 * C * Q / R3
    DU[ 1] =  ALP4 * Y * X11          - ALP5 * C * ET * Q * X32
    DU[ 2] = -D * X11 - XY * SD       - ALP5 * C * (X11 - Q2 * X32)

    if compute_strain:
        DU[ 3] = -ALP4 * XI / R3 * CD              + ALP5 * C * XI * QR + XI * Q * Y32 * SD
        DU[ 4] = -ALP4 * Y / R3                    + ALP5 * C * ET * QR
        DU[ 5] =  D / R3 - Y0 * SD                 + ALP5 * C / R3 * (1.0 - 3.0 * Q2 / R2)
        DU[ 6] = -ALP4 * ET / R3 + Y0 * SDSD       - ALP5 * (CDR * SD - C * Y * QR)
        DU[ 7] =  ALP4 * (X11 - Y**2 * X32)        - ALP5 * C * ((D + 2.0 * Q * CD) * X32 - Y * ET * Q * X53)
        DU[ 8] =   XI * PPY * SD + Y * D * X32     + ALP5 * C * ((Y + 2.0 * Q * SD) * X32 - Y * Q2 * X53)
        DU[ 9] = -Q / R3 + Y0 * SDCD               - ALP5 * (CDR * CD + C * D * QR)
        DU[10] =  ALP4 * Y * D * X32               - ALP5 * C * ((Y - 2.0 * Q * SD) * X32 + D * ET * Q * X53)
        DU[11] = -XI * PPZ * SD + X11 - D**2 * X32 - ALP5 * C * ((D - 2.0 * Q * CD) * X32 - D * Q2 * X53)

    for I in range(N_variable):
        U[I] = U[I] + DISL2 / PI2 * DU[I]


    # TENSILE-FAULT CONTRIBUTION
    DU[ 0] = -ALP4 * (SD / R + QY * CD)      - ALP5 * (Z * Y11 - Q2 * Z32)
    DU[ 1] =  ALP4 * 2.0 * XY * SD + D * X11 - ALP5 * C * (X11 - Q2 * X32)
    DU[ 2] =  ALP4 * (Y * X11 + XY * CD)     + ALP5 * Q * (C * ET * X32 + XI * Z32)

    if compute_strain:
        DU[ 3] =  ALP4 * XI / R3 * SD + XI * Q * Y32 * CD       + ALP5 * XI * (3.0 * C * ET / R5 - 2.0 * Z32 - Z0)
        DU[ 4] =  ALP4 * 2.0 * Y0 * SD - D / R3                 + ALP5 * C / R3 * (1.0 - 3.0 * Q2 / R2)
        DU[ 5] = -ALP4 * YY0                                    - ALP5 * (C * ET * QR - Q * Z0)
        DU[ 6] =  ALP4 * (Q / R3 + Y0 * SDCD)                   + ALP5 * (Z / R3 * CD + C * D * QR - Q * Z0 * SD)
        DU[ 7] = -ALP4 * 2.0 * XI * PPY * SD - Y * D * X32      + ALP5 *  C * ((Y + 2.0 * Q * SD) * X32 - Y * Q2 * X53)
        DU[ 8] = -ALP4 * (XI * PPY * CD - X11 + Y**2 * X32)     + ALP5 * (C * ((D + 2.0 * Q * CD) * X32 - Y * ET * Q * X53) + XI * QQY)
        DU[ 9] = -ET / R3 + Y0 * CDCD                           - ALP5 * (Z / R3 * SD - C * Y * QR - Y0 * SDSD + Q * Z0 * CD)
        DU[10] =  ALP4 * 2.0 * XI * PPZ * SD - X11 + D**2 * X32 - ALP5 *  C * ((D - 2.0 * Q * CD) * X32 - D * Q2 * X53)
        DU[11] =  ALP4 * (XI * PPZ * CD + Y * D * X32)          + ALP5 * (C * ((Y - 2.0 * Q * SD) * X32 + D * ET * Q * X53) + XI * QQZ)

    for I in range(N_variable):
        U[I] = U[I] + DISL3 / PI2 * DU[I]


    return U





# ---------------------------------------------------------------------------
# Precomputed quantities shared between the parts of a kernel (the FORTRAN
# COMMON blocks).  The first port made these classes whose `DCCONn` method
# filled in `self`, so one instance was overwritten in place -- eight times per
# DC3D call -- while `_UA`/`_UB`/`_UC` read from it: nothing tied a reader to
# the values it expected, and the four corners could not be evaluated together.
# Named tuples instead, one fresh bundle per call.  Field access is unchanged,
# so the `_UAn`/`_UBn`/`_UCn` functions did not move.
# ---------------------------------------------------------------------------
class MediumConstants(NamedTuple):
    """Medium constants and fault-dip constants (FORTRAN COMMON /C0/)."""
    ALP1: Tensor
    ALP2: Tensor
    ALP3: Tensor
    ALP4: Tensor
    ALP5: Tensor
    SD: Tensor
    CD: Tensor
    SDSD: Tensor
    CDCD: Tensor
    SDCD: Tensor
    S2D: Tensor
    C2D: Tensor


def medium_constants(ALPHA, DIP, is_degree):
    """Medium constants and fault-dip constants.

    `ALPHA` is (lambda+myu)/(lambda+2*myu); `DIP` is in degrees if `is_degree`.
    """
    if is_degree:
        SD = torch.sin(torch.deg2rad(DIP))
        CD = torch.cos(torch.deg2rad(DIP))
    else:
        SD = torch.sin(DIP)
        CD = torch.cos(DIP)

    # No rounding of a near-vertical dip: the rectangular formulae hold at and
    # next to cos(dip) = 0 (see `_regular_terms`), and the point-source ones
    # have no division by cos(dip).  (The original FORTRAN rounds
    # |cos(dip)| < 1e-6 to a vertical fault.)
    SDSD, CDCD, SDCD = SD**2, CD**2, SD * CD
    return MediumConstants(
        ALP1=(1.0 - ALPHA) / 2.0,
        ALP2=ALPHA / 2.0,
        ALP3=(1.0 - ALPHA) / ALPHA,
        ALP4=1.0 - ALPHA,
        ALP5=ALPHA,
        SD=SD, CD=CD,
        SDSD=SDSD, CDCD=CDCD, SDCD=SDCD,
        S2D=2.0 * SDCD,
        C2D=CDCD - SDSD,
    )


class PointGeometry(NamedTuple):
    """Station geometry for a point source (FORTRAN COMMON /C1/)."""
    P: Tensor
    Q: Tensor
    S: Tensor
    T: Tensor
    XY: Tensor
    X2: Tensor
    Y2: Tensor
    D2: Tensor
    R: Tensor
    R2: Tensor
    R3: Tensor
    R5: Tensor
    R7: Tensor
    QR: Tensor
    QRX: Tensor
    A3: Tensor
    A5: Tensor
    B3: Tensor
    C3: Tensor
    UY: Tensor
    VY: Tensor
    WY: Tensor
    UZ: Tensor
    VZ: Tensor
    WZ: Tensor


def point_geometry(X, Y, D, c0):
    """Station geometry for a point source, at fault-frame coordinates (X, Y, D).

    Coordinates negligible next to their radius are snapped to zero.
    """
    SD, CD = c0.SD, c0.CD

    scale = torch.sqrt(X**2 + Y**2 + D**2)
    X, Y, D = (_snap(v, scale) for v in (X, Y, D))

    P = Y * CD + D * SD
    Q = Y * SD - D * CD
    X2, Y2, D2 = X**2, Y**2, D**2
    R2 = X2 + Y2 + D2
    R = torch.sqrt(R2)
    S = P * SD + Q * CD
    T = P * CD - Q * SD
    QR = 3.0 * Q / R**5
    UY = SD - 5.0 * Y * Q / R2
    UZ = CD + 5.0 * D * Q / R2
    return PointGeometry(
        P=P, Q=Q, S=S, T=T,
        XY=X * Y, X2=X2, Y2=Y2, D2=D2,
        R=R, R2=R2, R3=R**3, R5=R**5, R7=R**7,
        QR=QR, QRX=5.0 * QR * X / R2,
        A3=1.0 - 3.0 * X2 / R2,
        A5=1.0 - 5.0 * X2 / R2,
        B3=1.0 - 3.0 * Y2 / R2,
        C3=1.0 - 3.0 * D2 / R2,
        UY=UY, UZ=UZ,
        VY=S - 5.0 * Y * P * Q / R2,
        VZ=T + 5.0 * D * P * Q / R2,
        WY=UY + SD, WZ=UZ + CD,
    )


class FaultGeometry(NamedTuple):
    """Station geometry for a finite source (FORTRAN COMMON /C2/)."""
    XI2: Tensor
    ET2: Tensor
    Q2: Tensor
    R: Tensor
    R2: Tensor
    R3: Tensor
    R5: Tensor
    Y: Tensor
    D: Tensor
    TT: Tensor
    ALX: Tensor
    ALE: Tensor
    X11: Tensor
    Y11: Tensor
    X32: Tensor
    Y32: Tensor
    EY: Tensor
    EZ: Tensor
    FY: Tensor
    FZ: Tensor
    GY: Tensor
    GZ: Tensor
    HY: Tensor
    HZ: Tensor
    RET: Tensor       # R + ET, 0 where KET == 1


def fault_geometry(XI, ET, Q, SD, CD, KXI, KET):
    """Station geometry for one corner of the rectangle.

    `KXI` / `KET` = 1 mark R+XI / R+ET as negligible next to R.  The caller
    snaps the coordinates and shares the flags between the corners.
    """
    XI2, ET2, Q2 = XI**2, ET**2, Q**2
    R2 = XI2 + ET2 + Q2
    R = torch.sqrt(R2)
    R3 = R**3
    Y = ET * CD + Q * SD
    D = ET * SD - Q * CD

    TT = _atan_ratio(XI * ET, Q * R)        # zero at Q == 0, as in the FORTRAN

    # Denominators are sanitised before the division; see `_safe_div`.
    RXI = torch.where(XI >= 0.0, R + XI, _safe_div(ET2 + Q2, R - XI, XI < 0.0))
    kxi_regular = KXI != 1
    ALX = torch.where(kxi_regular,
                      _safe_log(RXI, kxi_regular),
                      -_safe_log(R - XI, ~kxi_regular))
    X11 = _safe_div(1.0, R * RXI, kxi_regular)
    X32 = torch.where(kxi_regular, (R + RXI) * X11**2 / R, torch.zeros_like(R))

    RET = torch.where(ET >= 0.0, R + ET, _safe_div(XI2 + Q2, R - ET, ET < 0.0))
    ket_regular = KET != 1
    ALE = torch.where(ket_regular,
                      _safe_log(RET, ket_regular),
                      -_safe_log(R - ET, ~ket_regular))
    Y11 = _safe_div(1.0, R * RET, ket_regular)
    Y32 = torch.where(ket_regular, (R + RET) * Y11**2 / R, torch.zeros_like(R))

    return FaultGeometry(
        XI2=XI2, ET2=ET2, Q2=Q2,
        R=R, R2=R2, R3=R3, R5=R**5,
        Y=Y, D=D, TT=TT,
        ALX=ALX, ALE=ALE, X11=X11, Y11=Y11, X32=X32, Y32=Y32,
        EY=SD / R - Y * Q / R3,
        EZ=CD / R + D * Q / R3,
        FY=D / R3 + XI2 * Y32 * SD,
        FZ=Y / R3 + XI2 * Y32 * CD,
        GY=2.0 * X11 * SD - Y * Q * X32,
        GZ=2.0 * X11 * CD + D * Q * X32,
        HY=D * Q * X32 + XI * Q * Y32 * SD,
        HZ=Y * Q * X32 + XI * Q * Y32 * CD,
        RET=torch.where(ket_regular, RET, torch.zeros_like(RET)),
    )

