"""Generate ``near_vertical_reference.npz``: Okada's original inclined-fault
formulae evaluated with mpmath (100 digits) next to a vertical fault.

OkadaTorch computes the A/B/C (1985) and AI/AJ/AK (1992) terms in a form that
does not divide by cos(dip).  This file is an independent reference for it: the
original forms, which divide by cos(dip) up to cos**3 and lose all precision
near a vertical fault in floating point, are exact enough at 100 digits.  The
dip derivative is a central difference with a step of 1e-20 degrees (cos(dip)
is at least 6e-17 here, so the step stays far below it; a step of 1e-35
degrees broke down at exactly 90 degrees).

mpmath is needed only to regenerate the file, not to run the tests
(``tests/test_near_vertical_reference.py``):

    python tests/golden/generate_near_vertical_reference.py

Inputs are float64 numbers, converted to mpmath exactly (``mp.mpf(float)``).
For each dip the cosine is an exact float64 value and the sine its exact
complement +-sqrt(1 - cos**2) (the original forms amplify an inconsistent pair
by 1/cos**2); the stored SD is that sine rounded to float64.

Keys (N rows of SRECTF cases, M rows of term cases; all float64):

    srectf_args   (N, 11)  ALP, X, Y, DEP, AL, AW, SD, CD, DISL1, DISL2, DISL3,
                           the arguments of SRECTF (surface station, buried fault)
    srectf_out    (N, 9)   SRECTF(..., compute_strain=True):
                           U1, U2, U3, U11, U12, U21, U22, U31, U32
    srectf_ddip   (N, 9)   d/d(dip) of srectf_out, dip in radians
                           (dip = atan2(SD, CD), station and fault fixed)
    terms_args    (M, 6)   XI, ET1, ET2, Q, SD, CD: one XI corner and both ET
                           corners of a fault, as `_UB` sees them
    terms_out     (M, 2, 6)  AI3, AI4, AK1, AK3, AJ3, AJ6 of Okada (1992) at
                           (XI, ET1, Q) and (XI, ET2, Q)
    terms_ddip    (M, 2, 6)  d/d(dip) of terms_out at fixed XI, ET, Q
    terms_dET     (M, 6)   terms_out[:, 0] - terms_out[:, 1], from the 100-digit
                           values (AI4 per corner is of order 1/cos**2)
    terms_ddip_dET (M, 6)  terms_ddip[:, 0] - terms_ddip[:, 1], likewise

The cases cover |cos(dip)| = 6.1e-17 (cos of the float64 pi/2) and 1e-12 to 1e-1,
cos(dip) of both signs, and sin(dip) of both signs (dip near 90 and near -90 or
270 degrees).  Faults are buried (upper edge at least 0.5 below the surface).
"""
import os
import random

import mpmath as mp
import numpy as np

mp.mp.dps = 100
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "near_vertical_reference.npz")

COS_DIP = [6.123233995736766e-17, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
PER_DIP = 6               # stations / faults per (cos, sign of cos, sign of sin)
STEP = mp.mpf(10)**-20 * mp.pi / 180


def srectg(ALP, XI, ET, Q, SD, CD, D1, D2, D3):
    """Okada (1985) SRECTG, inclined fault, strain included (no singular guards:
    the cases avoid XI = 0, Q = 0 and R + ET = 0)."""
    XI2, ET2, Q2 = XI**2, ET**2, Q**2
    R = mp.sqrt(XI2 + ET2 + Q2)
    D = ET*SD - Q*CD
    Y = ET*CD + Q*SD
    RET, RXI, RD = R + ET, R + XI, R + D
    TT = mp.atan(XI*ET/(Q*R))
    RE = 1/RET
    DLE = mp.log(RET)
    RRX = 1/(R*RXI)
    RRE = RE/R
    X = mp.sqrt(XI2 + Q2)
    TD = SD/CD
    A5 = ALP*2/CD*mp.atan((ET*(X + Q*CD) + X*(R + X)*SD)/(XI*(R + X)*CD))
    A4 = ALP/CD*(mp.log(RD) - SD*DLE)
    A3 = ALP*(Y/RD/CD - DLE) + TD*A4
    A1 = -ALP/CD*XI/RD - TD*A5
    A2 = -ALP*DLE - A3
    RRD = 1/(R*RD)
    AXI = (2*R + XI)*RRX**2/R
    AET = (2*R + ET)*RRE**2/R
    R3 = R**3
    C1 = ALP/CD*XI*(RRD - SD*RRE)
    C3 = ALP/CD*(Q*RRE - Y*RRD)
    B1 = ALP/CD*(XI2*RRD - 1)/RD - TD*C3
    B2 = ALP/CD*XI*Y*RRD/RD - TD*C1
    B3 = -ALP*XI*RRE - B2
    B4 = -ALP*(CD/R + Q*SD*RRE) - B1
    C2 = ALP*(-SD/R + Q*CD*RRE) - C3
    U1 = U2 = U3 = U11 = U12 = U21 = U22 = U31 = U32 = mp.mpf(0)
    UN = D1/(2*mp.pi)
    REQ = RRE*Q
    U1 -= UN*(REQ*XI + TT + A1*SD)
    U2 -= UN*(REQ*Y + Q*CD*RE + A2*SD)
    U3 -= UN*(REQ*D + Q*SD*RE + A4*SD)
    U11 += UN*(XI2*Q*AET - B1*SD)
    U12 += UN*(XI2*XI*(D/(ET2 + Q2)/R3 - AET*SD) - B2*SD)
    U21 += UN*(XI*Q/R3*CD + (XI*Q2*AET - B2)*SD)
    U22 += UN*(Y*Q/R3*CD + (Q*SD*(Q2*AET - 2*RRE) - (XI2 + ET2)/R3*CD - B4)*SD)
    U31 += UN*(-XI*Q2*AET*CD + (XI*Q/R3 - C1)*SD)
    U32 += UN*(D*Q/R3*CD + (XI2*Q*AET*CD - SD/R + Y*Q/R3 - C2)*SD)
    UN = D2/(2*mp.pi)
    SDCD = SD*CD
    U1 -= UN*(Q/R - A3*SDCD)
    U2 -= UN*(Y*Q*RRX + CD*TT - A1*SDCD)
    U3 -= UN*(D*Q*RRX + SD*TT - A5*SDCD)
    U11 += UN*(XI*Q/R3 + B3*SDCD)
    U12 += UN*(Y*Q/R3 - SD/R + B1*SDCD)
    U21 += UN*(Y*Q/R3 + Q*CD*RRE + B1*SDCD)
    U22 += UN*(Y**2*Q*AXI - (2*Y*RRX + XI*CD*RRE)*SD + B2*SDCD)
    U31 += UN*(D*Q/R3 + Q*SD*RRE + C3*SDCD)
    U32 += UN*(Y*D*Q*AXI - (2*D*RRX + XI*SD*RRE)*SD + C1*SDCD)
    UN = D3/(2*mp.pi)
    SDSD = SD**2
    U1 += UN*(Q2*RRE - A3*SDSD)
    U2 += UN*(-D*Q*RRX - SD*(XI*Q*RRE - TT) - A1*SDSD)
    U3 += UN*(Y*Q*RRX + CD*(XI*Q*RRE - TT) - A5*SDSD)
    U11 -= UN*(XI*Q2*AET + B3*SDSD)
    U12 -= UN*(-D*Q/R3 - XI2*Q*AET*SD + B1*SDSD)
    U21 -= UN*(Q2*(CD/R3 + Q*AET*SD) + B1*SDSD)
    U22 -= UN*((Y*CD - D*SD)*Q2*AXI - 2*Q*SD*CD*RRX - (XI*Q2*AET - B2)*SDSD)
    U31 -= UN*(Q2*(SD/R3 - Q*AET*CD) + C3*SDSD)
    U32 -= UN*((Y*SD + D*CD)*Q2*AXI + XI*Q2*AET*SD*CD - (2*Q*RRX - C1)*SDSD)
    return [U1, U2, U3, U11, U12, U21, U22, U31, U32]


def srectf(ALP, X, Y, DEP, AL, AW, SD, CD, D1, D2, D3):
    """Okada (1985) SRECTF: the four corners of SRECTG."""
    P = Y*CD + DEP*SD
    Q = Y*SD - DEP*CD
    U = [mp.mpf(0)]*9
    for K in (1, 2):
        ET = P if K == 1 else P - AW
        for J in (1, 2):
            XI = X if J == 1 else X - AL
            sign = 1 if J + K != 3 else -1
            U = [u + sign*du for u, du in zip(U, srectg(ALP, XI, ET, Q, SD, CD, D1, D2, D3))]
    return U


def ub_terms(XI, ET, Q, SD, CD):
    """AI3, AI4, AK1, AK3, AJ3, AJ6 of Okada (1992) UB, inclined fault."""
    R = mp.sqrt(XI**2 + ET**2 + Q**2)
    X = mp.sqrt(XI**2 + Q**2)
    Y = ET*CD + Q*SD
    D = ET*SD - Q*CD
    RD = R + D
    ALE = mp.log(R + ET)
    Y11 = 1/(R*(R + ET))
    D11 = 1/(R*RD)
    AI4 = (XI/RD*SD*CD + 2*mp.atan((ET*(X + Q*CD) + X*(R + X)*SD)/(XI*(R + X)*CD)))/CD**2
    AI3 = (Y*CD/RD - ALE + SD*mp.log(RD))/CD**2
    AK1 = XI*(D11 - Y11*SD)/CD
    AK3 = (Q*Y11 - Y*D11)/CD
    AJ2 = XI*Y/RD*D11
    AJ5 = -(D + Y**2/RD)*D11
    AJ3 = (AK1 - AJ2*SD)/CD
    AJ6 = (AK3 - AJ5*SD)/CD
    return [AI3, AI4, AK1, AK3, AJ3, AJ6]


def ddip(f, dip):
    """Central difference in the dip (radians) of a list-valued f(SD, CD)."""
    hi = f(mp.sin(dip + STEP), mp.cos(dip + STEP))
    lo = f(mp.sin(dip - STEP), mp.cos(dip - STEP))
    return [(a - b)/(2*STEP) for a, b in zip(hi, lo)]


def main():
    rng = random.Random(20261228)
    u = rng.uniform
    sa, so, sd_ = [], [], []
    ta, to, td, tde, tdde = [], [], [], [], []
    for c in COS_DIP:
        for c_sign in (1, -1):
            for s_sign in (1, -1):
                cd = mp.mpf(c_sign*c)                      # exact float64 value
                sd = s_sign*mp.sqrt(1 - cd**2)
                dip = mp.atan2(sd, cd)
                SD64, CD64 = float(sd), float(cd)
                for _ in range(PER_DIP):
                    alp = u(0.3, 0.7)
                    al, aw = u(1.0, 30.0), u(1.0, 30.0)
                    top = u(0.5, 20.0)                     # depth of the upper edge
                    dep = top + aw*max(SD64, 0.0)
                    x, y = u(-20.0, al + 20.0), u(-30.0, 30.0)
                    disl = [u(-2.0, 2.0) for _ in range(3)]
                    row = [alp, x, y, dep, al, aw, SD64, CD64] + disl
                    m = [mp.mpf(v) for v in row]
                    sa.append(row)
                    so.append([float(v) for v in srectf(*m[:6], sd, cd, *m[8:])])
                    sd_.append([float(v) for v in ddip(lambda s, k: srectf(*m[:6], s, k, *m[8:]), dip)])

                    # One corner pair of the same fault, as `_UB` sees it (image source).
                    X_, Y_, DEP_ = m[1] - m[4]*rng.choice([0, 1]), m[2], m[3]
                    P = Y_*cd + DEP_*sd
                    Q = Y_*sd - DEP_*cd
                    XI, ET1, ET2, Q64 = float(X_), float(P), float(P - m[5]), float(Q)
                    targs = [XI, ET1, ET2, Q64, SD64, CD64]
                    xi, e1, e2, q = (mp.mpf(v) for v in targs[:4])
                    o1, o2 = ub_terms(xi, e1, q, sd, cd), ub_terms(xi, e2, q, sd, cd)
                    ta.append(targs)
                    to.append([[float(v) for v in o1], [float(v) for v in o2]])
                    g1, g2 = (ddip(lambda s, k, e=e: ub_terms(xi, e, q, s, k), dip) for e in (e1, e2))
                    td.append([[float(v) for v in g1], [float(v) for v in g2]])
                    tde.append([float(a - b) for a, b in zip(o1, o2)])
                    tdde.append([float(a - b) for a, b in zip(g1, g2)])
    np.savez_compressed(
        OUT,
        srectf_args=np.array(sa), srectf_out=np.array(so), srectf_ddip=np.array(sd_),
        terms_args=np.array(ta), terms_out=np.array(to), terms_ddip=np.array(td),
        terms_dET=np.array(tde), terms_ddip_dET=np.array(tdde))
    print(f"wrote {OUT}: {len(sa)} SRECTF cases, {len(ta)} term cases")


if __name__ == "__main__":
    main()
