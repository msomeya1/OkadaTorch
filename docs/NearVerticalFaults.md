# Formulae without $1/\cos\delta$ for the rectangular fault

This note derives the expressions that `OkadaTorch` (since 0.3.0) uses in place of the terms of Okada (1985, 1992) that contain $1/\cos\delta$. They are valid for every dip, need no separate formulae for a vertical fault, and can be differentiated at $\cos\delta = 0$.

Only the subroutines for a rectangular fault, `SRECTF` (Okada 1985) and `DC3D` (Okada 1992), are concerned: the formulae for a point source (`SPOINT`, `DC3D0`) contain no $1/\cos\delta$. The note works through the surface solution of Okada (1985). The solution at depth of Okada (1992) has the same problem and is treated in the same way; its terms are collected [at the end](#the-terms-of-okada-1992).

## The problem

In the notation of Okada (1985), with $s = \sin\delta$, $c = \cos\delta$,

$$
\tilde y = \eta c + q s, \qquad \tilde d = \eta s - q c, \qquad R^2 = \xi^2 + \eta^2 + q^2, \qquad X^2 = \xi^2 + q^2 ,
$$

the solution for a rectangular fault contains eight terms with a factor $1/c$. Four are in the displacements (eq. (28) of Okada (1985), omitting the common factor $\mu/(\lambda+\mu)$ here and below),

$$
\begin{aligned}
I_4 &= \frac{1}{c}\left[\ln(R+\tilde d) - s \ln(R+\eta)\right], &
I_3 &= \frac{1}{c}\frac{\tilde y}{R+\tilde d} - \ln(R+\eta) + \frac{s}{c} I_4, \\
I_5 &= \frac{2}{c}\arctan\frac{\eta(X + qc) + X(R+X)s}{\xi(R+X)c}, &
I_1 &= -\frac{1}{c}\frac{\xi}{R+\tilde d} - \frac{s}{c} I_5 ,
\end{aligned}
$$

and four in the strains and tilts (eqs. (34) and (40)),

$$
\begin{aligned}
K_1 &= \frac{\xi}{c}\left[\frac{1}{R\,(R+\tilde d)} - \frac{s}{R\,(R+\eta)}\right], &
J_2 &= \frac{1}{c}\,\frac{\xi\,\tilde y}{R\,(R+\tilde d)^{2}} - \frac{s}{c} K_1, \\
K_3 &= \frac{1}{c}\left[\frac{q}{R\,(R+\eta)} - \frac{\tilde y}{R\,(R+\tilde d)}\right], &
J_1 &= \frac{1}{c}\left[\frac{\xi^2}{R\,(R+\tilde d)^{2}} - \frac{1}{R+\tilde d}\right] - \frac{s}{c} K_3 .
\end{aligned}
$$

The other terms of the paper ($I_2$, $J_3$, $J_4$, $K_2$) are combinations of these with $\sin\delta$ and $\cos\delta$.

All eight have the same problem near $c = 0$. Take $I_4$ and $I_3$ as examples. Near $c = 0$, $I_4$ is a difference of nearly equal numbers divided by a small one, so in floating point its relative error grows as $\epsilon/c$, where $\epsilon$ is the machine epsilon. At $c = 0$ itself the expression is $0/0$, and Okada gives a separate formula there: by the definition of the derivative, $I_4 \to -q/(R+\eta)$ as $c \to 0$, which is Okada's eq. (29). This formula does not contain $c$, so it cannot give a derivative with respect to the dip. $I_3$ repeats this one level up: its two terms in $1/c$ are $\tilde y/(R+\tilde d) \to q/(R+\eta)$ and $s\,I_4 \to -q/(R+\eta)$, which cancel to order $c$. Its relative error therefore grows as $\epsilon/c^2$.

## Notation

Throughout, $\sin\delta \ge 0$ is assumed; the other case is reduced to it in the section on negative $\sin\delta$. Define

$$
\kappa = \frac{c}{1+s} = \frac{1-s}{c}, \qquad w = q + \kappa\eta, \qquad v = \eta - \kappa q ,
$$

so that $\kappa \to c/2$ as $c \to 0$, and

$$
\tilde d = \eta - c\,w, \qquad \tilde y = q + c\,v, \qquad R + \tilde d = (R+\eta) - c\,w .
$$

These three identities are where every factor $c$ in the numerators below comes from. Let further

$$
t = -\frac{c\,w}{R+\eta} = \frac{R+\tilde d}{R+\eta} - 1, \qquad Q_1 = (R+\eta) - \kappa q, \qquad u = -\frac{\kappa\xi}{Q_1},
$$

and the four auxiliary functions, all finite at zero,

$$
\Lambda(t) = \frac{\ln(1+t)}{t}, \quad \Lambda_1(t) = \frac{\ln(1+t) - t}{t^2}, \quad
\Theta(u) = \frac{\arctan u}{u}, \quad \Theta_2(u) = \frac{\arctan u - u}{u^3},
$$

with $\Lambda(0) = 1$, $\Lambda_1(0) = -1/2$, $\Theta(0) = 1$, $\Theta_2(0) = -1/3$.

## The logarithmic terms

Split the bracket of $I_4$ as $\ln\frac{R+\tilde d}{R+\eta} + (1-s)\ln(R+\eta)$. The first part is $\ln(1+t)$ and $1 - s = c\kappa$, hence

$$
I_4 = -\frac{w}{R+\eta}\,\Lambda(t) + \kappa \ln(R+\eta) .
$$

Inserting this into $I_3$ and writing $\Lambda = 1 + t\,\Lambda_1$, the terms of order $1/c$ combine into $\left[\tilde y (R+\eta) - s\,w\,(R+\tilde d)\right]/c = (R+\eta)\,\eta/(1+s) + s\,w^2$, which gives

$$
I_3 = \frac{\eta}{(1+s)(R+\tilde d)} + \frac{s\,w^2}{(R+\tilde d)(R+\eta)} + s\left(\frac{w}{R+\eta}\right)^{2}\Lambda_1(t) - \frac{\ln(R+\eta)}{1+s} .
$$

Neither expression contains $1/c$.

## The arctangent terms

Let $\psi$ be the arctangent in $I_5$. With $T = \eta/(R+X)$, its argument is $\left[s + T(1 + cq/X)\right]/(c\,\xi/X)$, and it depends on $\eta$ only through $T$. $\psi$ can be split into a part that does not depend on $\eta$, namely its value for $\eta \to \infty$, and the rest. As $\eta \to \infty$, $T \to 1$ and $\psi$ tends to

$$
\psi_\infty = \arctan\frac{X(1+s) + qc}{\xi c},
$$

which does not depend on $\eta$. To take the difference of the two angles ($\psi - \psi_\infty$), write $m = 1 + qc/X$ and $n = c\,\xi/X$, so that $\tan\psi = (s + Tm)/n$ and $\tan\psi_\infty = (s + m)/n$. The addition theorem gives

$$
\tan(\psi - \psi_\infty) = \frac{\tan\psi - \tan\psi_\infty}{1 + \tan\psi\,\tan\psi_\infty} = \frac{-(1-T)\,m\,n}{n^2 + (s + Tm)(s + m)} .
$$

Because $\xi^2 = X^2 - q^2$, $n^2 = c^2 - (m-1)^2$, and with $s^2 + c^2 = 1$ the denominator becomes $m\left[(1+T)(1+s) - (1-T)\,qc/X\right]$. The factor $m$ cancels. Dividing the numerator and the denominator by $1+T$ and using

$$
\frac{1-T}{1+T} = \frac{R + X - \eta}{R + X + \eta} = \frac{X}{R+\eta} \qquad \left(\text{since } R^2 - \eta^2 = X^2\right)
$$

removes $X$ as well and leaves $-c\,\xi/\left[(1+s)(R+\eta) - qc\right]$. Dividing by $1+s$,

$$
\psi - \psi_\infty = \arctan\frac{-\kappa\xi}{(R+\eta) - \kappa q} = \arctan u .
$$

The denominator of the addition theorem has the sign of $Q_1$, which is why the case $Q_1 \le 0$ is treated separately below.

Hence $I_5(\xi,\eta) = \frac{2}{c}\,\psi_\infty(\xi) + \frac{2}{c}\arctan u(\xi,\eta)$. Since $u$ is of order $c$, this splits $I_5$ into a first term of order $\pi/c$ and a second term that stays finite as $c \to 0$.

The displacements are Chinnery's sum over the four corners of the fault,

$$
f(\xi,\eta)\big|\big| = f(x, p) - f(x, p - W) - f(x - L, p) + f(x - L, p - W) .
$$

Since $\psi_\infty$ depends on $\xi$ only, its contributions from the four corners sum to zero: the two corners with the same $\xi$ enter with opposite signs. What finally contributes to the displacements is therefore only

$$
I_5^{*} = \frac{2}{c}\arctan u = -\frac{2}{1+s}\,\frac{\xi}{Q_1}\,\Theta(u) ,
$$

the last form of which contains no $1/c$.

$I_1$ is treated in the same way. Write the part of it that contributes to the displacements as $I_1^{*} \equiv -\frac{1}{c}\frac{\xi}{R+\tilde d} - \frac{s}{c} I_5^{*}$, and bring it into a form without $1/c$. Inserting $\Theta = 1 + u^2\Theta_2$ into $I_5^{*}$ gives

$$
I_1^{*} = -\frac{\xi}{c}\,\frac{(1+s)\,Q_1 - 2s\,(R+\tilde d)}{(1+s)(R+\tilde d)\,Q_1} + \frac{s}{c}\,\frac{2\xi}{(1+s)\,Q_1}\,u^2\,\Theta_2(u) .
$$

In the numerator of the first term, insert $Q_1 = (R+\eta) - \kappa q$ and $R + \tilde d = (R+\eta) - c\,(q + \kappa\eta)$ and use $(1+s)\,\kappa = c$ and $1 - s = c\,\kappa$: every part then carries a factor $c$, which cancels the $1/c$ in front. In the second term $u^2/c = \kappa\,\xi^2/\left[(1+s)\,Q_1^2\right]$. The result is

$$
I_1^{*} = -\frac{\xi\left[\kappa\,(R + \eta + 2s\eta) + (2s-1)\,q\right]}{(1+s)(R+\tilde d)\,Q_1} + \frac{2s\kappa}{(1+s)^2}\left(\frac{\xi}{Q_1}\right)^{3}\Theta_2(u) .
$$

The starred quantities differ from Okada's by $\eta$-independent terms; the displacements and strains do not.

$Q_1 > 0$ whenever the station is above the fault, which always holds for a station at the surface. For $Q_1 \le 0$ the arctangent is continued by $\mp 2\pi/c$, as $\mathrm{atan2}$ would.

$I_5^{*}$ vanishes at $\xi = 0$, which is what Okada's rule (ii) below eq. (41) prescribes for $I_5$ there. A side effect is that $I_5^{*}$ is smooth at $\xi = q = 0$ ($\eta > 0$), where the argument of Okada's arctangent is $0/0$. The correction that version 0.2.2 needed for the gradient at such stations is no longer required.

## The rational terms

$K_1$, $K_3$, $J_2$ and $J_1$ contain no logarithm or arctangent. Write $R_\eta = R + \eta$ and $R_d = R + \tilde d$, put each of the expressions given [at the beginning](#the-problem) over a common denominator, and substitute $R_d = R_\eta - c\,w$ and $\tilde y = q + c\,v$. The numerator is then $c$ times a finite expression:

- $K_1$: the numerator is $R_\eta - s R_d = (1-s)\,R_\eta + s\,c\,w = c\,(\kappa R_\eta + s\,w)$.
- $K_3$: the numerator is $q R_d - \tilde y R_\eta = -c\,(q\,w + v R_\eta)$.
- $J_2$: with $K_1$ from above, the numerator is $\tilde y - s R_d\,(\kappa R_\eta + s\,w)/R_\eta$. The parts that carry $c$ from the substitution are $c\left[v + s\kappa w + s^2 w^2/R_\eta\right]$. The rest is $q - s^2 w - s\kappa R_\eta = c^2 q - s\kappa\,(s\eta + R_\eta)$, and $s\kappa = c\,s/(1+s)$.
- $J_1$: with $K_3$ from above, the numerator is $(\xi^2 - R R_d)\,R_\eta + s\,(q\,w + v R_\eta)\,R_d = R_\eta\left[\xi^2 - R R_\eta + s\,(q\,w + v R_\eta)\right] + c\,w\left[R R_\eta - s\,(q\,w + v R_\eta)\right]$. In the first bracket $\xi^2 - R R_\eta = -(q^2 + \eta R_\eta)$, from $R^2 = \xi^2 + \eta^2 + q^2$, and $s\,(q\,w + v R_\eta) = s\,(q^2 + \eta R_\eta) - s\kappa\,q R$, so the bracket is $-(1-s)(q^2 + \eta R_\eta) - s\kappa\,q R = -\kappa\left[c\,(q^2 + \eta R_\eta) + s\,q R\right]$.

Cancelling the factor $c$ gives

$$
\begin{aligned}
K_1 &= \frac{\xi\,(\kappa R_\eta + s\,w)}{R\,R_d\,R_\eta}, \qquad
K_3 = -\frac{q\,w + v\,R_\eta}{R\,R_d\,R_\eta}, \\
J_2 &= \frac{\xi}{R\,R_d^{2}}\left[v + s\kappa w + \frac{s^2 w^2}{R_\eta} + cq - \frac{s\,(s\eta + R_\eta)}{1+s}\right], \\
J_1 &= \frac{w\left[R\,R_\eta - s\,(q w + v R_\eta)\right] - \dfrac{R_\eta}{1+s}\left[c\,(q^2 + \eta R_\eta) + s\,q\,R\right]}{R\,R_d^{2}\,R_\eta}
\end{aligned}
$$

None of these contains $1/c$.

## The vertical fault

Setting $c = 0$ ($s = 1$, $\kappa = 0$, $w = q$, $v = \eta$, $R_d = R_\eta$) in the expressions above reproduces Okada's formulae for a vertical fault (eqs. (29), (35) and (41)) term by term, for example $I_4 = -q/(R+\tilde d)$ and $I_5^{*} = -\xi/(R+\tilde d)$. No separate branch is needed, and the derivatives with respect to the dip are those of the general expressions.

## Negative $\sin\delta$

For $\sin\delta < 0$ the expressions are evaluated with $\eta$ and $s$ replaced by $-\eta$ and $-s$, and the result is multiplied by $-1$ for $I_3$, $I_5$, $K_3$ and $J_2$, and by $+1$ for the others. This follows from the behaviour of Okada's terms under $(\eta, s) \to (-\eta, -s)$, which leaves $\tilde d$ and $R$ unchanged and reverses $\tilde y$; the terms change by $\eta$-independent amounts only.

## Evaluating the auxiliary functions

$\Lambda$ and $\Theta$ follow from $\Lambda = 1 + t\Lambda_1$ and $\Theta = 1 + u^2\Theta_2$. $\Lambda_1$ and $\Theta_2$ are themselves differences of nearly equal numbers for small arguments, and automatic differentiation makes this worse, so they are computed from a power series below a threshold and from the closed form above it:

$$
\Theta_2(u) = \sum_{n \ge 0} \frac{(-1)^{n+1}u^{2n}}{2n+3} \quad (|u| < 0.2), \qquad
\Lambda_1(t) = -\frac{1}{2+t} + \frac{2t}{(2+t)^3}\,S(z), \quad z = \frac{t}{2+t},
$$

with $S(z) = \sum_{n \ge 0} z^{2n}/(2n+3)$ for $|z| < 0.1$ and $S(z) = \left(\tfrac12\ln(1+t) - z\right)/z^3$ otherwise. The second expression for $\Lambda_1$ is exact; it follows from $\ln(1+t) = 2\,\mathrm{artanh}\,z$.

## The terms of Okada (1992)

The solution at depth (Okada 1992, `DC3D`) is written in the same variables $\xi$, $\eta$, $q$, $R$, $\tilde y$ and $\tilde d$, and it has the same problem. Tables 6 and 7 of Okada (1992) contain terms in $1/c$ and $1/c^2$ that are differences of nearly equal numbers, and the expressions given in parentheses below the tables for $c = 0$ do not depend on $c$. The same substitutions remove the problem.

The 1992 paper gives some names, $I_4$ and $J_3$ among them, to functions different from those of the 1985 paper. In this section its terms carry the superscript 1992, as in $I_4^{1992}$; a symbol without a superscript is that of the 1985 paper, as above.

Six terms of the 1992 paper contain $1/c$: $I_3^{1992}$ and $I_4^{1992}$ (Table 6), and $K_1^{1992}$, $K_3^{1992}$, $J_3^{1992}$ and $J_6^{1992}$ (Table 7). Three of them need nothing new: $I_3^{1992} = I_3$, $K_1^{1992} = K_1$ and $K_3^{1992} = K_3$ are the same functions as in the 1985 paper, and the expressions above are used. The other terms of the tables ($I_1^{1992}$, $I_2^{1992}$, $J_1^{1992}$, $J_4^{1992}$, $K_2^{1992}$, $K_4^{1992}$) are combinations of these with $\sin\delta$ and $\cos\delta$ and need no change. That leaves three.

**$I_4^{1992}$** is not the logarithmic term that the 1985 paper calls $I_4$ but an arctangent term (Table 6),

$$
I_4^{1992} = \frac{s}{c}\,\frac{\xi}{R+\tilde d} + \frac{2}{c^2}\,\psi = \frac{s}{c}\,\frac{\xi}{R+\tilde d} + \frac{1}{c}\,I_5 ,
$$

with the same $\psi$ as in $I_5$. It is treated as $I_1$ was. Replacing $I_5$ by $I_5^{*}$ drops $2\psi_\infty/c^2$, a function of $\xi$ alone, which cancels in Chinnery's sum. In the remainder the numerator is now $s\,(1+s)\,Q_1 - 2\,(R+\tilde d)$, and with $s^2 + s - 2 = -c\,\kappa\,(s+2)$ every part of it carries a factor $c$. The result is

$$
I_4^{1992*} = \frac{\xi\left[(2-s)\,q + 2\kappa\eta - \kappa\,(s+2)(R+\eta)\right]}{(1+s)(R+\tilde d)\,Q_1} - \frac{2\kappa}{(1+s)^2}\left(\frac{\xi}{Q_1}\right)^{3}\Theta_2(u) .
$$

**$J_3^{1992}$ and $J_6^{1992}$** are built on $K_1$, $K_3$ and two terms without $1/c$ (Table 7):

$$
\begin{aligned}
J_3^{1992} &= \frac{1}{c}\left[K_1 - s\,J_2^{1992}\right], &
J_2^{1992} &= \frac{\xi\,\tilde y}{R\,R_d^{2}}, \\
J_6^{1992} &= \frac{1}{c}\left[K_3 - s\,J_5^{1992}\right], &
J_5^{1992} &= -\frac{\tilde d\,R_d + \tilde y^2}{R\,R_d^{2}} .
\end{aligned}
$$

They are treated as the [rational terms](#the-rational-terms) were, with $K_1$ and $K_3$ from there:

- $J_3^{1992}$: the numerator is $R_d\,(\kappa R_\eta + s\,w)/R_\eta - s\,\tilde y$. The parts that carry $c$ from the substitution are $-c\left[\kappa w + s\,v + s\,w^2/R_\eta\right]$. The rest is $\kappa R_\eta + s\,w - s\,q = \kappa\,(R_\eta + s\eta)$, and $\kappa = c/(1+s)$.
- $J_6^{1992}$: the numerator is $-(q\,w + v R_\eta)\,R_d + s\,R_\eta\,(\tilde d\,R_d + \tilde y^2)$. Substituting also $\tilde d = \eta - c\,w$ gives $\tilde d\,R_d + \tilde y^2 = (q^2 + \eta R_\eta) + c\left[2 q v - w\,(R_\eta + \eta) + c\,(w^2 + v^2)\right]$, so the numerator is $R_\eta\left[s\,(q^2 + \eta R_\eta) - (q\,w + v R_\eta)\right] + c\,w\,(q\,w + v R_\eta) + c\,s\,R_\eta\left[2 q v - w\,(R_\eta + \eta) + c\,(w^2 + v^2)\right]$. Its first bracket is, as for $J_1$, $-(1-s)(q^2 + \eta R_\eta) + \kappa\,q R = \kappa\left[q R - c\,(q^2 + \eta R_\eta)\right]$.

Cancelling the factor $c$ gives

$$
\begin{aligned}
J_3^{1992} &= \frac{\xi}{R\,R_d^{2}}\left[\frac{R_\eta + s\eta}{1+s} - \kappa w - s\,v - \frac{s\,w^2}{R_\eta}\right], \\
J_6^{1992} &= \frac{\dfrac{R_\eta}{1+s}\left[q R - c\,(q^2 + \eta R_\eta)\right] + w\,(q w + v R_\eta) + s\,R_\eta\left[2 q v - w\,(R_\eta + \eta) + c\,(w^2 + v^2)\right]}{R\,R_d^{2}\,R_\eta} ,
\end{aligned}
$$

which are the same functions as in the paper.

The remarks made for the 1985 terms carry over:

- At $c = 0$ the three expressions reduce to those in parentheses below Tables 6 and 7, for example $I_4^{1992*} = \xi q/\left[2(R+\tilde d)^2\right]$.
- For $\sin\delta < 0$ the rule of the section on negative $\sin\delta$ applies, with the factor $-1$ for $I_4^{1992}$ and $J_6^{1992}$ and $+1$ for $J_3^{1992}$.
- In `DC3D` these terms occur only in the part of the solution that is evaluated for the image source. The station is then above the fault, as it is at the surface, so $Q_1 > 0$.

## Verification

- The expressions were compared with Okada's (eqs. (28), (34) and (40) of the 1985 paper; Tables 6 and 7 of the 1992 paper) in 50-digit arithmetic at several thousand random stations and dips, including dips within $10^{-12}$ degrees of vertical: the eleven unchanged terms agree, the three starred terms agree after differencing over $\eta$, and at $c = 0$ all agree with the formulae for a vertical fault.
- The library is tested against reference output of the original FORTRAN programs (tolerance $10^{-9}$), and, for $|\cos\delta|$ from $10^{-12}$ to $10^{-1}$, against a 100-digit evaluation of Okada's surface solution (displacements, strains and their derivatives with respect to the dip) and of the six terms of the 1992 solution (`tests/test_near_vertical_reference.py`).
