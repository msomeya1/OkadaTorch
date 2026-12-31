# Changelog

Changes in each release of `OkadaTorch`. "Remark" refers to the remarks in [README.md](README.md).

## 0.3.0

- **Nearly vertical faults**
  - The terms of the rectangular-fault solutions that contain $1/\cos(\text{dip})$ are now computed from equivalent expressions that never divide by $\cos(\text{dip})$, and one set of formulae covers every dip. Near vertical, the `float64` values and gradients are accurate, `float32` no longer breaks down (it was 2% wrong at dip = 89.9° and 200% at 89.99° for a 100 km fault), and the outputs and all their derivatives are continuous in `dip`. See Remark 4, "Differences from the original formulae" in the README and [docs/NearVerticalFaults.md](docs/NearVerticalFaults.md).
  - The surrogate gradient of 0.2.0 to 0.2.2 is gone. Within about 0.06° of vertical it limited all gradients to an accuracy of about 0.1%, and within about $6 \times 10^{-5}$ degrees of vertical (but not at 90° itself) the derivative with respect to `dip` could be wrong by several percent to tens of percent.
  - **Changed results:** $\cos(\text{dip})$ is no longer rounded to zero. For dips within $10^{-6}$ rad of vertical (but not exactly vertical) the outputs differ from 0.2.2, and from the original FORTRAN, by the order of $|\cos(\text{dip})|$ in relative terms. This applies to `OkadaWrapper`, `DC3D0` and `DC3D`; `SPOINT` and `SRECTF` take the sine and cosine of the dip as given and did not round them.
- **`OkadaWrapper`**
  - **Changed results:** a source any part of which lies above the surface now gives zero at every station with `IRET = 2`. It used to be evaluated anyway, which gave meaningless values and `NaN` at isolated stations. A fault that just reaches the surface is computed as before. The low-level functions still do not check the depth.
  - **Changed behavior:** every value of `params` must be a scalar (0-dim); otherwise a `ValueError` is raised. A non-scalar parameter used to be broadcast silently against the stations. For several sources, use `torch.func.vmap` (Remark 2).
  - **Changed behavior:** floating-point inputs must be `float32` or `float64`. `float16`, `bfloat16` and complex inputs raise a `ValueError` (in half precision the displacements were off by tens of percent, or entirely). Integer inputs are converted to the default floating dtype as before.
  - **Changed behavior:** NumPy arrays and NumPy scalars take part in the choice of the dtype. A float64 NumPy array used to be cast to the default dtype, `float32` unless changed; it now gives a `float64` result.
  - The outputs of `gradient` and `hessian` stay in the autograd graph, so a loss built from them can be back-propagated to `params[arg]`. They used to be detached.
  - `nu` may be a tensor, so it can be estimated or be a batch dimension of `torch.func.vmap`. A tensor `nu` is not range-checked; a Python number is checked as before.
  - The `float32` warning no longer mentions nearly vertical faults.
- **Performance**
  - In eager mode an evaluation is at most 4% slower than in 0.2.2 on the CPU and at most 2% slower on a GPU, and up to 10% faster with strains (`float64`, 625 and 40000 stations).
  - With `torch.compile` on a GPU, an evaluation of the displacements and their gradient is 7 to 23% faster at the surface and 15% faster at depth at 625 stations. At depth at 40000 stations it is 5% slower with strains and 30% slower without. The latter is not due to the number of operations: with 40001 stations it is 17% faster. For some station counts TorchInductor runs most of the backward pass in kernels that use only a few of the GPU's processors, in both versions, and more of the new code ends up there.
- **Documentation**
  - Remark 4 rewritten for nearly vertical faults. A new section, "Differences from the original formulae", lists where the results differ from the original FORTRAN programs. The derivation of the new expressions is in [docs/NearVerticalFaults.md](docs/NearVerticalFaults.md).
  - The version history moved from README.md to this file.
- **Added tests** against a 100-digit evaluation of Okada's formulae near vertical, and for continuity in `dip`, `float32` and Hessians near vertical. Agreement with the original FORTRAN output is unchanged within its tolerance of $10^{-9}$ (on the rows where the FORTRAN rounds the dip to vertical, the vertical dip is given).

## 0.2.2

- **Displacement fixes**
  - Displacements and strains were wrong near the along-strike extension of the upper or lower edge of a rectangular fault. For a fault that reaches the surface, this is the trace and its extension. The error was up to about 0.3 × slip. In `float64` only stations within about a centimeter of that line were affected (100 km fault), but in `float32` the zone was meters to hundreds of meters wide, and it also reached stations far along strike from a shallow buried fault. Two causes, both fixed:
    - $R + \xi$ and $R + \eta$ lose all their digits there. They are now computed as $(\eta^2 + q^2)/(R - \xi)$ for $\xi < 0$, and likewise for $\eta$.
    - Some terms diverge at each corner of the fault and cancel between corners. They were set to zero corner by corner, each with its own threshold, so one could be dropped while its partner was kept. All four corners now share one threshold.
  - With `z` given (`DC3D`), stations at the surface within about 1 mm (`float64`) or 20 m (`float32`) of the trace of a fault that reaches the surface could return `NaN` or `inf` without being reported as singular. The same two changes were made there.
- **Gradient fixes**
  - At stations in the plane of the fault (or its continuation) level with one of its ends along strike ($\xi = q = 0$), reverse-mode differentiation (`backward()`) returned `NaN`, and forward-mode differentiation, which `OkadaWrapper.gradient` uses, returned a wrong value without warning. A term linear in $\xi$ was missing from the derivative. Both modes are now correct, also for stations within rounding error of such a point.
  - Without `z` (`SRECTF`), gradients at stations exactly on the along-strike extension of a surface trace were wrong by 10% or more. Fixed.
- **Input handling**
  - Integer coordinate tensors made every input integer, so a parameter such as `depth=2.9` was silently truncated to `2`. Integer inputs are now converted to the default floating dtype. This had been wrong since 0.2.0.
  - The arctangent introduced in 0.2.1 was made robust in the same way as in `OkadaJAX` 0.2.2, where compiled code could give wrong displacements. No wrong result was observed in `OkadaTorch`.
- **`float32` accuracy**
  - As a result of the displacement fixes, `float32` is much closer to `float64` than before: for the fault in `6_OkadaWrapper_optimization.ipynb` the largest difference in the displacements fell from about 0.2% to about $3 \times 10^{-6}$. The numbers in Remark 4 were measured again.
- **Known limitations, now documented in Remark 4**
  - In `float32`, the displacements break down for nearly vertical faults (a few percent at dip = 89.9° and worse closer to 90°, for a 100 km fault). dip = 90° itself is accurate.
  - In `float32`, a station within about $2 \times 10^{-5}$ times the size of the fault from a surface trace (2 m for a 100 km fault) can be placed on the wrong side of the fault, without being reported as singular.
  - Gradients lose digits at distances of about $10^{-13}$ to $10^{-10}$ times the size of the fault from the extension of a fault edge. They are correct exactly on it and further away.
  - The Hessian with respect to the station coordinates is finite but wrong at $\xi = q = 0$. It was `NaN` before, so this is now harder to notice.
- **Performance**
  - An evaluation of the displacements and their gradient is 4 to 7% slower in eager mode (625 stations). With `torch.compile` it is 3 to 15% slower, and 35% with strains at the surface.
- **Added tests** for the fixes above. Agreement with the original FORTRAN output is unchanged within its tolerance of $10^{-9}$.
- **Python 3.10 or later is now required.** Python 3.9 has reached end of life and is no longer tested.

## 0.2.1

- **Gradient fixes**
  - Gradients were wrong at stations on the extension of a fault edge or of the fault plane, where one of the fault coordinates ($\xi$, $\eta$, $q$) is exactly zero. This happens for a whole row of grid stations when the fault corners lie on the grid. Two causes, both fixed:
    - Arctangents of the form $\arctan(a/b)$ are set to zero where $b = 0$, as in the original FORTRAN, but their derivative there is finite. It was returned as zero; it is now computed through $\arctan(u) = \mathrm{sign}(u)\,\pi/2 - \arctan(1/u)$, an idea taken from [geodef](https://github.com/ericlindsey/geodef).
    - Coordinates within rounding error of zero are snapped to exactly zero, and the snapping discarded their gradient. It now passes the gradient through.
- **Documentation**
  - Remark 4: `float32` errors for small faults far from the stations, and the known limitation of the gradients for nearly vertical faults.
  - The `float32` warning now mentions small faults.
- **Added tests** for the gradients at stations on the extension of a fault edge, and for the gradients of nearly vertical faults.

## 0.2.0

Debugging and refactoring.

- **Gradient issues** 
  - Removed `if DISLn != 0.0` (n=1,2,3). In the previous code, which closely followed the original FORTRAN implementation, gradients from the skipped terms inside these conditional branches were not computed. This meant that incorrect gradients were returned when `rake=0` or `slip=0`. In the new code, the `if DISLn != 0.0` is simply removed (adding zero terms does not affect the output while correctly computing the gradient).
  - Fixed `NaN` gradients caused by `torch.where`. When unselected branches of `torch.where(condition, a, b)` contained `inf` or similar values, `NaN` could propagate into the computed gradients. This was resolved by applying safe-guarding operations (e.g., avoiding division by zero) before passing values to `torch.where`.
  - Fixed incorrect gradients `d/d(dip)` for vertical faults (`dip = 90`). Instead of directly differentiating the special-case formula for vertical faults, we now pass a surrogate gradient derived from the inclined-fault formula evaluated at `dip ≈ 90`. This ensures that both the outputs and gradients are correct.
  - Replaced conditional statements involving differentiable parameters with `torch.where` to prevent graph breaks. This allows `torch.compile` to be fully effective and also enables batched computation over multiple faults using `vmap`.

- **Singular station treatment** 
  - At singular stations, the output is exactly zero, and
  `compute(..., return_iret=True)` reports which ones they are. Simply masking the output would leave the gradients as `NaN`, so dummy coordinates are assigned to the singular points to allow the computation to proceed, and zeros are substituted at the end.

- **New features**
  - `params["opening"]` (tensile) and `params["inflation"]` (isotropic; point source with `z` only, since only `DC3D0` has that component) are now supported in `OkadaWrapper`.
  - `torch.func.vmap` over every source parameter is supported (multiple faults can be evaluated easily).
  - Plain Python numbers are accepted for any parameter.
- **Input validation** 
  - Raises `ValueError` instead of `AssertionError`
  - Unrecognized keys are rejected rather than ignored.
  - Mixed devices are rejected.

- **Units** 
  - Tolerances are relative, so the same fault gives the same answer
  whether you work in meters or kilometers.
- **Performance**
  - `torch.compile` can now trace the whole kernel into a single graph and the kernel no longer synchronizes with the host.
- **Added tests** 


## 0.1.0

Initial release.
