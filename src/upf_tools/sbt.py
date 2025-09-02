"""Spherical bessel transform."""

import numpy as np
import numpy.typing as npt
from scipy.integrate import simpson
from scipy.special import erf, spherical_jn


def sbt(
    r: np.ndarray,
    f: np.ndarray,
    q: npt.ArrayLike,
    l: int,
    has_r2: bool = False,
    has_4pi: bool = False,
    integrator=simpson,
) -> float:
    """Perform a spherical Bessel transform.

    The spherical Bessel transform is defined as

    .. math::

        g(q) = 4\pi \int_0^\infty r^2 f(r) j_l(qr) dr

    where :math:`j_l` is the spherical Bessel function of order :math:`l`.

    Args:
        r (np.ndarray): The radial grid points.
        f (np.ndarray): The function values at the radial grid points.
        q (np.ndarray): The momentum grid point(s) where the transform is evaluated.
        l (int): The order of the spherical Bessel function.
        has_r2 (bool): If True, the input function f(r) is assumed to already include the r^2 factor.
        has_4pi (bool): If True, the input function f(q) is assumed to already include the 4π factor.
        integrator (callable): The integration method to use (default is `scipy.integrate.simpson`).
            Must accept `y`, `x`, and `axis` keyword arguments.

    Returns:
        np.ndarray: The transformed function values at the momentum grid points.
    """
    r = np.atleast_1d(r)
    f = np.atleast_1d(f)
    q = np.atleast_1d(q)
    assert r.ndim == 1, "r must be a 1D array"
    assert f.ndim == 1, "f must be a 1D array"
    assert r.shape == f.shape, "r and f must have the same shape"
    assert q.ndim == 1, "q must be a scalar or 1D array"
    assert l >= 0, "l must be non-negative"
    integrand = f * spherical_jn(l, q[:, np.newaxis] * r[np.newaxis, :])
    if not has_r2:
        integrand *= r**2
    g = integrator(y=integrand, x=r, axis=-1)
    if not has_4pi:
        g *= 4 * np.pi
    return g


def isbt(q: np.ndarray, g: np.ndarray, r: npt.ArrayLike, l: int, integrator=simpson) -> float:
    r"""Perform an inverse spherical Bessel transform.

    The inverse spherical Bessel transform is defined as
    .. math::

        f(r) = \frac{4\pi}{(2\pi)^3} \int_0^\infty q^2 g(q) j_l(qr) dq
    where :math:`j_l` is the spherical Bessel function of order :math:`l`.

    Args:
        q (np.ndarray): The momentum grid points.
        g (np.ndarray): The function values at the momentum grid points.
        r (np.ndarray): The radial grid points where the transform is evaluated.
        l (int): The order of the spherical Bessel function.
        integrator (callable): The integration method to use (default is `scipy.integrate.simpson`).
            Must accept `y`, `x`, and `axis` keyword arguments.

    Returns:
        np.ndarray: The transformed function values at the radial grid points.
    """
    q = np.atleast_1d(q)
    g = np.atleast_1d(g)
    r = np.atleast_1d(r)
    assert q.ndim == 1, "q must be a 1D array"
    assert g.ndim == 1, "g must be a 1D array"
    assert q.shape == g.shape, "q and g must have the same shape"
    assert r.ndim == 1, "r must be a scalar or 1D array"
    assert l >= 0, "l must be non-negative"
    integrand = q**2 * g * spherical_jn(l, q[np.newaxis, :] * r[:, np.newaxis])
    f = 4 * np.pi / (2 * np.pi) ** 3 * integrator(y=integrand, x=q, axis=-1)
    return f


def sbt_vloc(
    r: np.ndarray,
    f: np.ndarray,
    q: npt.ArrayLike,
    z: float,
    correction: str = "erf",
    integrator=simpson,
) -> float:
    """Perform a spherical Bessel transform for a local potential."""
    r = np.atleast_1d(r)
    f = np.atleast_1d(f)
    q = np.atleast_1d(q)
    assert r.ndim == 1, "r must be a 1D array"
    assert f.ndim == 1, "f must be a 1D array"
    assert r.shape == f.shape, "r and f must have the same shape"
    assert q.ndim == 1, "q must be a scalar or 1D array"
    assert correction in ("coulomb", "erf"), "correction must be 'coulomb' or 'erf'"
    qr = q[:, np.newaxis] * r[np.newaxis, :]

    if correction == "coulomb":
        cf = -z  # -z / r
        cg = -z  # -z / q^2
    elif correction == "erf":
        cf = -z * erf(r)  # -z erf(r) / r)
        cg = -z * np.exp(-(q**2) / 4)  # -z exp(-q^2/4) / q^2
    else:
        raise ValueError("correction must be 'coulomb' or 'erf'")

    integrand = r * (r * f - cf) * spherical_jn(0, qr)
    integral = integrator(y=integrand, x=r, axis=-1)

    g = 4 * np.pi * (integral + cg / q**2)
    return g


def isbt_vloc(
    q: np.ndarray,
    g: np.ndarray,
    r: npt.ArrayLike,
    z: float,
    correction: str = "erf",
    integrator=simpson,
) -> float:
    """Perform an inverse spherical Bessel transform for a local potential."""
    r = np.atleast_1d(r)
    assert q.ndim == 1, "q must be a 1D array"
    assert g.ndim == 1, "g must be a 1D array"
    assert q.shape == g.shape, "q and g must have the same shape"
    assert r.ndim == 1, "r must be a scalar or 1D array"
    assert correction in ("coulomb", "erf"), "correction must be 'coulomb' or 'erf'"
    qr = q[np.newaxis, :] * r[:, np.newaxis]

    if correction == "coulomb":
        cf = -z / r
        cg = -z
    elif correction == "erf":
        cf = -z * erf(r) / r
        cg = -z * np.exp(-(q**2) / 4)
    else:
        raise ValueError("correction must be 'coulomb' or 'erf'")

    integrand = (q**2 * g - cg) * spherical_jn(0, qr)
    integral = integrator(y=integrand, x=q, axis=-1)
    f = 4 * np.pi / (2 * np.pi) ** 3 * (integral + cf)
    return f


def abinit_corrected_trapezoid(y, x=None, dx=1.0, axis=-1):
    """Corrected trapezoidal rule as used in Abinit.

    Args:
        y (npt.ArrayLike): Integrand values.
        x (npt.ArrayLike, optional): Integration domain. Defaults to None.
        dx (float, optional): Uniform spacing of integrand domain. Defaults to 1.0.
        axis (int, optional): Axis along which to integrate. Defaults to -1.

    Returns:
        np.ndarray: Integral of y along axis.
    """
    if x is not None:
        dx = x[1] - x[0]
        assert np.allclose(np.diff(x), dx)
    w = np.ones(y.shape[axis])
    n = y.shape[axis]
    if n >= 10:
        w[0] = w[-1] = 23.75 / 72
        w[1] = w[-2] = 95.10 / 72
        w[2] = w[-3] = 55.20 / 72
        w[3] = w[-4] = 79.30 / 72
        w[4] = w[-5] = 70.65 / 72
    elif n >= 8:
        w[0] = w[-1] = 17 / 48
        w[1] = w[-2] = 59 / 48
        w[2] = w[-3] = 43 / 48
        w[3] = w[-4] = 49 / 48
    elif n == 7:
        w[0] = w[-1] = 17 / 48
        w[1] = w[-2] = 59 / 48
        w[2] = w[-3] = 43 / 48
        w[3] = 50 / 48
    elif n == 6:
        w[0] = w[-1] = 17 / 48
        w[1] = w[-2] = 59 / 48
        w[2] = w[-3] = 44 / 48
    elif n == 5:
        w[0] = w[-1] = 1 / 3
        w[1] = w[-2] = 4 / 3
        w[2] = 1 / 3
    elif n == 4:
        w[0] = w[-1] = 3 / 8
        w[1] = w[-2] = 9 / 8
    elif n == 3:
        w[0] = w[-1] = 1 / 3
        w[1] = 8 / 3
    elif n == 2:
        w[:] = 1 / 2
    else:
        w[:] = 1
    return np.sum(y * w * dx, axis=axis)


def fancy_simpson(y, x=None, dx=1.0, axis=-1):
    """Simpson's rule integration with special handling for non-uniform grids and tuning for functions which decay to zero at the right-hand boundary.

    Args:
        y (npt.ArrayLike): Integrand values.
        x (npt.ArrayLike, optional): Integration domain. Defaults to None.
        dx (float, optional): Uniform spacing of integrand domain. Defaults to 1.0.
        axis (int, optional): Axis along which to integrate. Defaults to -1.

    Returns:
        np.ndarray: Integral of y along axis.
    """
    if x is not None:
        if np.isclose(x[1] - x[0], x[2] - x[1]):
            dx = x[1] - x[0]
        else:
            return _fancy_simpson_nonuniform(y, x, axis=axis)

    w = np.ones(y.shape[axis])
    n = y.shape[axis] - 1  # Number of intervals

    if n % 2 == 0:
        w[0] = 1 / 3 * dx
        w[1:-2:2] = 4 / 3 * dx
        w[2:-2:2] = 2 / 3 * dx
        w[-2] = 5 / 6 * dx
        w[-1] = 1 / 2 * dx
    else:
        w[0] = 1 / 3 * dx
        w[1:-1:2] = 4 / 3 * dx
        w[2:-1:2] = 2 / 3 * dx
        w[-1] = 1 / 3 * dx
    return np.sum(y * w, axis=axis)


def _fancy_simpson_nonuniform(y, x, axis=-1):
    n = y.shape[axis] - 1  # Number of intervals
    w = np.zeros(y.shape[axis])
    if n % 2 == 0:
        istop = n - 1
    else:
        istop = n - 2
    for i in range(0, istop, 2):
        dx0 = x[i + 1] - x[i]
        dx1 = x[i + 2] - x[i + 1]
        prefac = (dx0 + dx1) / 6
        w[i] += prefac * (2 - dx1 / dx0)
        w[i + 1] += prefac * (dx0 + dx1) ** 2 / (dx0 * dx1)
        w[i + 2] += prefac * (2 - dx0 / dx1)

    if n % 2 != 0:
        dxn = x[-1] - x[-2]
        dxnm1 = x[-2] - x[-3]
        w[-1] += (2 * dxn**2 + 3 * dxn * dxnm1) / (6 * (dxnm1 + dxn))
        w[-2] += (dxn**2 + 3 * dxn * dxnm1) / (6 * dxnm1)
        w[-3] -= dxn**3 / (6 * dxnm1 * (dxnm1 + dxn))
    return np.sum(y * w, axis=axis)
