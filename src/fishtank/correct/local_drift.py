"""Drift between imaging rounds that changes over the FOV and with depth (e.g. a gel that swells).

Two images of the same spots are matched block by block with a normalized cross-correlation, a smooth 3D shift field
(a cubic polynomial in z, y and x) is fitted to the block shifts, and the moving image is resampled along it.
"""

import itertools

import numba as nb
import numpy as np
import pandas as pd
import scipy.fft as sfft

# Powers of (z, y, x) in the shift field: every term up to a total degree of 3
_POWERS = np.array([p for p in itertools.product(range(4), repeat=3) if sum(p) <= 3])


def bin_yx(img: np.ndarray, factor: int = 2) -> np.ndarray:
    """Mean over ``factor`` x ``factor`` pixels in y and x, float32."""
    z, y, x = img.shape
    y, x = y // factor, x // factor
    out = np.empty((z, y, x), np.float32)
    for i in range(z):
        out[i] = img[i, : y * factor, : x * factor].reshape(y, factor, x, factor).mean(axis=(1, 3))
    return out


def _starts(n, size):
    """Starts of blocks of ``size`` that cover ``n``; the last one overlaps its neighbour if they do not fit."""
    size = min(size, n)
    s = list(range(0, n - size + 1, size))
    return s if s[-1] + size == n else [*s, n - size]


def _box_sums(a, shape):
    """Sum of ``a`` over every window of ``shape``."""
    for axis, n in enumerate(shape):
        c = np.cumsum(a, axis=axis, dtype=np.float64)
        first = np.take(c, [n - 1], axis=axis)
        lead = np.take(c, np.arange(n, c.shape[axis]), axis=axis) - np.take(c, np.arange(c.shape[axis] - n), axis=axis)
        a = np.concatenate([first, lead], axis=axis)
    return a


def _ncc(search, template):
    """Normalized cross-correlation of ``template`` at every position inside ``search``."""
    t = template - template.mean()
    fft_shape = [sfft.next_fast_len(n, real=True) for n in search.shape]
    cc = sfft.irfftn(sfft.rfftn(search, fft_shape) * np.conj(sfft.rfftn(t, fft_shape)), fft_shape)
    cc = cc[tuple(slice(s - n + 1) for s, n in zip(search.shape, t.shape, strict=True))]
    var = _box_sums(search.astype(np.float64) ** 2, t.shape) - _box_sums(search, t.shape) ** 2 / t.size
    return cc / np.sqrt(np.maximum(var, 1e-6) * max(float((t.astype(np.float64) ** 2).sum()), 1e-6))


def block_shifts(
    ref: np.ndarray, mov: np.ndarray, block: tuple = (16, 384, 384), max_shift: tuple = (12, 20, 20), factor: int = 2
) -> pd.DataFrame:
    """Shift of every block of ``ref`` in ``mov``, both (Z, Y, X) and already binned by ``factor`` in y and x.

    Parameters
    ----------
    ref
        Reference image, background subtracted, from :func:`bin_yx`.
    mov
        Image to register, processed the same way.
    block
        Block size (z, y, x) in slices and unbinned pixels.
    max_shift
        Largest shift searched, in the same units.
    factor
        The binning of the images.

    Returns
    -------
    shifts
        One row per block: its centre ``z, y, x``, its shift ``dz, dy, dx`` (what is at p in ``ref`` is at p + d in
        ``mov``), and ``weight``, how far the correlation peak stands above the best one elsewhere (0 when the peak is
        at the edge of the search, or below 0.05).
    """
    scale = np.array([1, factor, factor])
    size = np.minimum(np.array(block) // scale, ref.shape)
    margin = np.array(max_shift) // scale
    pad = np.pad(mov, [(m, m) for m in margin])
    rows = []
    for start in itertools.product(*(_starts(n, s) for n, s in zip(ref.shape, size, strict=True))):
        template = ref[tuple(slice(a, a + s) for a, s in zip(start, size, strict=True))]
        search = pad[tuple(slice(a, a + s + 2 * m) for a, s, m in zip(start, size, margin, strict=True))]
        cc = _ncc(search, template)
        peak = np.unravel_index(cc.argmax(), cc.shape)
        top, weight, offset = cc[peak], 0.0, np.zeros(3)
        if all(0 < p < n - 1 for p, n in zip(peak, cc.shape, strict=True)):
            for axis in range(3):  # sub-voxel position: the top of a parabola through the peak and its neighbours
                lo, hi = (cc[tuple(p + d * (i == axis) for i, p in enumerate(peak))] for d in (-1, 1))
                offset[axis] = 0.5 * (lo - hi) / min(lo - 2 * top + hi, -1e-9)
            cc[tuple(slice(max(p - r, 0), p + r + 1) for p, r in zip(peak, (2, 2, 2), strict=True))] = -1
            weight = float(top - cc.max())
        centre = (np.array(start) + (size - 1) / 2) * scale + (scale - 1) / 2
        rows.append([*centre, *((np.array(peak) - margin + offset) * scale), weight if weight > 0.05 else 0.0])
    return pd.DataFrame(rows, columns=["z", "y", "x", "dz", "dy", "dx", "weight"])


def _terms(z, n):
    """Powers 0-3 of the coordinate ``z`` of an axis of ``n``, scaled to -1..1."""
    return np.power.outer(2 * np.asarray(z, float) / max(n - 1, 1) - 1, np.arange(4))


def fit_shift_field(shifts: pd.DataFrame, shape: tuple, min_blocks: int = 10, iters: int = 20) -> dict | None:
    """Smooth shift field through the block shifts, or None with fewer than ``min_blocks`` clear blocks.

    A cubic polynomial per component, by least squares with weights that fall to zero for blocks far off it. A small
    penalty on every term but the constant keeps the field flat where few blocks support a slope.
    """
    s = shifts[shifts.weight > 0]
    if len(s) < min_blocks:
        return None
    d = s[["dz", "dy", "dx"]].values
    basis = [_terms(s[a], n)[:, _POWERS[:, i]] for i, (a, n) in enumerate(zip("zyx", shape, strict=True))]
    A = basis[0] * basis[1] * basis[2]
    penalty = np.diag((_POWERS.sum(axis=1) > 0) * 0.1)
    w = s.weight.values / s.weight.max()
    centre = np.median(d, axis=0)
    robust = np.ones(len(s))
    for _ in range(iters):
        Aw = A * (w * robust)[:, None]
        coef = np.linalg.solve(Aw.T @ A + penalty + 1e-9 * np.eye(len(penalty)), Aw.T @ (d - centre))
        resid = np.linalg.norm(d - centre - A @ coef, axis=1)
        robust = np.clip(1 - (resid / (4.7 * (1.4826 * np.median(resid) + 0.05))) ** 2, 0, None) ** 2
    coef[0] += centre  # the first term is the constant
    used = robust > 0
    return {
        "coef": coef,
        "shape": tuple(shape),
        # outside the blocks the polynomial can run away: it stays within the shifts that were seen
        "low": d[used].min(axis=0),
        "high": d[used].max(axis=0),
        "blocks": int(used.sum()),
        "residual": float(np.median(resid[used])),
    }


def shift_field(field: dict, z: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Shifts (points, 3) of the field at the points (z, y, x)."""
    A = np.prod(
        [_terms(v, n)[:, _POWERS[:, i]] for i, (v, n) in enumerate(zip((z, y, x), field["shape"], strict=True))], axis=0
    )
    return np.clip(A @ field["coef"], field["low"], field["high"])


@nb.njit(nogil=True, cache=True)
def _resample_plane(img, z, dz, dy, dx, out):
    Z, Y, X = img.shape
    for y in range(Y):
        for x in range(X):
            pz, py, px = z + dz[y, x], y + dy[y, x], x + dx[y, x]
            z0, y0, x0 = int(np.floor(pz)), int(np.floor(py)), int(np.floor(px))
            if z0 < -1 or y0 < -1 or x0 < -1 or z0 >= Z or y0 >= Y or x0 >= X:
                out[y, x] = 0
                continue
            fz, fy, fx = pz - z0, py - y0, px - x0
            value = 0.0
            for k in range(2):
                for j in range(2):
                    for i in range(2):
                        a, b, c = z0 + k, y0 + j, x0 + i
                        if 0 <= a < Z and 0 <= b < Y and 0 <= c < X:
                            weight = (fz if k else 1 - fz) * (fy if j else 1 - fy) * (fx if i else 1 - fx)
                            value += weight * img[a, b, c]
            out[y, x] = value


def apply_shift_field(img: np.ndarray, field: dict) -> np.ndarray:
    """``img`` resampled into the reference frame (linear interpolation, zeros outside), in its own dtype."""
    out = np.empty_like(img)
    plane = np.empty(img.shape[1:], np.float32)
    tz, ty, tx = (_terms(np.arange(n), n) for n in img.shape)
    for z in range(img.shape[0]):
        shift = np.zeros((3, *img.shape[1:]), np.float32)
        for c in range(3):
            at_z = np.zeros((4, 4))
            np.add.at(at_z, (_POWERS[:, 1], _POWERS[:, 2]), field["coef"][:, c] * tz[z][_POWERS[:, 0]])
            shift[c] = np.clip(ty @ at_z @ tx.T, field["low"][c], field["high"][c])
        _resample_plane(img, z, *shift, plane)
        out[z] = np.rint(plane) if np.issubdtype(img.dtype, np.integer) else plane
    return out
