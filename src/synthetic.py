"""Image pairs with a KNOWN homography, cut from one large image.

View A is an axis-aligned S x S crop of the source. View B is the quadrilateral
obtained by shifting A's window to the right by (1 - overlap) * S, optionally
rotating it about its centre, and moving each corner by a random offset in
[-rho, rho] (the generator of DeTone, Malisiewicz & Rabinovich 2016), then
warping that quadrilateral to an S x S image. Because both views are rendered
from the same source, the true homography from A to B is known exactly:

    H_AB = H_srcB @ T_A,   T_A = translation of A's crop into the source.

B is rendered with OpenCV (bilinear), not with the code under test.
"""
import cv2
import numpy as np

from homography import apply_h, dlt


def square(size):
    s = size - 1.0
    return np.array([[0, 0], [s, 0], [s, s], [0, s]], dtype=np.float64)


def make_pair(src, rng, size=240, overlap=0.7, rho=16.0, rotation_deg=0.0,
              noise_sigma=0.0, max_tries=100):
    """Return (A, B, H_AB) with A, B uint8 images of size x size.

    ``noise_sigma`` adds independent Gaussian noise (grey levels, 0-255) to
    both views after rendering.
    """
    rng = np.random.default_rng(rng)
    src = np.asarray(src)
    Hs, Ws = src.shape[:2]
    shift = (1.0 - overlap) * size
    for _ in range(max_tries):
        # place A so that B's quadrilateral (after rotation and jitter) fits;
        # rotating an S x S square grows its bounding box by S/2 (|cos|+|sin|-1)
        t = np.deg2rad(rotation_deg)
        grow = 0.5 * (size - 1) * (abs(np.cos(t)) + abs(np.sin(t)) - 1)
        margin = rho + grow + 1
        lo_x, hi_x = margin, Ws - size - shift - margin
        lo_y, hi_y = margin, Hs - size - margin
        if hi_x <= lo_x or hi_y <= lo_y:
            raise ValueError("source image too small for this size / overlap / rho")
        x0 = float(np.floor(rng.uniform(lo_x, hi_x)))
        y0 = float(np.floor(rng.uniform(lo_y, hi_y)))
        quad = square(size) + [x0 + shift, y0]
        if rotation_deg:
            c = quad.mean(0)
            t = np.deg2rad(rotation_deg)
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            quad = (quad - c) @ R.T + c
        quad = quad + rng.uniform(-rho, rho, size=(4, 2))
        if quad.min() >= 0 and (quad[:, 0] <= Ws - 1).all() and (quad[:, 1] <= Hs - 1).all():
            break
    else:
        raise ValueError("could not place view B inside the source image")
    H_srcB = dlt(quad, square(size))                 # exact for 4 points
    T_A = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])
    H_AB = H_srcB @ T_A
    H_AB /= H_AB[2, 2]
    A = src[int(y0):int(y0) + size, int(x0):int(x0) + size].copy()
    B = cv2.warpPerspective(src, H_srcB, (size, size), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
    if noise_sigma > 0:
        A = np.clip(A + rng.normal(0, noise_sigma, A.shape), 0, 255).astype(np.uint8)
        B = np.clip(B + rng.normal(0, noise_sigma, B.shape), 0, 255).astype(np.uint8)
    return A, B, H_AB


def make_strip(src, rng, n_views=3, size=256, overlap=0.5, rho=16.0, y_jitter=20):
    """``n_views`` overlapping views along a horizontal strip of ``src``.

    The middle view is an axis-aligned crop (the reference frame); the others
    are perspective-distorted quadrilaterals. Returns (views, H_to_ref, origin)
    where H_to_ref[i] maps view i into the reference view and ``origin`` is
    the (x, y) of the reference crop in ``src`` (so reference coordinates +
    origin = source coordinates).
    """
    rng = np.random.default_rng(rng)
    src = np.asarray(src)
    shift = (1.0 - overlap) * size
    ref = n_views // 2
    Hs, Ws = src.shape[:2]
    x0 = np.floor((Ws - size) / 2.0)
    y0 = np.floor((Hs - size) / 2.0)
    views, H_to_ref = [], []
    for i in range(n_views):
        if i == ref:
            views.append(src[int(y0):int(y0) + size, int(x0):int(x0) + size].copy())
            H_to_ref.append(np.eye(3))
            continue
        quad = square(size) + [x0 + (i - ref) * shift, y0 + rng.uniform(-y_jitter, y_jitter)]
        quad = quad + rng.uniform(-rho, rho, size=(4, 2))
        if quad.min() < 0 or (quad[:, 0] > Ws - 1).any() or (quad[:, 1] > Hs - 1).any():
            raise ValueError("view leaves the source image")
        H_srcV = dlt(quad, square(size))
        views.append(cv2.warpPerspective(src, H_srcV, (size, size), flags=cv2.INTER_LINEAR))
        T_ref = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])
        H = np.linalg.inv(T_ref) @ np.linalg.inv(H_srcV)
        H_to_ref.append(H / H[2, 2])
    return views, H_to_ref, (x0, y0)


def corner_error(H_est, H_true, size):
    """Mean distance (px) between A's four corners mapped by H_est and by H_true.

    Returns inf if H_est is None or maps a corner to infinity.
    """
    if H_est is None:
        return np.inf
    c = square(size)
    with np.errstate(all="ignore"):
        e = np.sqrt(((apply_h(H_est, c) - apply_h(H_true, c)) ** 2).sum(1)).mean()
    return float(e) if np.isfinite(e) else np.inf


def random_homography(rng, size=500.0, rho=60.0):
    """A random homography that moves the corners of a size x size square by up
    to rho px (used for point-level experiments)."""
    rng = np.random.default_rng(rng)
    sq = square(size)
    return dlt(sq, sq + rng.uniform(-rho, rho, size=(4, 2)))


def correspondences(H, n, rng, size=500.0, noise=0.0, outlier_fraction=0.0):
    """n correspondences x -> H(x) + N(0, noise^2), with a fraction replaced by
    random points (outliers). Returns (src, dst, is_inlier)."""
    rng = np.random.default_rng(rng)
    src = rng.uniform(0, size, size=(n, 2))
    dst = apply_h(H, src) + rng.normal(0, noise, size=(n, 2)) if noise > 0 else apply_h(H, src)
    n_out = int(round(outlier_fraction * n))
    out_idx = rng.choice(n, n_out, replace=False)
    dst[out_idx] = rng.uniform(0, size, size=(n_out, 2))
    inl = np.ones(n, dtype=bool)
    inl[out_idx] = False
    return src, dst, inl
