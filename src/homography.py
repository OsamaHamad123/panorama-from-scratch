"""Homography estimation: normalised DLT (Hartley) and RANSAC, NumPy only.

Convention (same as OpenCV): H maps points of the source image to the
destination image, dst ~ H @ [x, y, 1]^T.
"""
import numpy as np


def to_h(pts):
    return np.hstack([pts, np.ones((len(pts), 1))])


def apply_h(H, pts):
    """Map (N, 2) points through a 3x3 homography."""
    p = to_h(np.asarray(pts, dtype=np.float64)) @ H.T
    return p[:, :2] / p[:, 2:3]


def normalisation_matrix(pts):
    """Hartley normalisation: translate the centroid to the origin and scale
    so that the mean distance to the origin is sqrt(2)."""
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    mean_dist = np.sqrt(((pts - c) ** 2).sum(1)).mean()
    s = np.sqrt(2.0) / mean_dist if mean_dist > 0 else 1.0
    return np.array([[s, 0, -s * c[0]],
                     [0, s, -s * c[1]],
                     [0, 0, 1.0]])


def dlt_matrix(src, dst):
    """The 2N x 9 matrix A with A h = 0 for an exact homography.

    From u = (h1.x)/(h3.x) and v = (h2.x)/(h3.x), with x = [x, y, 1]:
      -h1.x + u h3.x = 0  and  -h2.x + v h3.x = 0.
    """
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], axis=1)
    r2 = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], axis=1)
    A = np.empty((2 * len(x), 9))
    A[0::2], A[1::2] = r1, r2
    return A


def dlt(src, dst, normalise=True):
    """Direct Linear Transform from >= 4 correspondences.

    Minimises the algebraic error ||A h|| subject to ||h|| = 1: h is the right
    singular vector of A for the smallest singular value. With ``normalise``
    both point sets are first Hartley-normalised (T1, T2) and the result is
    de-normalised as H = T2^-1 Hn T1. Returns H with H[2, 2] = 1, or None.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4:
        return None
    if normalise:
        T1, T2 = normalisation_matrix(src), normalisation_matrix(dst)
        s, d = apply_h(T1, src), apply_h(T2, dst)
    else:
        T1 = T2 = np.eye(3)
        s, d = src, dst
    A = dlt_matrix(s, d)
    _, _, vt = np.linalg.svd(A)
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1
    if abs(H[2, 2]) < 1e-12:
        return None
    return H / H[2, 2]


def reprojection_errors(H, src, dst):
    """Forward transfer error ||dst - H(src)|| per correspondence (pixels)."""
    p = to_h(src) @ H.T
    w = p[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        proj = p[:, :2] / w
    e = np.sqrt(((proj - dst) ** 2).sum(1))
    return np.where(np.isfinite(e), e, np.inf)


def _collinear(p, eps=1e-6):
    """True if any three of the four points are (nearly) collinear."""
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        area = (p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1]) - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0])
        if abs(area) < eps:
            return True
    return False


def ransac_iterations(inlier_ratio, confidence, sample_size=4):
    """Samples needed so that, with probability ``confidence``, at least one
    sample is outlier-free: N = log(1 - p) / log(1 - w^s)."""
    w = inlier_ratio ** sample_size
    if w >= 1:
        return 1
    if w <= 0:
        return np.inf
    return int(np.ceil(np.log(1 - confidence) / np.log(1 - w)))


def ransac_homography(src, dst, threshold=3.0, confidence=0.995, max_iters=5000,
                      refine_steps=3, rng=None):
    """RANSAC (Fischler & Bolles 1981) around the 4-point normalised DLT.

    Repeatedly fit H to a random minimal sample, count correspondences with
    reprojection error < ``threshold`` px, keep the largest consensus set,
    and stop early once enough samples have been drawn for ``confidence``
    (adaptive N). The winner is re-fitted by DLT on all its inliers, a few
    times, re-selecting inliers after each fit.

    Returns (H or None, inlier mask, number of samples drawn).
    """
    rng = np.random.default_rng(rng)
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    best_mask = np.zeros(n, dtype=bool)
    if n < 4:
        return None, best_mask, 0
    best_count, needed, it = 0, max_iters, 0
    while it < needed:
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if _collinear(src[idx]) or _collinear(dst[idx]):
            continue
        H = dlt(src[idx], dst[idx])
        if H is None:
            continue
        mask = reprojection_errors(H, src, dst) < threshold
        c = int(mask.sum())
        if c > best_count:
            best_count, best_mask = c, mask
            needed = min(max_iters, ransac_iterations(c / n, confidence))
    if best_count < 4:
        return None, np.zeros(n, dtype=bool), it
    H = dlt(src[best_mask], dst[best_mask])
    for _ in range(refine_steps):
        if H is None:
            break
        mask = reprojection_errors(H, src, dst) < threshold
        if mask.sum() < 4 or np.array_equal(mask, best_mask):
            break
        best_mask = mask
        H = dlt(src[best_mask], dst[best_mask])
    return H, best_mask, it
