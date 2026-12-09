"""End-to-end pairwise registration: ours vs OpenCV ORB / SIFT baselines."""
import cv2
import numpy as np

from features import detect_and_describe
from homography import ransac_homography
from matching import match


def register_ours(A, B, max_points=500, oriented=False, ratio=0.8, mutual=True,
                  threshold=3.0, rng=0):
    """Harris + MOPS-like patches + ratio/mutual matching + our RANSAC.

    Returns a dict with H (A -> B, or None), the matched points and the
    RANSAC inlier mask.
    """
    xa, da = detect_and_describe(A, max_points=max_points, oriented=oriented)
    xb, db = detect_and_describe(B, max_points=max_points, oriented=oriented)
    m = match(da, db, ratio=ratio, mutual=mutual)
    pa, pb = xa[m[:, 0]], xb[m[:, 1]]
    H, inl, iters = ransac_homography(pa, pb, threshold=threshold, rng=rng)
    return dict(H=H, pa=pa, pb=pb, inliers=inl, n_kp=(len(xa), len(xb)), iters=iters)


def _gray8(img):
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img.astype(np.uint8)


def register_opencv(A, B, kind="sift", max_points=500, ratio=None, threshold=3.0):
    """OpenCV detector/descriptor + brute-force kNN + ratio test +
    ``cv2.findHomography(..., RANSAC)``. Default ratio: 0.75 for SIFT (Lowe),
    0.8 for ORB."""
    ga, gb = _gray8(A), _gray8(B)
    if kind == "sift":
        det, norm = cv2.SIFT_create(nfeatures=max_points), cv2.NORM_L2
        ratio = 0.75 if ratio is None else ratio
    elif kind == "orb":
        det, norm = cv2.ORB_create(nfeatures=max_points), cv2.NORM_HAMMING
        ratio = 0.8 if ratio is None else ratio
    else:
        raise ValueError(kind)
    ka, da = det.detectAndCompute(ga, None)
    kb, db = det.detectAndCompute(gb, None)
    empty = dict(H=None, pa=np.zeros((0, 2)), pb=np.zeros((0, 2)),
                 inliers=np.zeros(0, bool), n_kp=(len(ka), len(kb)))
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return empty
    knn = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 4:
        empty.update(pa=np.array([ka[g.queryIdx].pt for g in good]).reshape(-1, 2),
                     pb=np.array([kb[g.trainIdx].pt for g in good]).reshape(-1, 2))
        return empty
    pa = np.array([ka[g.queryIdx].pt for g in good], dtype=np.float64)
    pb = np.array([kb[g.trainIdx].pt for g in good], dtype=np.float64)
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, threshold)
    inl = mask.ravel().astype(bool) if mask is not None else np.zeros(len(pa), bool)
    return dict(H=H, pa=pa, pb=pb, inliers=inl, n_kp=(len(ka), len(kb)))


def register(A, B, method="ours", **kw):
    if method == "ours":
        return register_ours(A, B, **kw)
    if method == "ours_oriented":
        return register_ours(A, B, oriented=True, **kw)
    return register_opencv(A, B, kind=method, **kw)


def chain_to_reference(pairwise, ref):
    """Given H[i] mapping image i -> image i+1, return homographies mapping every
    image into image ``ref``'s frame."""
    n = len(pairwise) + 1
    Hs = [None] * n
    Hs[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):                 # left of ref: i -> i+1 -> ... -> ref
        Hs[i] = Hs[i + 1] @ pairwise[i]
    for i in range(ref + 1, n):                      # right of ref: i -> i-1 via inverse
        Hs[i] = Hs[i - 1] @ np.linalg.inv(pairwise[i - 1])
    return [H / H[2, 2] for H in Hs]
