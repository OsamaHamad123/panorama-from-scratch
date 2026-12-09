"""Harris corners and simple patch descriptors, written with NumPy only.

Detector: Harris & Stephens (1988) with a Gaussian window, local-maximum
non-maximum suppression, optional sub-pixel refinement and optional adaptive
non-maximal suppression (ANMS, Brown, Szeliski & Winder 2005).

Descriptor: MOPS-style (Brown et al. 2005) - an 8x8 grid sampled every 4 px
from a blurred image (a 32x32 window; MOPS uses 5 px and 40x40), normalised to zero mean and unit
standard deviation. With ``oriented=True`` the grid is rotated to the
dominant gradient direction at the corner, which makes it rotation invariant.
There is no scale selection: the descriptor assumes both views have roughly
the same scale.
"""
import numpy as np

from filters import box_sum, gaussian_blur, max_filter, sobel, to_gray


# --------------------------------------------------------------------------- #
# Harris detector
# --------------------------------------------------------------------------- #
def structure_tensor(gray, sigma_d=1.0, sigma_i=2.0, window="gaussian", block_size=3):
    """Entries (Sxx, Sxy, Syy) of the second-moment matrix at every pixel.

    The image is smoothed with ``sigma_d`` before the Sobel derivatives
    (derivative scale); products of derivatives are then summed over a
    Gaussian window of ``sigma_i`` (integration scale) or, with
    ``window="box"``, over an un-normalised block_size x block_size box
    (the window ``cv2.cornerHarris`` uses).
    """
    g = gaussian_blur(gray, sigma_d) if sigma_d > 0 else np.asarray(gray, float)
    gx, gy = sobel(g)
    if window == "gaussian":
        def w(a):
            return gaussian_blur(a, sigma_i)
    elif window == "box":
        def w(a):
            return box_sum(a, block_size)
    else:
        raise ValueError(window)
    return w(gx * gx), w(gx * gy), w(gy * gy)


def harris_response(gray, k=0.04, **kw):
    """R = det(M) - k trace(M)^2. Large positive at corners, negative on edges."""
    sxx, sxy, syy = structure_tensor(gray, **kw)
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    return det - k * tr * tr


def local_maxima(R, radius=3, rel_threshold=0.01):
    """(row, col) of pixels that are the maximum of their (2r+1)^2 window and
    exceed ``rel_threshold * R.max()``."""
    thr = rel_threshold * R.max()
    peaks = (R == max_filter(R, radius)) & (R > thr)
    rows, cols = np.nonzero(peaks)
    return rows, cols


def subpixel_offsets(R, rows, cols):
    """Fit a 1-D parabola through R in x and in y around each peak.

    For samples f(-1), f(0), f(1) the vertex is at
    d = (f(-1) - f(1)) / (2 (f(-1) - 2 f(0) + f(1))). Clipped to [-0.5, 0.5].
    """
    H, W = R.shape
    r = np.clip(rows, 1, H - 2)
    c = np.clip(cols, 1, W - 2)
    f0 = R[r, c]

    def vertex(fm, fp):
        den = fm - 2.0 * f0 + fp
        d = np.where(den < 0, 0.5 * (fm - fp) / np.where(den == 0, 1, den), 0.0)
        return np.clip(d, -0.5, 0.5)

    dx = vertex(R[r, c - 1], R[r, c + 1])
    dy = vertex(R[r - 1, c], R[r + 1, c])
    return dx, dy


def anms(xy, strength, n_keep, c_robust=0.9, max_candidates=2000):
    """Adaptive non-maximal suppression (Brown et al. 2005).

    Each point gets the radius to the nearest point that is clearly stronger
    (c_robust * f_j > f_i); the ``n_keep`` points with the largest radii are
    kept. This spreads corners over the image instead of clustering them on
    the most textured region.
    """
    order = np.argsort(-strength)[:max_candidates]
    xy, strength = xy[order], strength[order]
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    stronger = c_robust * strength[None, :] > strength[:, None]
    d2 = np.where(stronger, d2, np.inf)
    radius = d2.min(axis=1)
    keep = np.argsort(-radius, kind="stable")[:n_keep]
    return order[keep]


def detect_harris(img, max_points=500, k=0.04, sigma_d=1.0, sigma_i=2.0,
                  nms_radius=3, rel_threshold=0.001, subpixel=True, use_anms=True,
                  border=0):
    """Detect Harris corners. Returns (xy [N, 2] as (x, y) floats, response [N]).

    ``border`` drops corners closer than that many pixels to the image edge.
    """
    gray = to_gray(img)
    R = harris_response(gray, k=k, sigma_d=sigma_d, sigma_i=sigma_i)
    rows, cols = local_maxima(R, nms_radius, rel_threshold)
    H, W = R.shape
    ok = (rows >= border) & (rows < H - border) & (cols >= border) & (cols < W - border)
    rows, cols = rows[ok], cols[ok]
    strength = R[rows, cols]
    xy = np.stack([cols, rows], axis=1).astype(np.float64)
    if subpixel and len(xy):
        dx, dy = subpixel_offsets(R, rows, cols)
        xy += np.stack([dx, dy], axis=1)
    if len(xy) > max_points:
        if use_anms:
            idx = anms(xy, strength, max_points)
        else:
            idx = np.argsort(-strength)[:max_points]
        xy, strength = xy[idx], strength[idx]
    return xy, strength


# --------------------------------------------------------------------------- #
# Sampling and descriptors
# --------------------------------------------------------------------------- #
def bilinear_sample(img, x, y):
    """Sample ``img`` at real-valued (x, y) with bilinear interpolation.

    Returns (values, valid). Points outside [0, W-1] x [0, H-1] get value 0
    and valid=False. Works for grey (H, W) and colour (H, W, C) images.
    """
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape[:2]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    xc = np.clip(x, 0, W - 1)
    yc = np.clip(y, 0, H - 1)
    x0 = np.minimum(np.floor(xc).astype(np.int64), W - 2) if W > 1 else np.zeros_like(xc, int)
    y0 = np.minimum(np.floor(yc).astype(np.int64), H - 2) if H > 1 else np.zeros_like(yc, int)
    ax = xc - x0
    ay = yc - y0
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    if img.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]
    top = img[y0, x0] * (1 - ax) + img[y0, x1] * ax
    bot = img[y1, x0] * (1 - ax) + img[y1, x1] * ax
    out = top * (1 - ay) + bot * ay
    mask = valid[..., None] if img.ndim == 3 else valid
    return np.where(mask, out, 0.0), valid


def orientations(gray, xy, sigma=4.5):
    """Dominant gradient angle (radians) at each point, from a blurred image."""
    gx, gy = sobel(gaussian_blur(gray, sigma))
    vx, _ = bilinear_sample(gx, xy[:, 0], xy[:, 1])
    vy, _ = bilinear_sample(gy, xy[:, 0], xy[:, 1])
    return np.arctan2(vy, vx)


def describe(img, xy, patch=8, spacing=4, oriented=False, blur_sigma=None):
    """MOPS-like descriptors. Returns (desc [M, patch*patch], keep [M] indices).

    Corners whose (possibly rotated) sampling window leaves the image are
    dropped; ``keep`` gives the indices of the surviving input points.
    """
    gray = to_gray(img)
    if blur_sigma is None:
        blur_sigma = spacing / 2.0          # anti-aliasing before sub-sampling
    smooth = gaussian_blur(gray, blur_sigma)
    offs = (np.arange(patch) - (patch - 1) / 2.0) * spacing
    gx, gy = np.meshgrid(offs, offs)       # grid in the patch frame
    gx, gy = gx.ravel(), gy.ravel()
    theta = orientations(gray, xy) if oriented else np.zeros(len(xy))
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    # rotate the grid by theta: the patch's x axis follows the gradient
    px = xy[:, 0:1] + c * gx[None, :] - s * gy[None, :]
    py = xy[:, 1:2] + s * gx[None, :] + c * gy[None, :]
    vals, valid = bilinear_sample(smooth, px, py)
    keep = np.nonzero(valid.all(axis=1))[0]
    d = vals[keep]
    d = d - d.mean(axis=1, keepdims=True)
    std = d.std(axis=1, keepdims=True)
    d = d / np.where(std < 1e-8, 1.0, std)
    return d, keep


def detect_and_describe(img, max_points=500, oriented=False, **kw):
    """Convenience wrapper: Harris corners + descriptors. Returns (xy, desc)."""
    xy, _ = detect_harris(img, max_points=max_points, **kw)
    desc, keep = describe(img, xy, oriented=oriented)
    return xy[keep], desc
