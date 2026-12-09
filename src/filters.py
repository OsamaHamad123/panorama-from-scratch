"""Small NumPy filtering helpers used by the detector and descriptor.

Borders are handled with NumPy's ``reflect`` padding, which is the same rule
as OpenCV's default ``BORDER_REFLECT_101`` (the edge pixel is not repeated).
"""
import numpy as np


def to_gray(img):
    """RGB (or RGBA) image -> float64 grey image, same value range as the input.

    Uses the ITU-R BT.601 luma weights, as OpenCV's ``COLOR_RGB2GRAY`` does.
    """
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def gaussian_kernel1d(sigma, radius=None):
    """Normalised 1-D Gaussian. Default radius is ceil(3 sigma)."""
    if radius is None:
        radius = int(np.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def correlate1d(img, kernel, axis):
    """Correlate a 2-D array with a 1-D kernel along ``axis`` (reflect borders)."""
    kernel = np.asarray(kernel, dtype=np.float64)
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    n = img.shape[axis]
    for i, w in enumerate(kernel):
        if w == 0:
            continue
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def separable(img, kx, ky):
    """Correlate with the outer product ky[:, None] * kx[None, :]."""
    return correlate1d(correlate1d(img, kx, axis=1), ky, axis=0)


def gaussian_blur(img, sigma):
    if sigma <= 0:
        return np.asarray(img, dtype=np.float64)
    k = gaussian_kernel1d(sigma)
    return separable(np.asarray(img, dtype=np.float64), k, k)


def sobel(img):
    """3x3 Sobel derivatives (gx, gy), same sign convention as ``cv2.Sobel``."""
    img = np.asarray(img, dtype=np.float64)
    smooth = np.array([1.0, 2.0, 1.0])
    diff = np.array([-1.0, 0.0, 1.0])
    gx = separable(img, diff, smooth)
    gy = separable(img, smooth, diff)
    return gx, gy


def box_sum(img, size):
    """Un-normalised box filter (sum over a size x size window), reflect borders."""
    k = np.ones(size)
    return separable(img, k, k)


def max_filter(img, radius):
    """Maximum over a (2r+1) x (2r+1) window; outside the image counts as -inf."""
    p = np.pad(img, radius, mode="constant", constant_values=-np.inf)
    win = np.lib.stride_tricks.sliding_window_view(p, (2 * radius + 1, 2 * radius + 1))
    return win.max(axis=(-2, -1))
