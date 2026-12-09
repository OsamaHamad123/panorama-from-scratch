"""Inverse-mapping warp with bilinear interpolation, and feather blending."""
import numpy as np

from features import bilinear_sample
from homography import apply_h


def warp_perspective(img, H, out_shape, return_coords=False):
    """Warp ``img`` by H (source -> destination) into an image of ``out_shape``
    = (height, width). Same convention as ``cv2.warpPerspective(img, H, (w, h))``.

    Inverse mapping: for every destination pixel (u, v) find its source
    position H^-1 [u, v, 1] and read it with bilinear interpolation. (Forward
    mapping, pushing each source pixel to H [x, y, 1], leaves holes.)
    Destination pixels whose source falls outside the image are 0 and
    marked invalid in the returned mask.
    """
    h, w = out_shape
    vv, uu = np.mgrid[0:h, 0:w]
    dst = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(np.float64)
    src = apply_h(np.linalg.inv(H), dst)
    vals, valid = bilinear_sample(img, src[:, 0], src[:, 1])
    out = vals.reshape((h, w) + np.asarray(img).shape[2:])
    mask = valid.reshape(h, w)
    if return_coords:
        return out, mask, src.reshape(h, w, 2)
    return out, mask


def feather_weight(x, y, width, height):
    """Weight that is 1 in the middle of the source image and falls linearly
    to 0 at its border: distance to the nearest edge, normalised."""
    d = np.minimum.reduce([x + 1, width - x, y + 1, height - y])
    return np.clip(d, 0, None) / (min(width, height) / 2.0)


def canvas_for(images, homographies):
    """Bounding box of all warped image corners. Returns (T, (h, w)) where T
    translates panorama coordinates so the box starts at (0, 0)."""
    pts = []
    for img, H in zip(images, homographies):
        hh, ww = img.shape[:2]
        c = np.array([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]], float)
        pts.append(apply_h(H, c))
    pts = np.vstack(pts)
    x0, y0 = np.floor(pts.min(0))
    x1, y1 = np.ceil(pts.max(0))
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    return T, (int(y1 - y0) + 1, int(x1 - x0) + 1)


def stitch(images, homographies, blend="feather"):
    """Warp every image into a common frame and blend.

    ``homographies[i]`` maps image i into the reference frame. ``blend`` is
    "feather" (weighted average, weight = feather_weight), "average" (equal
    weights) or "overwrite" (later images paint over earlier ones).
    Returns (panorama, coverage mask).
    """
    T, shape = canvas_for(images, homographies)
    channels = np.asarray(images[0]).shape[2:]
    acc = np.zeros(shape + channels)
    wsum = np.zeros(shape)
    for img, H in zip(images, homographies):
        hh, ww = img.shape[:2]
        warped, mask, src = warp_perspective(img, T @ H, shape, return_coords=True)
        if blend == "feather":
            wgt = feather_weight(src[..., 0], src[..., 1], ww, hh) * mask
        else:
            wgt = mask.astype(float)
        if blend == "overwrite":
            m = mask[..., None] if channels else mask
            acc = np.where(m, warped, acc)
            wsum = np.where(mask, 1.0, wsum)
            continue
        acc += warped * (wgt[..., None] if channels else wgt)
        wsum += wgt
    if blend == "overwrite":
        return acc, wsum > 0
    safe = np.where(wsum > 0, wsum, 1.0)
    pano = acc / (safe[..., None] if channels else safe)
    return pano, wsum > 0
