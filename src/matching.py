"""Descriptor matching: nearest neighbour, Lowe's ratio test, mutual check."""
import numpy as np


def squared_distances(a, b):
    """All pairwise squared Euclidean distances, ||a||^2 + ||b||^2 - 2 a.b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    return np.maximum(d2, 0.0)


def match(desc_a, desc_b, ratio=0.8, mutual=True):
    """Match rows of ``desc_a`` to rows of ``desc_b``.

    A pair (i, j) is kept if
      * j is i's nearest neighbour in b,
      * ratio test: d(i, j) < ratio * d(i, second nearest in b)   (Lowe 2004),
      * mutual check (optional): i is also j's nearest neighbour in a.
    ``ratio=None`` switches the ratio test off. Returns an [M, 2] index array.
    """
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    d = np.sqrt(squared_distances(desc_a, desc_b))
    nn = d.argmin(axis=1)
    i = np.arange(len(desc_a))
    keep = np.ones(len(desc_a), dtype=bool)
    if ratio is not None and d.shape[1] >= 2:
        two = np.partition(d, 1, axis=1)[:, :2]
        keep &= two[:, 0] < ratio * two[:, 1]
    if mutual:
        keep &= d.argmin(axis=0)[nn] == i
    return np.stack([i[keep], nn[keep]], axis=1)
