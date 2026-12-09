"""Hand-worked cases and comparisons with OpenCV for every step."""
import cv2
import numpy as np
import pytest
import skimage.data

from features import (bilinear_sample, describe, detect_harris, harris_response,
                      structure_tensor)
from filters import gaussian_blur, max_filter, sobel
from homography import (apply_h, dlt, normalisation_matrix, ransac_homography,
                        ransac_iterations, reprojection_errors)
from matching import match, squared_distances
from pipeline import chain_to_reference, register
from synthetic import corner_error, correspondences, make_pair, random_homography
from warp import feather_weight, stitch, warp_perspective


def white_square(size=64, lo=16, hi=47):
    img = np.zeros((size, size))
    img[lo:hi + 1, lo:hi + 1] = 255.0
    return img


# --------------------------------------------------------------------------- #
# filters
# --------------------------------------------------------------------------- #
def test_sobel_matches_opencv():
    img = skimage.data.camera().astype(np.float64)
    gx, gy = sobel(img)
    assert np.allclose(gx, cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3), atol=1e-9)
    assert np.allclose(gy, cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3), atol=1e-9)


def test_gaussian_blur_preserves_constant_and_mean():
    assert np.allclose(gaussian_blur(np.full((20, 30), 7.0), 2.0), 7.0)


def test_max_filter_hand_case():
    a = np.array([[1, 2, 3], [4, 9, 5], [6, 7, 8]], float)
    assert max_filter(a, 1)[0, 0] == 9 and max_filter(a, 1)[2, 2] == 9
    assert np.all(max_filter(a, 0) == a)


# --------------------------------------------------------------------------- #
# Harris
# --------------------------------------------------------------------------- #
def test_harris_box_window_matches_cv2_cornerharris():
    """cv2.cornerHarris scales the Sobel derivatives by 1 / (2^(ksize-1) * block)
    for float input, so R_cv = s^4 R_ours with s = 1 / (4 * block)."""
    img = skimage.data.camera().astype(np.float32)
    block, k = 3, 0.04
    ours = harris_response(img.astype(np.float64), k=k, sigma_d=0, window="box",
                           block_size=block)
    ref = cv2.cornerHarris(img, block, 3, k).astype(np.float64)
    s = 1.0 / (4 * block)
    assert np.allclose(ours * s ** 4, ref, rtol=1e-3, atol=1e-6 * np.abs(ref).max())


def test_harris_sign_flat_edge_corner():
    img = white_square()
    R = harris_response(img)
    assert abs(R[5, 5]) < 1e-9                       # flat region: R = 0
    assert R[32, 16] < 0                             # middle of an edge: R < 0
    assert R[16, 16] > 0                             # corner: R > 0


def test_harris_finds_the_four_corners_of_a_square():
    xy, _ = detect_harris(white_square(), max_points=4)
    expected = np.array([[16, 16], [47, 16], [16, 47], [47, 47]], float)
    d = np.sqrt(((xy[:, None] - expected[None]) ** 2).sum(-1))
    assert len(xy) == 4
    assert np.all(d.min(axis=1) < 2.0)               # every detection near a corner
    assert len(set(d.argmin(axis=1))) == 4           # and every corner found


def test_harris_structure_tensor_is_rotation_covariant():
    """The eigenvalues of M do not depend on the edge direction."""
    img = np.zeros((41, 41))
    img[:, 20:] = 1.0
    a = structure_tensor(img)
    b = structure_tensor(img.T)
    assert np.allclose(a[0], b[2].T) and np.allclose(a[1], b[1].T)


def test_anms_spreads_corners():
    img = skimage.data.astronaut()
    xy_a, _ = detect_harris(img, max_points=100, use_anms=True)
    xy_t, _ = detect_harris(img, max_points=100, use_anms=False)

    def nn(xy):
        d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return np.median(d.min(1))
    assert nn(xy_a) > nn(xy_t)


# --------------------------------------------------------------------------- #
# sampling and descriptors
# --------------------------------------------------------------------------- #
def test_bilinear_hand_case():
    img = np.array([[0.0, 10.0], [20.0, 30.0]])
    v, ok = bilinear_sample(img, np.array([0.5, 1.0, 0.25, 2.0]), np.array([0.5, 0.0, 0.0, 0.0]))
    assert np.allclose(v[:3], [15.0, 10.0, 2.5]) and ok[:3].all()
    assert not ok[3] and v[3] == 0


def test_descriptor_invariant_to_brightness_and_contrast():
    img = skimage.data.camera().astype(np.float64)
    xy, _ = detect_harris(img, max_points=50)
    d1, k1 = describe(img, xy)
    d2, k2 = describe(1.7 * img + 40.0, xy)
    assert np.array_equal(k1, k2)
    assert np.allclose(d1, d2, atol=1e-9)
    assert np.allclose(d1.mean(1), 0) and np.allclose(d1.std(1), 1)


def test_oriented_descriptor_survives_90_degree_rotation():
    img = skimage.data.camera().astype(np.float64)
    rot = np.rot90(img).copy()                      # (x, y) -> (y, W-1-x)
    xy, _ = detect_harris(img, max_points=80)
    W = img.shape[1]
    xy_r = np.stack([xy[:, 1], W - 1 - xy[:, 0]], axis=1)
    d1, k1 = describe(img, xy, oriented=True)
    d2, k2 = describe(rot, xy_r, oriented=True)
    common = np.intersect1d(k1, k2)
    a = d1[np.searchsorted(k1, common)]
    b = d2[np.searchsorted(k2, common)]
    corr = (a * b).mean(1)                           # correlation of unit-std patches
    assert np.median(corr) > 0.95
    d1u, k1u = describe(img, xy)
    d2u, k2u = describe(rot, xy_r)
    cu = np.intersect1d(k1u, k2u)
    corr_u = (d1u[np.searchsorted(k1u, cu)] * d2u[np.searchsorted(k2u, cu)]).mean(1)
    assert np.median(corr_u) < 0.5                    # without orientation it fails


# --------------------------------------------------------------------------- #
# matching
# --------------------------------------------------------------------------- #
def test_squared_distances_hand_case():
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    b = np.array([[3.0, 4.0]])
    assert np.allclose(squared_distances(a, b), [[25.0], [13.0]])


def test_ratio_test_and_mutual_check():
    a = np.array([[0.0], [10.0], [5.0]])
    b = np.array([[0.1], [9.0], [11.0], [100.0]])
    # a0 -> b0 clearly; a1 is ambiguous between b1 (1.0) and b2 (1.0);
    # a2 -> b1 (4.0) vs b0 (4.9): passes ratio 0.9, but b1's nearest is a1.
    m = match(a, b, ratio=0.9, mutual=False)
    assert m.tolist() == [[0, 0], [2, 1]]
    m = match(a, b, ratio=0.9, mutual=True)
    assert m.tolist() == [[0, 0]]
    m = match(a, b, ratio=None, mutual=True)
    assert [0, 0] in m.tolist() and [2, 1] not in m.tolist()


# --------------------------------------------------------------------------- #
# homography
# --------------------------------------------------------------------------- #
def test_dlt_hand_case_translation_and_scale():
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    dst = 2 * src + [3, 5]
    H = dlt(src, dst)
    assert np.allclose(H, [[2, 0, 3], [0, 2, 5], [0, 0, 1]], atol=1e-12)


@pytest.mark.parametrize("normalise", [True, False])
def test_dlt_exact_on_noise_free_points(normalise):
    rng = np.random.default_rng(0)
    for _ in range(20):
        H = random_homography(rng)
        src, dst, _ = correspondences(H, 30, rng)
        assert np.allclose(dlt(src, dst, normalise) , H, atol=1e-8)


def test_hartley_normalisation():
    pts = np.random.default_rng(1).uniform(0, 1000, (50, 2))
    p = apply_h(normalisation_matrix(pts), pts)
    assert np.allclose(p.mean(0), 0, atol=1e-12)
    assert np.isclose(np.sqrt((p ** 2).sum(1)).mean(), np.sqrt(2))


def test_dlt_close_to_opencv_least_squares_on_noisy_points():
    """cv2.findHomography(method=0) is DLT followed by Levenberg-Marquardt on the
    reprojection error, so it can only be slightly better than plain DLT."""
    rng = np.random.default_rng(2)
    for _ in range(10):
        H = random_homography(rng)
        src, dst, _ = correspondences(H, 100, rng, noise=1.0)
        e_ours = reprojection_errors(dlt(src, dst), src, dst).mean()
        Hcv, _ = cv2.findHomography(src, dst, 0)
        e_cv = reprojection_errors(Hcv, src, dst).mean()
        assert e_ours <= 1.02 * e_cv
        assert corner_error(dlt(src, dst), Hcv, 500) < 0.5


def test_ransac_iteration_formula():
    assert ransac_iterations(1.0, 0.99) == 1
    # w = 0.5, s = 4: log(0.01) / log(1 - 1/16) = 71.4 -> 72
    assert ransac_iterations(0.5, 0.99) == 72


def test_ransac_recovers_h_and_inliers_with_half_outliers():
    rng = np.random.default_rng(3)
    H = random_homography(rng)
    src, dst, inl = correspondences(H, 200, rng, noise=0.5, outlier_fraction=0.5)
    He, mask, _ = ransac_homography(src, dst, threshold=3.0, rng=0)
    assert corner_error(He, H, 500) < 1.0
    tp = (mask & inl).sum()
    assert tp / inl.sum() > 0.97 and tp / mask.sum() > 0.97
    Hcv, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    assert corner_error(Hcv, H, 500) < 1.0


def test_ransac_fails_gracefully():
    H, mask, _ = ransac_homography(np.zeros((3, 2)), np.zeros((3, 2)))
    assert H is None and not mask.any()


# --------------------------------------------------------------------------- #
# warping and blending
# --------------------------------------------------------------------------- #
def test_warp_identity_and_integer_shift():
    img = skimage.data.camera().astype(np.float64)
    out, m = warp_perspective(img, np.eye(3), img.shape)
    assert np.allclose(out, img) and m.all()
    T = np.array([[1, 0, 5], [0, 1, -3], [0, 0, 1.0]])
    out, m = warp_perspective(img, T, img.shape)
    assert np.allclose(out[10:-10, 10:-10], img[13:-7, 5:-15])
    assert not m[:, :5].any()


def test_warp_matches_cv2_warpperspective():
    """For float input OpenCV interpolates in floating point: equal up to float32
    precision. For uint8 input it quantises the weights to 1/32 px
    (INTER_BITS = 5) and rounds, so the two differ by about a grey level."""
    img = skimage.data.camera()
    H = random_homography(np.random.default_rng(4), size=512, rho=40)
    ours, m = warp_perspective(img.astype(np.float64), H, img.shape)
    ref = cv2.warpPerspective(img.astype(np.float32), H, img.shape[::-1], flags=cv2.INTER_LINEAR)
    inner = m & (cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0)
    diff = np.abs(ours - ref)[inner]
    assert diff.max() < 1e-3
    ref8 = cv2.warpPerspective(img, H, img.shape[::-1], flags=cv2.INTER_LINEAR)
    diff8 = np.abs(ours - ref8)[inner]
    assert diff8.mean() < 0.5 and diff8.max() < 3.0


def test_feather_blend_of_identical_images_is_seamless():
    img = np.full((40, 60), 100.0)
    shift = np.array([[1, 0, 30], [0, 1, 0], [0, 0, 1.0]])
    pano, cov = stitch([img, img], [np.eye(3), shift])
    assert pano.shape == (40, 90)
    assert np.allclose(pano[cov], 100.0)
    w = feather_weight(np.array([0.0, 29.5, 59.0]), np.array([20.0, 20.0, 20.0]), 60, 40)
    assert w[1] > w[0] and np.isclose(w[0], w[2])


def test_chain_to_reference():
    rng = np.random.default_rng(5)
    H01, H12 = random_homography(rng), random_homography(rng)
    Hs = chain_to_reference([H01, H12], ref=1)
    assert np.allclose(Hs[0], H01 / H01[2, 2])
    Hinv = np.linalg.inv(H12)
    assert np.allclose(Hs[2], Hinv / Hinv[2, 2])


# --------------------------------------------------------------------------- #
# end to end, against the known homography
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["ours", "ours_oriented", "sift"])
def test_end_to_end_registration_on_known_homography(method):
    A, B, H = make_pair(skimage.data.astronaut(), 0, size=256, overlap=0.7, rho=16)
    r = register(A, B, method)
    assert corner_error(r["H"], H, 256) < 1.5
