"""Figures 01-07 and results/checks.json (agreement with OpenCV).

    python src/figures.py        # needs results/experiments.json for 05 and 06
"""
import json
import os

import cv2
import matplotlib
import numpy as np
import skimage.data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from features import describe, detect_harris, harris_response  # noqa: E402
from filters import sobel, to_gray  # noqa: E402
from homography import apply_h, dlt, ransac_homography, reprojection_errors  # noqa: E402
from matching import match  # noqa: E402
from pipeline import chain_to_reference, register  # noqa: E402
from synthetic import (corner_error, correspondences, make_pair, make_strip,  # noqa: E402
                       random_homography, square)
from warp import stitch, warp_perspective  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "results", "figures")
RES = os.path.join(ROOT, "results")
GREEN, RED, BLUE, ORANGE = "#2ca02c", "#d62728", "#1f77b4", "#ff7f0e"
COLORS = {"ours": BLUE, "ours_oriented": "#17becf", "orb": ORANGE, "sift": "#7f7f7f"}
LABELS = {"ours": "ours (Harris + patches)", "ours_oriented": "ours + orientation",
          "orb": "OpenCV ORB", "sift": "OpenCV SIFT"}
checks = {}


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def side_by_side(A, B, gap=10):
    h = max(A.shape[0], B.shape[0])
    canvas = np.full((h, A.shape[1] + gap + B.shape[1], 3), 255, np.uint8)
    canvas[:A.shape[0], :A.shape[1]] = A
    canvas[:B.shape[0], A.shape[1] + gap:] = B
    return canvas, A.shape[1] + gap


def draw_matches(ax, A, B, pa, pb, good, title):
    canvas, off = side_by_side(A, B)
    ax.imshow(canvas)
    for p, q, g in zip(pa, pb, good):
        ax.plot([p[0], q[0] + off], [p[1], q[1]], "-", color=GREEN if g else RED,
                lw=0.7, alpha=0.8)
    ax.set_title(title, fontsize=10)
    ax.axis("off")


# --------------------------------------------------------------------------- #
def fig01_harris():
    img = skimage.data.astronaut()
    gray = to_gray(img)
    R = harris_response(gray)
    xy_t, _ = detect_harris(img, max_points=300, use_anms=False)
    xy_a, _ = detect_harris(img, max_points=300, use_anms=True)
    sift = cv2.SIFT_create(nfeatures=300).detect(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), None)
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    ax[0].imshow(np.sign(R) * np.log1p(np.abs(R) / np.abs(R).max() * 1e4), cmap="RdBu_r",
                 vmin=-9.3, vmax=9.3)
    ax[0].set_title("Harris response R (signed log)\nred: corners (R>0), blue: edges (R<0)", fontsize=10)
    ax[1].imshow(img)
    ax[1].plot(xy_t[:, 0], xy_t[:, 1], "+", color="yellow", ms=6)
    ax[1].set_title("300 strongest local maxima", fontsize=10)
    ax[2].imshow(img)
    ax[2].plot(xy_a[:, 0], xy_a[:, 1], "+", color="yellow", ms=6)
    ax[2].set_title("300 after ANMS (spread out)", fontsize=10)
    ax[3].imshow(img)
    pts = np.array([k.pt for k in sift])
    sizes = np.array([k.size for k in sift])
    ax[3].scatter(pts[:, 0], pts[:, 1], s=sizes * 2, facecolors="none", edgecolors="yellow", lw=0.6)
    ax[3].set_title(f"OpenCV SIFT, {len(sift)} keypoints\n(circle = detected scale)", fontsize=10)
    for a in ax:
        a.axis("off")
    save(fig, "01_harris.png")

    # agreement numbers
    cam = skimage.data.camera().astype(np.float64)
    gx, gy = sobel(cam)
    checks["sobel_max_abs_diff_vs_cv2"] = float(max(
        np.abs(gx - cv2.Sobel(cam, cv2.CV_64F, 1, 0, ksize=3)).max(),
        np.abs(gy - cv2.Sobel(cam, cv2.CV_64F, 0, 1, ksize=3)).max()))
    ours = harris_response(cam, sigma_d=0, window="box", block_size=3) * (1 / 12) ** 4
    ref = cv2.cornerHarris(cam.astype(np.float32), 3, 3, 0.04).astype(np.float64)
    checks["harris_box_max_diff_relative_to_max_R_vs_cv2_cornerHarris"] = float(
        np.abs(ours - ref).max() / np.abs(ref).max())
    d1, _ = describe(cam, detect_harris(cam, 100)[0])
    d2, _ = describe(1.7 * cam + 40, detect_harris(cam, 100)[0])
    checks["descriptor_max_change_under_1.7I_plus_40"] = float(np.abs(d1 - d2).max())


def fig02_matching():
    A, B, H = make_pair(skimage.data.astronaut(), 0, size=256, overlap=0.7, rho=16)
    from features import detect_and_describe
    xa, da = detect_and_describe(A)
    xb, db = detect_and_describe(B)
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.4))
    stats = {}
    for a, (ratio, mutual, name) in zip(ax, [(None, False, "nearest neighbour only"),
                                             (0.8, False, "+ ratio test (0.8)"),
                                             (0.8, True, "+ ratio test + mutual check")]):
        m = match(da, db, ratio=ratio, mutual=mutual)
        pa, pb = xa[m[:, 0]], xb[m[:, 1]]
        good = reprojection_errors(H, pa, pb) < 3
        stats[name] = dict(matches=int(len(m)), correct=int(good.sum()))
        draw_matches(a, A, B, pa, pb, good,
                     f"{name}: {len(m)} matches, {good.sum()} correct ({100 * good.mean():.0f}%)")
    checks["fig02_matching_example"] = dict(keypoints=[int(len(xa)), int(len(xb))], **stats)
    save(fig, "02_matching.png")


def fig03_ransac():
    A, B, H = make_pair(skimage.data.astronaut(), 0, size=256, overlap=0.7, rho=16)
    r = register(A, B, "ours", ratio=None, mutual=False)   # many outliers on purpose
    He, inl = r["H"], r["inliers"]
    true_good = reprojection_errors(H, r["pa"], r["pb"]) < 3
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[2.1, 1]))
    canvas, off = side_by_side(A, B)
    ax[0].imshow(canvas)
    for p, q, k in zip(r["pa"], r["pb"], inl):
        ax[0].plot([p[0], q[0] + off], [p[1], q[1]], "-", color=GREEN if k else RED,
                   lw=0.7 if k else 0.4, alpha=0.9 if k else 0.5)
    ax[0].set_title(f"RANSAC on {len(inl)} raw nearest-neighbour matches: {inl.sum()} inliers (green), "
                    f"{(~inl).sum()} rejected (red)", fontsize=10)
    ax[0].axis("off")
    # mosaic: B and A's outline under the true and the estimated H
    T, shape = np.array([[1, 0, 300], [0, 1, 40], [0, 0, 1.0]]), (340, 600)
    mosaic, _ = warp_perspective(B.astype(float), T, shape)
    ax[1].imshow(mosaic.astype(np.uint8))
    c = np.vstack([square(256), square(256)[:1]])
    for Hx, style, lab in [(H, "-", "true H"), (He, "--", "estimated H")]:
        p = apply_h(T @ Hx, c)
        ax[1].plot(p[:, 0], p[:, 1], style, color=GREEN if lab == "true H" else "yellow", lw=1.6, label=lab)
    err = corner_error(He, H, 256)
    ax[1].legend(loc="lower left", fontsize=8)
    ax[1].set_title(f"view A's border in view B's frame\ncorner error {err:.2f} px", fontsize=10)
    ax[1].axis("off")
    tp = (inl & true_good).sum()
    checks["fig03_ransac_example"] = dict(
        raw_matches=int(len(inl)), truly_correct=int(true_good.sum()), ransac_inliers=int(inl.sum()),
        inliers_that_are_correct=int(tp), corner_error_px=float(err),
        samples_drawn=int(r["iters"]))
    save(fig, "03_ransac.png")

    # DLT vs cv2 least squares and RANSAC vs cv2 RANSAC on points
    rng = np.random.default_rng(7)
    diffs, ratio = [], []
    for _ in range(100):
        Hr = random_homography(rng)
        s, d, _ = correspondences(Hr, 100, rng, noise=1.0)
        Ho, (Hc, _) = dlt(s, d), cv2.findHomography(s, d, 0)
        diffs.append(corner_error(Ho, Hc, 500))
        ratio.append(reprojection_errors(Ho, s, d).mean() / reprojection_errors(Hc, s, d).mean())
    checks["dlt_vs_cv2_findHomography_method0"] = dict(
        trials=100, median_corner_difference_px=float(np.median(diffs)),
        max_corner_difference_px=float(np.max(diffs)),
        mean_reprojection_error_ratio_ours_over_cv2_median=float(np.median(ratio)),
        mean_reprojection_error_ratio_ours_over_cv2_max=float(np.max(ratio)))


def fig04_warp_blend():
    img = skimage.data.camera()
    H = random_homography(np.random.default_rng(4), size=512, rho=40)
    ours, m = warp_perspective(img.astype(np.float64), H, img.shape)
    inner = m & (cv2.erode(m.astype(np.uint8), np.ones((3, 3))) > 0)
    # float input: OpenCV interpolates in floating point
    ref32 = cv2.warpPerspective(img.astype(np.float32), H, img.shape[::-1], flags=cv2.INTER_LINEAR)
    d32 = np.abs(ours - ref32)[inner]
    # uint8 input: OpenCV uses fixed-point weights (1/32 px steps) and rounds the output
    ref = cv2.warpPerspective(img, H, img.shape[::-1], flags=cv2.INTER_LINEAR).astype(np.float64)
    diff = np.abs(ours - ref)
    checks["warp_vs_cv2_warpPerspective"] = dict(
        pixels=int(inner.sum()),
        float32_input=dict(mean_abs_diff=float(d32.mean()), max_abs_diff=float(d32.max())),
        uint8_input=dict(mean_abs_diff=float(diff[inner].mean()), max_abs_diff=float(diff[inner].max()),
                         fraction_within_1_grey_level=float((diff[inner] <= 1.0).mean())))

    # blending: second view 25% brighter, as if its exposure were different
    A, B, Hab = make_pair(skimage.data.astronaut(), 3, size=256, overlap=0.6, rho=16)
    B = np.clip(B.astype(float) * 1.25, 0, 255)
    Hs = [np.eye(3), np.linalg.inv(Hab)]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax[0, 0].imshow(ours, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("ours: inverse mapping + bilinear", fontsize=10)
    ax[0, 1].imshow(ref, cmap="gray", vmin=0, vmax=255)
    ax[0, 1].set_title("cv2.warpPerspective (INTER_LINEAR, uint8)", fontsize=10)
    im = ax[0, 2].imshow(np.where(inner, diff, 0), cmap="magma", vmin=0, vmax=2)
    ax[0, 2].set_title(f"|difference| (grey levels): mean {diff[inner].mean():.3f}, "
                       f"max {diff[inner].max():.2f}", fontsize=10)
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)
    for a, mode in zip(ax[1], ["overwrite", "average", "feather"]):
        pano, cov = stitch([A.astype(float), B], Hs, blend=mode)
        a.imshow(np.clip(pano, 0, 255).astype(np.uint8))
        a.set_title(f"{mode} blending (right view 25% brighter)", fontsize=10)
    for a in ax.ravel():
        a.axis("off")
    save(fig, "04_warp_blend.png")


def fig05_point_level(exp):
    a = exp["point_level"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    ns = a["noise_sweep_median_corner_error"]
    sig = [float(s) for s in ns]
    for k, lab, c in [("dlt_unnormalised", "DLT, raw pixel coordinates", RED),
                      ("dlt_normalised", "DLT, Hartley-normalised (ours)", BLUE),
                      ("cv2_least_squares", "cv2.findHomography(method=0)", "#7f7f7f")]:
        ax[0].plot(sig, [ns[s][k] for s in ns], "o-", color=c, label=lab)
    ax[0].set_xlabel("noise on the matched points, sigma (px)")
    ax[0].set_ylabel("median corner error (px)")
    ax[0].set_title("Least squares, 50 points, no outliers (1000 px frame)", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    os_ = a["outlier_sweep"]
    eps = [float(e) for e in os_]
    for k, lab, c in [("dlt_all_points", "DLT on all points", RED),
                      ("ours_ransac", "our RANSAC", BLUE), ("cv2_ransac", "cv2 RANSAC", "#7f7f7f")]:
        ax[1].plot(eps, [os_[e][k]["median_error_all"] for e in os_], "o-", color=c, label=lab)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("outlier fraction")
    ax[1].set_ylabel("median corner error (px, log)")
    ax[1].set_title("Robust fit, 200 points, sigma = 1 px (500 px frame)", fontsize=10)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3, which="both")
    save(fig, "05_point_level.png")


def fig06_image_level(exp):
    sw = exp["image_level"]["sweeps"]
    titles = dict(noise_sigma="image noise sigma (grey levels)", overlap="overlap fraction",
                  rho="corner jitter rho (px), i.e. perspective strength",
                  rotation_deg="rotation of view B (degrees)")
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2), sharey=True)
    for a, (key, cond) in zip(ax, sw.items()):
        xs = [float(v) for v in cond]
        for m in ["ours", "ours_oriented", "orb", "sift"]:
            a.plot(xs, [100 * cond[v][m]["success_rate"] for v in cond], "o-",
                   color=COLORS[m], label=LABELS[m])
        a.set_xlabel(titles[key])
        a.grid(alpha=0.3)
    ax[0].set_ylabel(f"pairs registered (%), corner error < {exp['image_level']['success_px']:.0f} px")
    ax[0].legend(fontsize=8, loc="lower left")
    n = len(exp["image_level"]["images"]) * exp["image_level"]["seeds_per_image"]
    fig.suptitle(f"Registration success on {n} view pairs per point with a known homography "
                 "(one factor varied, others at the baseline)", fontsize=11)
    save(fig, "06_image_level.png")


def fig07_synthetic_panorama():
    src = skimage.data.coffee()
    views, H_true, (x0, y0) = make_strip(src, 11, n_views=3, size=256, overlap=0.5, rho=16)
    pair = [register(views[i], views[i + 1], "ours")["H"] for i in range(2)]
    H_est = chain_to_reference(pair, ref=1)
    out = {}
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35])
    for i, v in enumerate(views):
        a = fig.add_subplot(gs[0, i])
        a.imshow(v)
        a.set_title(f"view {i}" + (" (reference)" if i == 1 else ""), fontsize=10)
        a.axis("off")
    from warp import canvas_for
    for name, Hs in [("estimated", H_est), ("true", H_true)]:
        p, cov = stitch([v.astype(float) for v in views], Hs, blend="feather")
        # ground truth: the same canvas cut straight from the source image
        T, shape = canvas_for(views, Hs)
        T_src = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]) @ np.linalg.inv(T)
        gt, gt_ok = warp_perspective(src.astype(float), np.linalg.inv(T_src), shape)
        ok = cov & gt_ok
        mse = ((p - gt)[ok] ** 2).mean()
        out[name + "_H_psnr_db"] = float(10 * np.log10(255 ** 2 / mse))
        if name == "estimated":
            pano = p
    out["corner_error_px"] = [float(corner_error(H_est[i], H_true[i], 256)) for i in (0, 2)]
    checks["fig07_synthetic_panorama"] = out
    a = fig.add_subplot(gs[1, :])
    a.imshow(np.clip(pano, 0, 255).astype(np.uint8))
    a.set_title("panorama from the estimated homographies (feather blending); "
                f"PSNR vs ground truth {out.get('estimated_H_psnr_db', float('nan')):.1f} dB "
                f"(with the true homographies {out.get('true_H_psnr_db', float('nan')):.1f} dB)",
                fontsize=10)
    a.axis("off")
    save(fig, "07_synthetic_panorama.png")


def main():
    fig01_harris()
    fig02_matching()
    fig03_ransac()
    fig04_warp_blend()
    path = os.path.join(RES, "experiments.json")
    if os.path.exists(path):
        with open(path) as f:
            exp = json.load(f)
        fig05_point_level(exp)
        fig06_image_level(exp)
    else:
        print("results/experiments.json missing: run src/experiments.py for figures 05-06")
    fig07_synthetic_panorama()
    with open(os.path.join(RES, "checks.json"), "w") as f:
        json.dump(checks, f, indent=2)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
