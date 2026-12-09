"""Qualitative panorama from real overlapping photos (no ground truth).

    python src/real_panorama.py data/real/1.jpg data/real/2.jpg data/real/3.jpg

Photos must be given left to right, each overlapping the next. They are
resized to ``--width`` px, registered pairwise with our pipeline (and with
OpenCV SIFT for comparison), chained to the middle photo and feather-blended.
Writes results/figures/08_real_panorama.png and results/real_panorama.json.
"""
import argparse
import json
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from homography import reprojection_errors  # noqa: E402
from pipeline import chain_to_reference, register  # noqa: E402
from warp import stitch  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def load(path, width):
    img = cv2.imread(path, cv2.IMREAD_COLOR)            # applies EXIF rotation
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    s = width / img.shape[1]
    return cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--max-points", type=int, default=1000)
    args = ap.parse_args()
    imgs = [load(p, args.width) for p in args.images]
    ref = len(imgs) // 2
    report = dict(images=[os.path.basename(p) for p in args.images], width=args.width, pairs=[])
    panos = {}
    for method in ["ours", "sift"]:
        pair_H = []
        for i in range(len(imgs) - 1):
            r = register(imgs[i], imgs[i + 1], method, max_points=args.max_points)
            if r["H"] is None:
                raise RuntimeError(f"{method}: could not register photo {i} to {i + 1}")
            inl = r["inliers"]
            err = reprojection_errors(r["H"], r["pa"][inl], r["pb"][inl])
            report["pairs"].append(dict(method=method, pair=[i, i + 1], matches=int(len(inl)),
                                        inliers=int(inl.sum()),
                                        inlier_ratio=float(inl.mean()),
                                        mean_inlier_reprojection_px=float(err.mean())))
            pair_H.append(r["H"])
        Hs = chain_to_reference(pair_H, ref)
        panos[method], _ = stitch([im.astype(float) for im in imgs], Hs, blend="feather")

    n = len(imgs)
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, n, height_ratios=[0.8, 1.2, 1.2])
    for i, im in enumerate(imgs):
        a = fig.add_subplot(gs[0, i])
        a.imshow(im)
        a.set_title(f"photo {i}", fontsize=10)
        a.axis("off")
    for row, method in [(1, "ours"), (2, "sift")]:
        a = fig.add_subplot(gs[row, :])
        a.imshow(np.clip(panos[method], 0, 255).astype(np.uint8))
        prs = [p for p in report["pairs"] if p["method"] == method]
        txt = ", ".join(f"{p['inliers']}/{p['matches']} inliers" for p in prs)
        a.set_title(("ours (Harris + patches + our RANSAC + our warp)" if method == "ours"
                     else "OpenCV SIFT + cv2 RANSAC, same warp and blending")
                    + f": {txt}", fontsize=10)
        a.axis("off")
    os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "results", "figures", "08_real_panorama.png"),
                dpi=110, bbox_inches="tight")
    with open(os.path.join(ROOT, "results", "real_panorama.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
