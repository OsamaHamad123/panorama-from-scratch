"""Ground-truth experiments. Every number in the README comes from here.

    python src/experiments.py            # writes results/experiments.json

Part A (point level) isolates the estimators: synthetic correspondences of a
known homography with Gaussian noise and random outliers.
Part B (image level) runs whole pipelines on view pairs cut from scikit-image
sample images with known random homographies (see synthetic.py).
"""
import json
import os
import time

import cv2
import numpy as np
import skimage.data

from homography import (apply_h, dlt, dlt_matrix, normalisation_matrix,
                        ransac_homography, ransac_iterations)
from pipeline import register
from synthetic import corner_error, correspondences, make_pair, random_homography

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "experiments.json")

IMAGES = ["astronaut", "coffee", "rocket", "hubble_deep_field",
          "immunohistochemistry", "camera"]
SEEDS_PER_IMAGE = 10
SIZE = 256
SUCCESS_PX = 3.0
METHODS = ["ours", "ours_oriented", "orb", "sift"]
BASE = dict(overlap=0.7, rho=16.0, noise_sigma=0.0, rotation_deg=0.0)


def load(name):
    img = getattr(skimage.data, name)()
    if img.ndim == 2:
        img = np.dstack([img] * 3)
    return img[..., :3]


def summarise(errors):
    e = np.asarray(errors, float)
    ok = e < SUCCESS_PX
    return dict(n=int(len(e)), success_rate=float(ok.mean()),
                median_error_all=float(np.median(e)),
                median_error_success=float(np.median(e[ok])) if ok.any() else None,
                mean_error_success=float(e[ok].mean()) if ok.any() else None)


# --------------------------------------------------------------------------- #
# Part A: point-level
# --------------------------------------------------------------------------- #
def part_a(trials=100):
    rng = np.random.default_rng(0)
    frame = 1000.0
    noise_sweep = {}
    for sigma in [0.25, 0.5, 1.0, 2.0, 4.0]:
        rows = {"dlt_unnormalised": [], "dlt_normalised": [], "cv2_least_squares": []}
        for _ in range(trials):
            H = random_homography(rng, size=frame, rho=0.15 * frame)
            src, dst, _ = correspondences(H, 50, rng, size=frame, noise=sigma)
            rows["dlt_unnormalised"].append(corner_error(dlt(src, dst, False), H, frame))
            rows["dlt_normalised"].append(corner_error(dlt(src, dst, True), H, frame))
            Hcv, _ = cv2.findHomography(src, dst, 0)
            rows["cv2_least_squares"].append(corner_error(Hcv, H, frame))
        noise_sweep[str(sigma)] = {k: float(np.median(v)) for k, v in rows.items()}

    # condition number of A^T A with and without normalisation (one example)
    H = random_homography(np.random.default_rng(1), size=frame, rho=0.15 * frame)
    src, dst, _ = correspondences(H, 50, np.random.default_rng(2), size=frame, noise=1.0)
    A_raw = dlt_matrix(src, dst)
    A_n = dlt_matrix(apply_h(normalisation_matrix(src), src), apply_h(normalisation_matrix(dst), dst))
    cond = dict(unnormalised=float(np.linalg.cond(A_raw.T @ A_raw)),
                normalised=float(np.linalg.cond(A_n.T @ A_n)))

    outlier_sweep = {}
    for eps in [0.0, 0.2, 0.4, 0.6, 0.7, 0.8]:
        res = {"dlt_all_points": [], "ours_ransac": [], "cv2_ransac": []}
        prec, rec, iters, t_ours, t_cv = [], [], [], [], []
        for _ in range(trials):
            H = random_homography(rng, size=500.0, rho=60.0)
            src, dst, inl = correspondences(H, 200, rng, size=500.0, noise=1.0,
                                            outlier_fraction=eps)
            res["dlt_all_points"].append(corner_error(dlt(src, dst), H, 500))
            t = time.perf_counter()
            He, mask, it = ransac_homography(src, dst, threshold=3.0, rng=rng)
            t_ours.append(time.perf_counter() - t)
            res["ours_ransac"].append(corner_error(He, H, 500))
            iters.append(it)
            if mask.any():
                prec.append((mask & inl).sum() / mask.sum())
                rec.append((mask & inl).sum() / inl.sum())
            t = time.perf_counter()
            Hcv, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
            t_cv.append(time.perf_counter() - t)
            res["cv2_ransac"].append(corner_error(Hcv, H, 500))
        entry = {k: summarise(v) for k, v in res.items()}
        entry["ours_inlier_precision_mean"] = float(np.mean(prec))
        entry["ours_inlier_recall_mean"] = float(np.mean(rec))
        entry["ours_samples_median"] = float(np.median(iters))
        entry["samples_formula_at_true_ratio"] = ransac_iterations(1 - eps, 0.995) if eps < 1 else None
        entry["ours_time_ms_median"] = 1000 * float(np.median(t_ours))
        entry["cv2_time_ms_median"] = 1000 * float(np.median(t_cv))
        outlier_sweep[str(eps)] = entry
    return dict(trials=trials, success_px=SUCCESS_PX,
                noise_sweep_median_corner_error=noise_sweep,
                condition_number_AtA=cond, outlier_sweep=outlier_sweep)


# --------------------------------------------------------------------------- #
# Part B: image level
# --------------------------------------------------------------------------- #
def run_condition(sources, methods, **cond):
    per_method = {m: dict(err=[], matches=[], inlier_ratio=[], match_precision=[],
                          time=[], per_image={}) for m in methods}
    params = {**BASE, **cond}
    for name, src in sources.items():
        for seed in range(SEEDS_PER_IMAGE):
            A, B, H = make_pair(src, 1000 * IMAGES.index(name) + seed, size=SIZE, **params)
            for m in methods:
                kw = {}
                if m.startswith("ours:"):          # ablations, e.g. "ours:no_ratio"
                    variant = m.split(":")[1]
                    kw = dict(no_ratio=dict(ratio=None), no_mutual=dict(mutual=False),
                              no_ratio_no_mutual=dict(ratio=None, mutual=False))[variant]
                    method = "ours"
                else:
                    method = m
                t = time.perf_counter()
                r = register(A, B, method, **kw)
                dt = time.perf_counter() - t
                e = corner_error(r["H"], H, SIZE)
                d = per_method[m]
                d["err"].append(e)
                d["time"].append(dt)
                d["per_image"].setdefault(name, []).append(e)
                n = len(r["pa"])
                d["matches"].append(n)
                if n:
                    good = np.sqrt(((apply_h(H, r["pa"]) - r["pb"]) ** 2).sum(1)) < SUCCESS_PX
                    d["match_precision"].append(good.mean())
                    d["inlier_ratio"].append(r["inliers"].mean() if len(r["inliers"]) else 0.0)
    out = {}
    for m, d in per_method.items():
        s = summarise(d["err"])
        s.update(median_matches=float(np.median(d["matches"])),
                 mean_match_precision=float(np.mean(d["match_precision"])) if d["match_precision"] else None,
                 median_ransac_inlier_ratio=float(np.median(d["inlier_ratio"])) if d["inlier_ratio"] else None,
                 median_time_ms=1000 * float(np.median(d["time"])),
                 success_by_image={k: float((np.asarray(v) < SUCCESS_PX).mean())
                                   for k, v in d["per_image"].items()})
        out[m] = s
    return out


def part_b():
    sources = {n: load(n) for n in IMAGES}
    res = dict(images=IMAGES, seeds_per_image=SEEDS_PER_IMAGE, view_size=SIZE,
               success_px=SUCCESS_PX, base_condition=BASE)
    res["baseline"] = run_condition(sources, METHODS + ["ours:no_ratio", "ours:no_mutual",
                                                       "ours:no_ratio_no_mutual"])
    sweeps = dict(noise_sigma=[0.0, 5.0, 10.0, 20.0],
                  overlap=[0.9, 0.7, 0.5, 0.3],
                  rho=[8.0, 16.0, 32.0, 48.0],
                  rotation_deg=[0.0, 10.0, 20.0, 45.0, 90.0])
    res["sweeps"] = {}
    for key, values in sweeps.items():
        res["sweeps"][key] = {}
        for v in values:
            print(f"  {key} = {v}", flush=True)
            res["sweeps"][key][str(v)] = run_condition(sources, METHODS, **{key: v})
    return res


def main():
    t0 = time.time()
    print("part A (point level)", flush=True)
    a = part_a()
    print("part B (image level)", flush=True)
    b = part_b()
    out = dict(point_level=a, image_level=b, runtime_s=round(time.time() - t0, 1),
               versions=dict(numpy=np.__version__, opencv=cv2.__version__))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", OUT, "in", out["runtime_s"], "s")


if __name__ == "__main__":
    main()
