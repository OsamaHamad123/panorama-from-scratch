# Panorama from Scratch

**Corners, matching, homographies, RANSAC and warping in NumPy, measured against a known ground truth**

[![tests](https://github.com/OsamaHamad123/panorama-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/OsamaHamad123/panorama-from-scratch/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue)
![numpy](https://img.shields.io/badge/core-NumPy%20only-informational)

Two photos of the same scene, taken by a camera that only rotates (or of a flat scene), are related by a **homography**: a 3×3 matrix that maps every pixel of one photo to the other. Stitching a panorama means finding that matrix from the images alone. This project builds every step myself, checks each against OpenCV, and then measures the whole pipeline on image pairs whose true homography is known.

| Step | Module | From scratch | Checked against |
|---|---|---|---|
| **1. Corners** | `features.py` | Harris response, non-maximum suppression, sub-pixel peaks, ANMS | `cv2.cornerHarris`, OpenCV SIFT / ORB |
| **2. Descriptors** | `features.py` | MOPS-style normalised 8×8 patches, optional orientation | invariance tests |
| **3. Matching** | `matching.py` | nearest neighbour, Lowe ratio test, mutual check | hand-worked cases |
| **4. Homography** | `homography.py` | normalised DLT (Hartley), RANSAC with adaptive sample count | `cv2.findHomography` (least squares and RANSAC) |
| **5. Warping and blending** | `warp.py` | inverse mapping, bilinear interpolation, feather blending | `cv2.warpPerspective` |
| **6. Evaluation** | `synthetic.py`, `experiments.py` | view pairs with known homographies, corner error | OpenCV ORB / SIFT pipelines |

This is the second project of a series on classical image processing; the first is [stain-shift-pathology](https://github.com/OsamaHamad123/stain-shift-pathology) (filtering, Fourier, morphology, colour). Every number below was produced by the scripts in this repository and is saved in [`results/`](results); nothing is projected.

---

## Highlights

- **Every step is my own NumPy code**, checked against OpenCV by **28 unit tests** that run on every push.
- **Exact or numerically exact agreement**: Sobel gradients identical to `cv2.Sobel`; the Harris response equals `cv2.cornerHarris` to 2.0e-7 of its maximum (after OpenCV's derivative scaling); the warp equals `cv2.warpPerspective` to 2.0e-5 grey levels on float images.
- **On 60 image pairs with a known homography**, my pipeline registers **93%** to within 3 px (median corner error **0.31 px**), OpenCV SIFT 95% (0.21 px), OpenCV ORB 60% (1.24 px).
- **RANSAC holds up to 70% outliers** with every trial correct (100 of 100) and still registers 96 of 100 at 80% outliers, like `cv2.findHomography`. A plain least-squares fit is off by about 59 px with only 20% outliers.
- **On real handheld photos** (Arches National Park, CC BY 4.0) the same code stitches a three-photo panorama, with 93% and 97% of matches kept as RANSAC inliers.
- **Failure cases are reported, not hidden**: without an orientation the patch descriptor fails completely at 45° of rotation (0 of 60 pairs) while the oriented version keeps 92%; a mostly-sky image (`rocket`) defeats every method in some pairs; and at 30% overlap my detector falls well behind SIFT (53% vs 70%).

---

## The pipeline, step by step

All figures come from `python src/figures.py`; agreement numbers are in [`results/checks.json`](results/checks.json).

### 1. Harris corners

At a corner, moving a small window in any direction changes the image; on an edge only one direction does. Harris measures this with the structure tensor **M** = Σ w · [Ix², IxIy; IxIy, Iy²] (Sobel derivatives after a σ = 1 blur, summed with a Gaussian window of σ = 2) and the response **R = det M − k (trace M)²**, k = 0.04: positive at corners, negative on edges, near zero in flat regions (a unit test checks all three signs on a white square). Corners are the local maxima of R in a 7×7 window above 0.001 · max R, refined to sub-pixel accuracy by fitting a parabola through R in x and in y.

Taking the 300 strongest maxima clusters corners on the most textured regions (the badge, the flag). **Adaptive non-maximal suppression** (Brown et al. 2005) keeps the points that are strongest within the largest radius, which spreads them over the image and gives the homography fit a better spread of points. SIFT (right) also finds the scale of each keypoint; Harris does not.

![Harris corners](results/figures/01_harris.png)

### 2–3. Descriptors and matching

Each corner is described by an 8×8 grid sampled every 4 px (a 32×32 window) from a blurred copy of the image (σ = 2, to avoid aliasing when sub-sampling), then normalised to zero mean and unit standard deviation, so a brightness/contrast change a·I + b leaves it unchanged (largest change in the test: 2.0e-14). With `oriented=True` the grid is first rotated to the dominant gradient direction at the corner (MOPS; Brown, Szeliski & Winder 2005).

Matching keeps a nearest neighbour only if it is clearly closer than the second nearest (**Lowe's ratio test**, 0.8) and if the match is **mutual**. On the pair below (116 and 111 corners), plain nearest neighbour gives 116 matches of which 60 are correct under the true homography; the ratio test keeps 65 (60 correct) and the mutual check 62 (60 correct).

![Matching](results/figures/02_matching.png)

### 4. Homography: normalised DLT and RANSAC

Each correspondence (x, y) → (u, v) gives two linear equations in the nine entries of H, so A h = 0 with A of size 2N × 9. The **Direct Linear Transform** takes h as the right singular vector of A with the smallest singular value (least squares under ‖h‖ = 1). Before solving, both point sets are **Hartley-normalised** (centroid at the origin, mean distance √2), and the result is mapped back with H = T₂⁻¹ Hₙ T₁.

**RANSAC** (Fischler & Bolles 1981) fits H to random 4-point samples, skips samples with three collinear points, counts correspondences with reprojection error below 3 px, keeps the largest consensus set, and stops after N = log(1 − p) / log(1 − w⁴) samples (p = 0.995, w = best inlier ratio so far). The winner is re-fitted on all its inliers.

Below, RANSAC is given all 116 raw nearest-neighbour matches (no ratio test, so about half are wrong). It keeps 61 inliers, 60 of which are truly correct, after drawing 72 samples; the estimated homography puts view A's corners 0.91 px from where the true homography puts them.

![RANSAC](results/figures/03_ransac.png)

| Check (100 random homographies, 100 points, σ = 1 px) | Result |
|---|---|
| Normalised DLT vs `cv2.findHomography(method=0)` (DLT + Levenberg–Marquardt) | corners differ by a median of 0.035 px (max 0.13 px) |
| Mean reprojection error, ours / OpenCV | median ratio 1.0002, worst 1.002 (OpenCV's extra non-linear refinement gains at most 0.2%) |

### 5. Warping and blending

Warping uses **inverse mapping**: every output pixel asks where it comes from, H⁻¹ [u, v, 1]ᵀ, and reads that point with **bilinear interpolation** (forward mapping would leave holes). On float images this matches `cv2.warpPerspective` to 2.0e-5 grey levels. On 8-bit images OpenCV quantises the interpolation weights to 1/32 px and rounds the result, so the two differ by 0.23 grey levels on average and by at most 0.50.

For blending, the second view below was made 25% brighter, as if its exposure differed. Overwriting leaves a hard seam and plain averaging leaves a step where each image ends; **feather blending** weights every pixel by its distance to the border of its own image, so the transition is gradual.

![Warping and blending](results/figures/04_warp_blend.png)

---

## Evaluation against a known homography

Real photo pairs have no ground truth, so the evaluation cuts views from one larger image (`src/synthetic.py`, after DeTone et al. 2016): view A is a 256×256 crop; view B is the neighbouring quadrilateral, shifted by (1 − overlap) · 256 px, optionally rotated, with each corner moved by a random offset in [−ρ, ρ], and warped to 256×256 by OpenCV (not by the code under test). The true homography A → B is therefore known exactly. The error measure is the **corner error**: the mean distance between A's four corners mapped by the estimated and by the true homography. A pair counts as registered if it is below 3 px. All numbers: `python src/experiments.py` → [`results/experiments.json`](results/experiments.json).

### A. The estimators alone (synthetic point sets, 100 trials per point)

![Point-level experiments](results/figures/05_point_level.png)

**Least squares (left).** In double precision, Hartley normalisation makes no difference at low noise (σ = 0.25 px: 0.171 vs 0.171 px median corner error) but helps as noise grows (σ = 4 px: 2.78 px normalised vs 3.67 px raw). The reason is conditioning: AᵀA has a condition number of 5.4e15 in raw pixel coordinates and 4.9e5 after normalisation.

**Outliers (right, 200 points, σ = 1 px).** Plain DLT on all points fails as soon as there are outliers (median corner error 59 px at 20%). RANSAC stays accurate:

| Outlier fraction | 0 | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|
| Our RANSAC: registered / median corner error | 100% / 0.32 px | 100% / 0.37 | 100% / 0.42 | 100% / 0.56 | 100% / 0.62 | 96% / 0.82 |
| `cv2` RANSAC: registered / median corner error | 100% / 0.67 px | 100% / 0.60 | 100% / 0.60 | 100% / 0.71 | 100% / 0.70 | 96% / 1.06 |
| Our inlier precision / recall | 1.000 / 0.987 | 1.000 / 0.990 | 1.000 / 0.987 | 1.000 / 0.988 | 1.000 / 0.988 | 0.997 / 0.961 |
| Our samples drawn (median) vs formula at the true inlier ratio | 10 vs 1 | 25 vs 11 | 83 vs 39 | 419 vs 205 | 1468 vs 652 | 5000 (cap) vs 3309 |
| Time per fit, ours / OpenCV (median) | 10 / 0.5 ms | 16 / 1.0 ms | 33 / 2.6 ms | 113 / 9.9 ms | 407 / 34 ms | 1287 / 71 ms |

Two things I did not expect. My RANSAC draws about twice as many samples as the formula predicts: the formula uses the true inlier ratio, but the adaptive count only shrinks as larger consensus sets are found, and with σ = 1 px noise a few true inliers fall outside the 3 px threshold. And its final homography is closer to the truth than OpenCV's here (0.32 vs 0.67 px with no outliers); I have not established why, so I report it without a claim. OpenCV is 11–20× faster.

### B. Whole pipelines on images (6 images × 10 pairs = 60 pairs per point)

Images: `astronaut`, `coffee`, `rocket`, `hubble_deep_field`, `immunohistochemistry`, `camera` from scikit-image. Baseline: 70% overlap, ρ = 16 px, no noise, no rotation. OpenCV pipelines use their default detector settings with 500 features, a brute-force kNN matcher, ratio 0.75 (SIFT) or 0.8 (ORB), and `cv2.findHomography(RANSAC, 3 px)`. Mine use 500 Harris corners, ratio 0.8, the mutual check and my RANSAC with the same 3 px threshold.

| Baseline | Registered | Median corner error (registered pairs) | Matches (median) | Correct matches (mean) | Time per pair (median) |
|---|---|---|---|---|---|
| **Ours** (Harris + patches) | **93%** | **0.31 px** | 53.5 | 97.0% | 84 ms |
| Ours + orientation | 93% | 0.32 px | 43.5 | 96.7% | 97 ms |
| OpenCV ORB | 60% | 1.24 px | 126 | 88.7% | 8 ms |
| OpenCV SIFT | 95% | 0.21 px | 104 | 93.3% | 35 ms |

Each factor varied in turn (others at the baseline):

![Image-level experiments](results/figures/06_image_level.png)

| Factor | Value | Ours | Ours + orientation | ORB | SIFT |
|---|---|---|---|---|---|
| Image noise σ (grey levels) | 0 / 5 / 10 / 20 | 93 / 90 / 88 / 83% | 93 / 90 / 88 / 78% | 60 / 50 / 43 / 27% | 95 / 90 / 85 / 78% |
| Overlap | 0.9 / 0.7 / 0.5 / 0.3 | 97 / 93 / 83 / 53% | 95 / 93 / 80 / 53% | 77 / 60 / 30 / 0% | 97 / 95 / 87 / 70% |
| Corner jitter ρ (px) | 8 / 16 / 32 / 48 | 92 / 93 / 90 / 82% | 92 / 93 / 87 / 77% | 63 / 60 / 52 / 42% | 97 / 95 / 90 / 85% |
| Rotation (degrees) | 0 / 10 / 20 / 45 / 90 | 93 / 95 / 63 / **0 / 0%** | 93 / 93 / 92 / 92 / 93% | 60 / 55 / 53 / 45 / 57% | 95 / 97 / 95 / 97 / 97% |

**Ablation: is the matching filter needed?** At the baseline, removing the ratio test and mutual check does not change how many pairs are registered (93% either way), because RANSAC removes the wrong matches. It does change what RANSAC has to deal with: the fraction of correct matches falls from 97.0% to 60.5% and the RANSAC inlier ratio from 0.98 to 0.59, which by the sample-count formula above means many more samples.

### Failure cases and what they show

1. **Rotation without orientation.** The unoriented patch is compared pixel by pixel, so at 20° only 63% of pairs register and at 45° none do. Rotating the sampling grid to the gradient direction recovers 92–93% at every angle. ORB and SIFT both compute orientations too.
2. **Little overlap.** At 30% overlap my pipeline registers 53% of pairs against SIFT's 70%. Fewer corners fall in the shared region, and Harris keeps only one scale.
3. **Texture-poor images.** On `rocket` (mostly sky) only 6 of 10 baseline pairs register with my pipeline, 7 with SIFT and none with ORB.
4. **ORB with default settings** is the weakest method here (60% at the baseline). I used the defaults and did not tune it, so this says more about the defaults on 256×256 views than about ORB in general.

### Panorama of three views (synthetic, with ground truth)

Three overlapping views of `coffee` (50% overlap, perspective jitter), registered pairwise with my pipeline, chained to the middle view and feather-blended. Compared with the same area cut straight from the source image, the panorama has a PSNR of **25.4 dB**; with the true homographies the same warping and blending give 34.1 dB (the remaining loss is interpolation blur). The two estimated homographies have corner errors of 2.99 and 2.05 px, larger than the median pair at the baseline because the overlap here is only 50%.

![Synthetic panorama](results/figures/07_synthetic_panorama.png)

### Real photos (qualitative, no ground truth)

Three handheld photos from Arches National Park, Utah, by Joshua D. Warner (CC BY 4.0, from the [scikit-image tutorials](https://github.com/scikit-image/skimage-tutorials/tree/main/images/pano), files `JDW_9518`–`JDW_9520`), resized to 640 px wide. Each pair is registered with my pipeline (1,000 Harris corners) and, for comparison, with OpenCV SIFT. Both are chained to the middle photo and stitched with the same warp and feather blending. Numbers from `python src/real_panorama.py`, saved in [`results/real_panorama.json`](results/real_panorama.json):

| Pair | Ours: inliers / matches | Ours: mean inlier reprojection error | SIFT: inliers / matches | SIFT: mean inlier reprojection error |
|---|---|---|---|---|
| photo 0 → 1 | 285 / 308 (93%) | 0.54 px | 371 / 375 (99%) | 0.25 px |
| photo 1 → 2 | 293 / 303 (97%) | 0.72 px | 306 / 308 (99%) | 0.31 px |

Both panoramas line up the rock edges with no visible double edges. What remains visible is **brightness**: the photos were exposed slightly differently, and there are steps in the sky where one photo takes over from the next. Feather blending only softens such steps; gain compensation (Brown & Lowe 2007) would remove them. Reprojection error on inliers is not accuracy against ground truth: it only measures how well the matches agree with the fitted homography.

![Real panorama](results/figures/08_real_panorama.png)

---

## What this project taught me

1. **A homography has 8 degrees of freedom and needs care with units.** The DLT equations mix numbers of size 1 and 10⁶; normalising the points is what makes the least-squares problem well conditioned.
2. **Matching filters and RANSAC are two different safety nets.** On these pairs RANSAC alone was enough to get the right answer, but the ratio test and mutual check are what keep the outlier fraction, and so the RANSAC cost, low.
3. **Invariance has to be built in.** A patch descriptor is only as invariant as what it normalises: brightness and contrast (by construction), rotation (only with an orientation), scale (not at all, here).
4. **Matching a library means matching its conventions**: OpenCV scales Sobel derivatives inside `cornerHarris`, and interpolates 8-bit images with fixed-point weights.

---

## Repository layout

```
src/
  filters.py        grey conversion, separable Gaussian, Sobel, box and max filters
  features.py       Harris, NMS, sub-pixel peaks, ANMS, bilinear sampling, MOPS-style descriptors
  matching.py       nearest neighbour, ratio test, mutual check
  homography.py     Hartley normalisation, DLT, reprojection error, RANSAC
  warp.py           inverse-mapping warp, feather weights, canvas, stitching
  synthetic.py      view pairs / strips with known homographies, corner error
  pipeline.py       our pipeline and the OpenCV ORB / SIFT baselines
  experiments.py    parts A and B of the evaluation -> results/experiments.json
  figures.py        figures 01-07 -> results/figures, results/checks.json
  real_panorama.py  panorama from real photos -> figure 08, results/real_panorama.json
tests/
  test_panorama.py  28 tests: hand-worked cases and comparisons with OpenCV
results/
  figures/          all figures in this README
  *.json            every number quoted in this README
```

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q tests           # 28 tests, about 3 s
python src/experiments.py           # parts A and B, about 8 min on a laptop CPU
python src/figures.py               # figures 01-07, about 10 s

# real photos (CC BY 4.0, Joshua D. Warner, via the scikit-image tutorials), figure 08
mkdir -p data/real/arches
for f in JDW_9518 JDW_9519 JDW_9520; do
  curl -L -o data/real/arches/$f.jpg "https://raw.githubusercontent.com/scikit-image/skimage-tutorials/main/images/pano/$f.jpg"
done
python src/real_panorama.py data/real/arches/JDW_9518.jpg data/real/arches/JDW_9519.jpg data/real/arches/JDW_9520.jpg
```

Figures 01–07 need only the sample images that ship with scikit-image; figure 08 needs the three photos downloaded above (not stored in this repository). Run on Python 3.14 (Windows laptop, NumPy 2.5, OpenCV 5.1); CI runs the tests on 3.12 and 3.14. Dependencies: NumPy, OpenCV (headless, for comparison and for rendering the ground-truth views), scikit-image (sample images), Matplotlib, pytest.

## Limitations

- **Single scale.** Harris and the patch descriptor assume both views have about the same scale; there is no scale-space search as in SIFT.
- **Planar homography only.** No cylindrical or spherical projection, so wide panoramas stretch at the ends; no lens-distortion model.
- **No non-linear refinement or bundle adjustment.** H is the DLT fit on the RANSAC inliers; multi-image panoramas chain pairwise homographies, so errors accumulate.
- **Simple blending.** Feather blending, no gain compensation, seam finding or multi-band blending, so exposure differences and small misalignments can still show.
- **Synthetic ground truth.** The test views have no parallax, lighting change, motion blur or lens distortion, and view B is resampled once by bilinear interpolation. The numbers measure the geometry, not robustness to real capture conditions.
- **Speed.** The NumPy code favours clarity: about 2.5× slower than OpenCV SIFT and 10× slower than ORB per pair, and RANSAC is 11–20× slower than OpenCV's.

## References

1. C. Harris, M. Stephens. A combined corner and edge detector. *Alvey Vision Conference*, 1988.
2. M. Brown, R. Szeliski, S. Winder. Multi-image matching using multi-scale oriented patches. *IEEE CVPR*, 2005. (MOPS descriptors, ANMS.)
3. D. G. Lowe. Distinctive image features from scale-invariant keypoints. *IJCV*, 60(2), 2004. (SIFT, ratio test.)
4. E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: an efficient alternative to SIFT or SURF. *ICCV*, 2011.
5. R. Hartley. In defense of the eight-point algorithm. *IEEE TPAMI*, 19(6), 1997. (Normalisation.)
6. R. Hartley, A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004. (DLT, RANSAC sample count.)
7. M. A. Fischler, R. C. Bolles. Random sample consensus. *Communications of the ACM*, 24(6), 1981.
8. M. Brown, D. G. Lowe. Automatic panoramic image stitching using invariant features. *IJCV*, 74(1), 2007.
9. D. DeTone, T. Malisiewicz, A. Rabinovich. Deep image homography estimation. *arXiv:1606.03798*, 2016. (Corner-perturbation generator for ground-truth pairs.)
10. J. D. Warner. Arches National Park photographs (`JDW_9518`–`JDW_9520`), CC BY 4.0, in the scikit-image tutorials repository, 2014. (Real photos in figure 08.)
11. R. Szeliski. *Computer Vision: Algorithms and Applications*, 2nd ed. Springer, 2022.

## Author

**Osama Shurrab** · BSc Mobile Computing, Islamic University of Gaza · [GitHub](https://github.com/OsamaHamad123)

Released under the [MIT License](LICENSE).
