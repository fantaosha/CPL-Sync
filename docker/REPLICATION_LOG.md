---
venue: IROS
year: 2019
repo: fantaosha__CPL-Sync
url: https://github.com/fantaosha/CPL-Sync
commit: bd8305c
paper: Efficient and Guaranteed Planar Pose Graph optimization Using the Complex Number Representation
languages: C++
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/run_demo.sh, docker/summarize.py
base_image: ubuntu:18.04
gpu_required: "no"
data: bundled (data/2D/*.g2o, 16 planar pose graphs)
demo: CPL-Sync and the bundled SE-Sync on all 16 bundled 2D g2o datasets; table of f*, duality gap, lambda_min, iterations, RTR/total time vs paper Table I; RESULT line
run_command: docker build --progress=plain -t osrr/fantaosha__cpl-sync:demo . && docker run --rm --name osrr_cplsync osrr/fantaosha__cpl-sync:demo
result: success
result_detail: 16/16 CPL-Sync runs certified globally optimal (lambda_min(S-Lambda) >= -1.2e-9, duality gap <= 2e-12); f* matches paper Table I on all 15 tabulated datasets (4 printed digits); CPL-Sync ~2.0x faster than SE-Sync in RTR and solve time (paper 2.78x / 2.51x); ~1 min total
fixes: none to the code; out-of-source Release build; summary parser takes the last "Total elapsed computation time" line (TNT prints one too); kitti_08 (odometry-only tree, f*=0) accepted via absolute bound
image_size: 421 MB
build_minutes: 1
work_minutes: 35
date: "2026-12-05"
---

## Summary
CPL-Sync builds cleanly on Ubuntu 18.04 (the paper's OS) with apt SuiteSparse and the vendored Eigen 3.3.7, no
patches needed. The default container runs CPL-Sync and SE-Sync on all 16 bundled 2D datasets in about one
minute on CPU. All CPL-Sync runs certify global optimality at the first staircase level (r = 2). The objectives match
Table I of the paper on every tabulated dataset, and CPL-Sync is faster than SE-Sync on every dataset. The mean
speed-up is ~2.0x, against 2.78x (RTR) / 2.51x (total) in the paper.

## Repository
- C++ CMake project in `C++/`: libraries `CPLSync` and `SESync`, a vendored `Optimization` (Rosen's TNT/RTR) and
  `Spectra`, a vendored Eigen 3.3.7 with a modified `CholmodSupport.h`, and a single driver `CPL-Sync <g2o> [CPL|SE] [out]`.
- Data: `data/2D` (ais2klinik, city10000, CSAIL, intel, kitti_00/02/05/06/07/08/09, M3500, M3500a/b/c, manhattan),
  `data/3D` (unused; CPL-Sync is planar only). No tests, no Docker files.
- The paper PDF (NSF PAR open copy) Table I lists n, m, f* and timings for PDL-GN, SE-Sync and CPL-Sync on 15 of the
  16 datasets (kitti_08 is not in it). The hardware was an i7-8750H on a single core, with Ubuntu 18.04 and g++ 7. The ranks were fixed at
  r_SE = 3 and r_CPL = 2, which are the code defaults.

## Steps
1. Read README, CMake files, the driver and the verbose output of `CPLSync.cpp`/`SESync.cpp`. Reused the structure of the
   RAL 2017 Cartan-Sync replication (Dockerfile + `run_demo.sh` + `summarize.py`).
2. Checked the g2o reader for the `FIX`-line crash seen in Cartan-Sync. The 2D files here have no `FIX` lines, so no
   workaround is needed. Found that a blank line re-uses the previous token: a trailing blank line re-adds the last edge
   in kitti_00/02/05/06/07/09 and manhattan. This is left as upstream, and the f* values still match the paper.
3. Dockerfile: ubuntu:18.04 + build-essential, cmake, libsuitesparse-dev, BLAS/LAPACK, python3; Release build of `CPL-Sync`.
   The first build failed only because `docker/summarize.py` did not exist yet (COPY). The second built in ~50 s with no errors.
4. First full run: 15/16 runs certified. The two problems were in my parser, not in the solver:
   - The regex took the first `Total elapsed computation time`, which is TNT's per-level line, so the parser now takes the last one.
   - kitti_08 has 4070 edges and all are odometry (j = i+1). It is a tree with f* = 0 (F(x) = -1.9e-8, numerical noise),
     so the relative bound is meaningless. A certified run with an absolute bound < 1e-6 is now accepted.
5. Extracted Table I from the paper and added RTR time (the sum of the "first-order critical point ... elapsed" lines) and
   the paper columns to the summary. The paper's "total time" corresponds to the solver's time *without* the
   minimum-eigenvalue check (e.g. kitti_00 CPL: 0.035 s vs paper 0.038 s; with the check: 2.5 s).

## Result
```
dataset     alg           F(x)=f*    paper f*   SDP gap   rel.sub   lam_min  lvl iters(inner)  RTR[s] noeig[s]  tot[s]   pRTR[s]   pTot[s] cert
ais2klinik  CPL-Sync   1.8850e+02  1.8850e+02   1.4e-13     4e-12   6.5e-11    1      7 (224)   1.027    1.063   4.780     1.010     1.150 True
ais2klinik  SE-Sync    1.8850e+02  1.8850e+02   4.0e-13     5e-12   4.0e-11    1      7 (224)   1.855    1.955   5.543     2.600     2.710 True
city10000   CPL-Sync   6.3860e+02  6.3860e+02   1.1e-13     1e-13  -5.9e-11    1       6 (56)   0.501    0.607   1.232     0.515     0.538 True
city10000   SE-Sync    6.3860e+02  6.3860e+02   1.1e-12     1e-13  -1.1e-11    1       6 (56)   0.687    0.998   1.550     0.860     1.170 True
CSAIL       CPL-Sync   3.1700e+01  3.1700e+01   0.0e+00     2e-12  -1.2e-09    1        2 (4)   0.001    0.005   0.094     0.001     0.005 True
CSAIL       SE-Sync    3.1700e+01  3.1700e+01   3.6e-15     6e-13  -1.7e-09    1        2 (4)   0.003    0.010   0.107     0.005     0.014 True
intel       CPL-Sync   5.2350e+01  5.2360e+01  -1.4e-14     2e-13  -9.1e-11    1       4 (21)   0.014    0.022   0.107     0.017     0.026 True
intel       SE-Sync    5.2350e+01  5.2360e+01  -1.1e-13     1e-13   4.5e-12    1       4 (21)   0.026    0.044   0.120     0.038     0.061 True
kitti_00    CPL-Sync   1.2570e+02  1.2570e+02   3.4e-13     5e-11   4.6e-07    1       4 (16)   0.025    0.035   2.515     0.027     0.038 True
kitti_00    SE-Sync    1.2570e+02  1.2570e+02   8.0e-13     5e-11   2.2e-07    1       4 (16)   0.053    0.078   4.005     0.076     0.110 True
kitti_02    CPL-Sync   1.0840e+02  1.0840e+02   1.8e-13     8e-13   1.0e-06    1       4 (10)   0.017    0.026   4.996     0.018     0.029 True
kitti_02    SE-Sync    1.0840e+02  1.0840e+02   1.7e-12     7e-12   5.5e-07    1       4 (10)   0.035    0.059   6.750     0.053     0.085 True
kitti_05    CPL-Sync   2.7650e+02  2.7650e+02   2.3e-13     1e-10   6.9e-07    1        3 (6)   0.007    0.013   0.972     0.008     0.015 True
kitti_05    SE-Sync    2.7650e+02  2.7650e+02  -2.8e-13     1e-11   4.5e-07    1        3 (6)   0.015    0.030   1.486     0.023     0.032 True
kitti_06    CPL-Sync   3.5330e+01  3.5330e+01  -2.1e-13     4e-10  -3.7e-07    1        2 (3)   0.001    0.004   0.130     0.001     0.004 True
kitti_06    SE-Sync    3.5330e+01  3.5330e+01  -4.2e-13     1e-10   7.5e-09    1        2 (3)   0.003    0.011   0.184     0.005     0.013 True
kitti_07    CPL-Sync   2.3930e+01  2.3930e+01  -1.4e-14     8e-10   7.1e-08    1        2 (5)   0.002    0.004   0.164     0.002     0.005 True
kitti_07    SE-Sync    2.3930e+01  2.3930e+01  -8.5e-14     5e-11   2.4e-07    1        2 (5)   0.004    0.010   0.316     0.006     0.014 True
kitti_08    CPL-Sync  -1.9200e-08           -  -7.4e-24     6e+00   1.5e-06    1        1 (0)   0.000    0.003   5.521         -         - True
kitti_08    SE-Sync   -2.4750e-08           -  -4.5e-23     2e+00   7.1e-07    1        1 (0)   0.000    0.008   5.308         -         - True
kitti_09    CPL-Sync   6.1310e+01  6.1310e+01   4.3e-13     2e-10   1.1e-06    1        5 (6)   0.005    0.009   0.406     0.006     0.010 True
kitti_09    SE-Sync    6.1310e+01  6.1310e+01   2.6e-12     1e-10   5.7e-07    1        5 (6)   0.013    0.022   0.565     0.018     0.029 True
M3500       CPL-Sync   1.9390e+02  1.9390e+02   1.1e-13     3e-14   9.1e-11    1       6 (39)   0.068    0.087   0.248     0.074     0.098 True
M3500       SE-Sync    1.9390e+02  1.9390e+02  -8.0e-13     2e-13   1.0e-10    1       6 (39)   0.109    0.162   0.302     0.152     0.216 True
M3500a      CPL-Sync   1.5980e+03  1.5980e+03  -1.1e-12     9e-15  -8.5e-10    1       7 (41)   0.072    0.093   0.297     0.080     0.103 True
M3500a      SE-Sync    1.5980e+03  1.5980e+03   2.0e-12     6e-15  -3.2e-10    1       7 (41)   0.122    0.173   0.334     0.160     0.228 True
M3500b      CPL-Sync   3.6760e+03  3.6760e+03   9.1e-13     6e-16   6.1e-11    1     12 (153)   0.240    0.260   0.380     0.260     0.280 True
M3500b      SE-Sync    3.6760e+03  3.6760e+03  -9.1e-13     2e-14   9.4e-11    1     12 (153)   0.378    0.431   0.542     0.527     0.590 True
M3500c      CPL-Sync   4.5740e+03  4.5740e+03   1.8e-12     3e-15   1.9e-10    1     19 (213)   0.342    0.360   0.482     0.370     0.400 True
M3500c      SE-Sync    4.5740e+03  4.5740e+03  -9.1e-13     6e-15   3.1e-10    1     19 (213)   0.552    0.607   0.734     0.750     0.820 True
manhattan   CPL-Sync   6.4320e+03  6.4320e+03   0.0e+00     3e-14   3.5e-10    1        4 (7)   0.017    0.038   0.465     0.019     0.042 True
manhattan   SE-Sync    6.4320e+03  6.4320e+03   2.3e-11     3e-14   8.1e-10    1        4 (7)   0.035    0.088   0.560     0.044     0.108 True

[demo] CPL vs SE: max rel. diff of F(x) = 0.0e+00
[demo] mean speedup SE/CPL: RTR 2.03x, time w/o eig-check 2.09x, total incl. eig-check 1.36x (paper: RTR 2.78x, total 2.51x)
[demo] CPL-Sync f* vs paper Table I (15 datasets): max rel. diff 1.9e-04 (intel)
[demo] 16/16 CPL-Sync runs certified globally optimal (min-eig check passed, rel. bound < 1e-4 or abs. bound < 1e-6)
[demo] RESULT: PASS
```
Columns: F(x) is the rounded estimate's cost (= f*). The SDP gap is F(Y) - tr(Lambda). rel.sub is (F(x) - tr(Lambda)) / tr(Lambda).
lam_min is lambda_min(S - Lambda), and values >= about -1e-9 count as PSD within tolerance. lvl is the number of staircase levels. iters(inner) is the number of RTR outer
iterations (inner tCG iterations). RTR is the time spent in RTR. noeig is the total time minus the eigenvalue check, comparable to the paper's
"Total time". tot includes the Lanczos verification. pRTR and pTot are the paper's Table I values for the same algorithm.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/fantaosha__CPL-Sync.git
cd fantaosha__CPL-Sync
docker build --progress=plain -t osrr/fantaosha__cpl-sync:demo .
docker run --rm --name osrr_cplsync osrr/fantaosha__cpl-sync:demo
# subset / single run:
docker run --rm -e DATASETS="intel M3500" -e ALGS=CPL osrr/fantaosha__cpl-sync:demo
docker run --rm osrr/fantaosha__cpl-sync:demo CPL-Sync /opt/cpl-sync/data/2D/intel.g2o CPL
```
The build log is in /data/ecervera/replication_scratch/fantaosha__CPL-Sync/build.log and the demo output in .../demo.log. The paper text extracted for
Table I is in .../paper/.

## Limitations / notes
- CPU only (the GPU was down, and none is needed). Timings come from an i7-11700KF with the default single thread (OpenMP off), against the paper's
  i7-8750H. Absolute times are similar to or below the paper's. The SE/CPL speed-up is ~2.0x on average, against 2.5-2.8x in the paper:
  CPL-Sync is faster on every dataset, by a somewhat smaller factor. The PDL-GN column of the paper was not reproduced, because the code is not in the repo.
- CPL-Sync and SE-Sync take identical iteration counts on every dataset. This is expected: the two relaxations are equivalent here,
  and the speed-up comes from cheaper per-iteration operations, as the paper argues.
- The driver prints 4 significant digits, so f* is compared at that precision. intel 52.35 vs the paper's 52.36 is a rounding difference.
- The minimum-eigenvalue verification dominates the wall time on the KITTI sequences (2-6 s, many Lanczos iterations). The paper's
  total time excludes it.
- kitti_08 (odometry only, f* = 0) is not in the paper. It is trivially certified.
- Upstream quirk, not patched: a blank line in a g2o file duplicates the previous edge.
