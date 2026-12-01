# Small Moving-Object Detection in Moving-Camera Video

Code, evaluators, and experiment scripts for the paper

> Q. L. Nguyen, D. M. Tran, T. D. Nguyen, H. N. Le Thi, V. H. Nguyen,
> *Small Moving-Object Detection in Moving-Camera Video via Ego-Motion-Compensated
> Residual Flow and Temporal Aggregation* (under review).

The detector is training-free and class-agnostic. It finds objects whose motion is
not explained by the camera's motion:

1. **Registration.** ORB features and a RANSAC homography align frame *t−Δ* to frame *t* (Δ = 3).
2. **Residual flow.** A frozen [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT)
   network estimates optical flow on the aligned pair at native resolution. A
   1920×1080 frame is processed as 2×2 overlapping tiles so that it fits in 4 GB
   of GPU memory.
3. **Evidence.** The per-channel median over the valid region is subtracted, and
   the result is thresholded at τ = 2 px.
4. **Boxes.** Connected components pass three geometric gates (minimum side
   6 px, maximum side 100 px, 10 px border margin). Fragments are grouped by
   intersection over smaller area (IoS), and each group is emitted as the tight
   union of its members.
5. **Association.** IoU-based Hungarian tracking with Kalman boxes and
   camera-motion compensation. Only confirmed tracks matched in the current frame
   emit a box.

Every number in the paper's experiments section is computed by the scripts in
this repository from the per-frame output files. Nothing is typed by hand.

## Results on PESMOD

Strict one-to-one matching at IoU ≥ 0.25, all 8 sequences, 13 838 annotations:

| | Precision | Recall | F1 |
|---|---|---|---|
| Micro (pooled) | 92.19 | 59.61 | 72.40 (95 % CI 71.61–73.19) |
| Macro (mean over sequences) | 87.22 | 58.89 | 67.97 |

Official PESMOD matching rule, sequence-averaged F1: **68.71** at IoU 0.25 and
**46.17** at IoU 0.5.

Limitations:
- Targets below 8 px are not detected.
- Recall for 8–16 px targets is 35 %.
- The pipeline is not real-time: about 5.6 s per frame on an RTX 2050 laptop GPU,
  almost all of it in the flow network.

## Repository layout

| Path | Purpose |
|---|---|
| `code/stage_a_flow.py` | Stage A (GPU): registration, warping, SEA-RAFT flow. Caches flow and homographies per frame, plus registration diagnostics and timing (`reg.json`). |
| `code/stage_b_detect.py` | Stage B (CPU): residual, threshold, gates, grouping, association. Runs the full method and every ablation or baseline variant from one cache. |
| `code/detlib.py` | Components, gates, IoS grouping, NMS / WBF / IoU-union alternatives, tracker. |
| `code/kalman_filter.py` | Kalman filter, vendored from [ByteTrack](https://github.com/ifzhang/ByteTrack) (MIT licence). |
| `eval/pesmod_eval.py` | Strict evaluator: one-to-one matching, per sequence, micro/macro, size groups, frame bootstrap. |
| `eval/pesmod_official.py` | Re-implementation of the official PESMOD matching rule (any-overlap, sequence-averaged). |
| `code/error_analysis.py` | Attributes every false negative and false positive to a cause. |
| `code/collect_results.py` | Collects every number used in the paper into one `results.json`. |
| `code/make_figures.py` | Qualitative, size, and processing-stage figures. |
| `code/make_half.py` | Builds the first-half-of-each-sequence subset used for sweeps and repeated runs. |
| `code/prep_nps.py` | Converts NPS-Drones test clips 41–50 to the PESMOD layout. |
| `code/run_mcd.py` | Optional: runs the public MCD baseline and converts its masks to boxes. |
| `code/run_all.sh` | Runs every experiment in the paper, in order. |

## Installation

```bash
git clone https://github.com/manhtd98/moving-objects-paper.git
cd moving-objects-paper
pip install -r requirements.txt

# SEA-RAFT: code, configuration, and the released checkpoint
git clone https://github.com/princeton-vl/SEA-RAFT.git third_party/SEA-RAFT
#   Install SEA-RAFT's own dependencies as described in its README, and
#   download Tartan-C-T-TSKH-spring540x960-M.pth from the SEA-RAFT README into
#   third_party/SEA-RAFT/SEA-RAFT-models/
export SEARAFT_ROOT=$PWD/third_party/SEA-RAFT
```

The paper used Python 3.10, PyTorch 2.6 (CUDA 12.4), and an NVIDIA GeForce RTX 2050
(4 GB) with an Intel Core i5-12500H. No network is trained or fine-tuned.

## Data

**PESMOD.** Download from <https://github.com/mribrahim/PESMOD>. The expected layout is:

```
PESMOD/Pexels-Elliot-road/images/frame0001.jpg
PESMOD/Pexels-Elliot-road/annotations/frame0001.xml
...
```

**NPS-Drones** (cross-dataset test, optional). Obtain the videos of Li et al.
(IROS 2016) and the refined annotations (`Video_Annotation-v2`) released with
Dogfight (Ashraf et al., CVPR 2021), then convert the test clips:

```bash
python3 code/prep_nps.py --videos /path/to/NPS/Videos --ann /path/to/NPS/Video_Annotation-v2 \
    --out /path/to/NPS_prepared --max_frames 400
```

## Running the detector on one sequence

```bash
# Stage A: registration + native-resolution flow (2x2 tiles), Delta = 3
python3 code/stage_a_flow.py --seq_dir PESMOD/Pexels-Marian --cache work/cache_nat3 \
    --delta 3 --scale 0 --tiles 2

# Stage B: the reported configuration ("full") -> work/runs/full/Pexels-Marian.csv
python3 code/stage_b_detect.py --cache work/cache_nat3 --frames_root PESMOD \
    --runs work/runs --variants full --seqs Pexels-Marian

# Score it
python3 eval/pesmod_eval.py --gt PESMOD --det work/runs/full
python3 eval/pesmod_official.py --gt PESMOD --det work/runs/full --theta 0.5
```

`--scale 0 --tiles 2` gives the native-resolution flow used in the paper. The
default `--scale -1` feeds a 2^-1-downscaled pair to the network and corresponds
to the "2^-1 input" comparison. With more GPU memory, `--tiles 1` processes the
full frame in one pass.

Stage A dominates the run time, so stage B reads the cache and can produce any
number of variants from one flow pass. `--variants` takes a comma-separated list
of names from `VARIANTS` in `stage_b_detect.py`:

| Variant | Change from the full method |
|---|---|
| `full` | reported configuration |
| `abl_nocorr`, `abl_mean`, `abl_median_fullframe` | no correction, mean correction, median over all pixels |
| `abl_nogates`, `abl_no_gmin`, `abl_no_gmax`, `abl_no_gborder` | all gates, or one gate, removed |
| `abl_nomerge`, `abl_nms`, `abl_wbf`, `abl_iou_union` | grouping replaced |
| `box_expanded`, `box_k1.0`, `box_k1.5`, `box_k3.0` | expanded box emitted; grouping expansion *k* |
| `abl_notrack`, `abl_track_nocomp` | no association; association without camera compensation |
| `tau{τ}_k{k}` | threshold / expansion grid, e.g. `tau2.5_k1.0` |
| `fd_T15`, `fd_T25`, `fd_T40`, `farneback` | frame differencing and classical (Farnebäck) residual flow on the same registration and back end |
| `unaligned_median`, `unaligned_minusH` | flow on the unaligned pair (needs a stage-A cache made with `--align none`) |

## Reproducing the paper

```bash
export SEARAFT_ROOT=$PWD/third_party/SEA-RAFT
TILES=2 bash code/run_all.sh /path/to/PESMOD /path/to/work /path/to/NPS_prepared
```

`run_all.sh` runs these steps in order. Each step is skipped for sequences whose
cache already exists, so an interrupted run can be restarted.

1. Native-resolution flow on all PESMOD frames, then the full method, all
   ablations, and the τ × *k* grid.
2. 2^-1 flow input, frame differencing, and Farnebäck residual flow.
3. NPS-Drones with the configuration frozen.
4. On the first half of every sequence:
   - Δ = 2 and Δ = 5 for the sensitivity table and leave-one-sequence-out selection;
   - two repeated registrations with different RANSAC samples;
   - a similarity transform instead of a homography;
   - flow on the unaligned pair.
5. Error attribution, then `results.json` with every number used in the paper.

Progress is logged to `<work>/logs/queue.log`.

The full run takes about 30 hours on an RTX 2050, mostly native-resolution flow
at about 5.3 s per frame pair. The native flow cache for PESMOD takes about
32 GB; the caches of the subset runs are deleted after use.

Figures:

```bash
python3 code/make_figures.py --what stages --args '{"root": "PESMOD", "cache": "work/cache_nat3",
  "run": "work/runs/full_nat3", "seq": "Pexels-Elliot-road", "stem": "frame0207",
  "out": "fig_stages.pdf", "crop": [860, 420, 600, 340]}'
```

`--what qual` and `--what size` produce the qualitative and size figures. Their
arguments are documented in the function signatures in `make_figures.py`.

## Output format and evaluation protocol

Each run directory holds one CSV file per sequence, named after the sequence folder:

```
frame,x1,y1,x2,y2,score
frame0004,1625.0,486.0,1683.0,503.0,1
```

`frame` is the annotation file stem. Boxes are in native pixel corner
coordinates, exactly as the detector emits them; the evaluators apply no
rescaling.

- **`pesmod_eval.py`** (primary). Within each frame, detections are matched
  greedily and one-to-one to the unmatched annotation of highest IoU. All
  annotations count, including those in the first Δ frames, which have no
  reference frame. It reports micro and macro P/R/F1, results by size
  (√area < 8, 8–16, 16–32, ≥ 32 px), and a frame bootstrap (`--bootstrap N`).
- **`pesmod_official.py`**. Follows the matching rule of the evaluator
  distributed with PESMOD: an annotation is a true positive if *any* detection
  overlaps it with IoU > θ. Results are averaged over sequences, as in the
  published PESMOD table.

## Notes

- **RANSAC repeats.** OpenCV's RANSAC uses a fixed internal random state, so
  setting a global seed changes nothing. `--seed k` in stage A instead permutes
  the order of the retained correspondences, which changes the sampled minimal
  sets.
- **Registration diagnostics.** `reg.json` records, for every frame pair:
  - the number of matches and inliers;
  - whether the identity fallback was used;
  - the fraction of matches inside ground-truth boxes, and how many of those are inliers.
- **MCD baseline.** `code/run_mcd.py` needs the
  [fastMCD](https://github.com/mribrahim/fastMCD) Python implementation
  (`--mcd /path/to/fastMCD/python`). It is not part of `run_all.sh`.

## Citation

```bibtex
@unpublished{nguyen_small_moving_objects,
  title  = {Small Moving-Object Detection in Moving-Camera Video via
            Ego-Motion-Compensated Residual Flow and Temporal Aggregation},
  author = {Nguyen, Quang Linh and Tran, Duc Manh and Nguyen, Truong Danh and
            Le Thi, Hong Ngoc and Nguyen, Viet Hung},
  note   = {Under review},
  year   = {2026}
}
```

## Acknowledgements

PESMOD (M. I. Delibaşoğlu), SEA-RAFT (Wang, Lipson, and Deng), ByteTrack (Zhang et
al.), and NPS-Drones (Li et al.) are the work of their authors and are used under
their respective licences.
