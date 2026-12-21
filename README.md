# CEI-MIL

Research code for **CEI-MIL**, a teacher-anchored causal event-invariant MIL method for weakly supervised video anomaly detection.

CEI-MIL augments a teacher-anchored multiple-instance-learning (MIL) scorer with pseudo-event anchors extracted from a training-only causal teacher. The anchors fix event timing up to small bounded offsets; intensity is anchored by teacher-derived targets and learned under the video-label objective; a cross-stratum scene-code intervention constrains the event parameters to be scene-invariant. The event branch is additive, so setting its scale to zero recovers the event-free baseline.

## Headline results

Best of three seeds, full-resolution evaluation:

| Method | UCF-Crime AUC | XD-Violence AP |
|---|---:|---:|
| VadCLIP (published reference) | 0.8802 | 0.8451 |
| Event-free baseline (teacher-anchored MIL) | 0.8835 | 0.8513 |
| **CEI-MIL** | **0.8840** | **0.8516** |

The gains are modest and teacher-bound; this release also provides event-level metrics, a matched-feature SOTA comparison, a recent-methods comparison, paired significance tests, trivial-recalibration controls, binary-segmentation mAP@IoU, and anchor-coverage probes to delimit the evidence. On the recent-methods comparison CEI-MIL is competitive but not state of the art: LEC-VAD (ICML 2025, 0.8997/0.8656) and DSANet (AAAI 2026, 0.8944/0.8695) report higher numbers under their own training objectives. Both are listed rather than omitted, so the comparison is not restricted to weaker methods.

The current manuscript is `paper/CEI-VAD.tex` (compiled to `paper/CEI-VAD.pdf`, Elsevier preprint class). It adds an official-rule binary-segmentation mAP@IoU table and an anchor-coverage analysis to the earlier IEEEtran draft in `paper/CIMIL.tex`/`CIMIL.pdf`; all numbers in both manuscripts come from the result files shipped here.

## Repository structure

```text
.
├── src/
│   ├── causal_vad.py                 # causal teacher scoring and interventions
│   ├── causal_screen.py              # training-only graph-branch screening
│   ├── cimil.py                      # event-free baseline and feature/teacher caches
│   ├── cei_mil.py                    # CEI-MIL: anchors, event branch, training/eval
│   ├── supplemental_experiments.py   # event metrics, SOTA table, tests, controls
│   ├── map_iou_probe.py              # binary-segmentation mAP@IoU under official rules
│   ├── anchor_coverage_probe.py      # covered/missed anchor subsets and interval metrics
│   ├── anchor_coverage_bootstrap.py  # paired video bootstrap for anchor subsets
│   ├── interval_metrics.py           # standalone interval/event-F1 helpers
│   ├── make_paper_figures.py         # detection-instance figure from cached scores
│   ├── make_nature_figure.py         # wrapped causal-core framework figure (pipeline + objectives)
│   ├── teacher_event_inference.py    # inference-level ablations
│   ├── bg_hv_cei.py                  # controlled negative-result extension
│   └── ...                           # earlier prototypes and negative studies
├── results/
│   ├── cei_mil_ucf.json              # CEI-MIL, UCF, three seeds
│   ├── cei_mil_xd.json               # CEI-MIL, XD, three seeds
│   ├── cimil_v5_ucf.json             # event-free baseline scores, UCF
│   ├── cimil_v5_xd.json              # event-free baseline scores, XD
│   ├── supplemental_results.json     # event/significance/recalibration evidence
│   ├── map_iou_probe.json            # binary-segmentation mAP@IoU policies
│   ├── anchor_coverage_probe.json    # covered/missed subset interval metrics
│   ├── anchor_coverage_bootstrap.json # paired bootstrap on anchor subsets
│   └── supplemental_scores_*.npz     # cached seed-0 scores for the figures
├── paper/                            # manuscripts, figures, figure-QA reports
│   ├── CEI-VAD.tex / CEI-VAD.pdf     # current Elsevier-preprint manuscript
│   ├── CIMIL.tex / CIMIL.pdf         # earlier IEEEtran manuscript
│   ├── CEI_framework.pdf             # main framework figure
│   ├── CEI_examples.pdf              # detection-instance figure
│   └── CEI_framework.*               # SVG/PNG and figure-QA reports
├── third_party/
│   ├── VadCLIP-main/                 # clone or place the official VadCLIP checkout
│   ├── GBC-VAD/                      # clone or place GBC-VAD
│   ├── REBA-official/list/           # bundled REBA GT segment/label .npy files
│   └── nature_figure_scripts/        # bundled alignment/collision QA helpers
├── features/                         # generated feature/teacher caches (gitignored)
├── tmp/                              # generated calibration bundles (gitignored)
├── config.env.example
├── requirements.txt
└── README.md
```

`features/` and `tmp/` are created at runtime. The multi-GB feature caches, checkpoints, and logs are deliberately excluded from this repository.

## Installation

Python 3.9+ is recommended; a CUDA GPU is strongly recommended for teacher scoring and training.

```bash
conda create -n ceimil python=3.10 -y
conda activate ceimil
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

`requirements.txt` includes NumPy, pandas, SciPy, scikit-learn, PyTorch, and Matplotlib. If pip installs a CPU-only PyTorch build, install the CUDA build appropriate for your driver first, then rerun the requirements command.

## Data preparation

### 1. Clone the upstream repositories

```bash
mkdir -p third_party
git clone https://github.com/nwpu-zxr/VadCLIP.git third_party/VadCLIP-main
git clone https://github.com/SVIL2024/GBC-VAD.git third_party/GBC-VAD
```

### 2. Download VadCLIP features and checkpoints

Follow the **Setup** section of the official VadCLIP README and download:

- the pre-extracted CLIP features for UCF-Crime and XD-Violence;
- the pretrained checkpoints `model_ucf.pth` and `model_xd.pth`.

Place the checkpoints at:

```text
third_party/VadCLIP-main/data/model_ucf.pth
third_party/VadCLIP-main/data/model_xd.pth
```

The feature archives should be extracted so that each `.npy` file contains the CLIP features of one video chunk. The expected list files are:

```text
third_party/VadCLIP-main/list/ucf_CLIP_rgb.csv
third_party/VadCLIP-main/list/ucf_CLIP_rgbtest.csv
third_party/VadCLIP-main/list/xd_CLIP_rgb.csv
third_party/VadCLIP-main/list/xd_CLIP_rgbtest.csv
third_party/VadCLIP-main/list/gt_ucf.npy
third_party/VadCLIP-main/list/gt.npy
```

Edit the `path` column of the four CSV files so that every entry points to the extracted `.npy` file. Absolute paths are the least error-prone choice.

### 3. Set environment variables

From the repository root:

```bash
export CEIMIL_ROOT="$PWD"
export VADCLIP_ROOT="$PWD/third_party/VadCLIP-main"
export GBC_ROOT="$PWD/third_party/GBC-VAD"
```

On Windows PowerShell, set the same variables with `$env:CEIMIL_ROOT`, `$env:VADCLIP_ROOT`, and `$env:GBC_ROOT`. The defaults also work when the two upstream repositories are placed at `third_party/VadCLIP-main` and `third_party/GBC-VAD`.

### 4. Build feature caches

The first CEI-MIL run builds the sampled feature caches under `features/`. To build them explicitly:

```bash
python - <<'PY'
import sys
sys.path.insert(0, "src")
import cimil

for ds in ("ucf", "xd"):
    for split in ("train", "test"):
        print("building", ds, split)
        cimil.build_cache(ds, split, 4096)
PY
```

The XD training cache is large; make sure enough RAM and disk space are available.

## Training and evaluation

### 1. Screen the causal teacher (training split only)

The teacher is screened on a balanced training subset; the test split is never used for screening.

```bash
python src/causal_vad.py --datasets ucf xd --n-calib 300 --device cuda
python src/causal_screen.py --datasets ucf xd --device cuda
```

The first command writes calibration bundles to `tmp/` and causal results to `results/causal_results.json`. The second writes `results/causal_screen_results.json` and prints the selected branch weights.

The CEI-MIL defaults use the screened tags:

- `cbs15` for UCF-Crime: content-similarity branch weight `w1=0.0`, temporal branch weight `w2=1.5`;
- `cbsms` for XD-Violence: `w1=0.0`, `w2=1.5`, distance kernel `tau=2.0`, `alpha=0.5`.

If your screening output differs, pass the corresponding `--teacher-w1`, `--teacher-w2`, `--teacher-tau`, and `--teacher-alpha` values explicitly.

### 2. Train and evaluate CEI-MIL

UCF-Crime, three seeds:

```bash
python src/cei_mil.py \
  --datasets ucf --seeds 0 1 2 \
  --teacher-tag cbs15 --teacher-w1 0.0 --teacher-w2 1.5 \
  --out-name cei_mil_ucf.json --device cuda
```

XD-Violence, three seeds:

```bash
python src/cei_mil.py \
  --datasets xd --seeds 0 1 2 \
  --teacher-tag cbsms --teacher-w1 0.0 --teacher-w2 1.5 \
  --teacher-tau 2.0 --teacher-alpha 0.5 \
  --out-name cei_mil_xd.json --device cuda
```

Default training configuration: 15 epochs, batch size 32, `T=4096`, top-k 1024, convolution kernel 31, learning rate `1e-3`, 8 scene components, 8 scene strata, and 4 event anchors. The event branch adds `alpha_lambda=0.5` and `event_lambda=0.2`.

Each run writes all seeds and the `no_event` / `no_cf` ablations to the result JSON. The primary metrics are frame-level AUC for UCF-Crime and AP for XD-Violence.

### 3. Reproduce the event-free baseline

UCF-Crime:

```bash
python src/cimil.py \
  --datasets ucf --seeds 0 1 2 \
  --T 4096 --arch conv --conv-kernel 31 --topk 1024 \
  --video-lambda 1.0 --delta-lambda 0.0 \
  --teacher-input --residual-calib --eval-full \
  --teacher-tag cbs15 --teacher-w1 0.0 --teacher-w2 1.5 \
  --teacher-smooth 5 --n-teacher 800 \
  --out-name cimil_v5_ucf.json --device cuda
```

XD-Violence:

```bash
python src/cimil.py \
  --datasets xd --seeds 0 1 2 \
  --T 4096 --arch conv --conv-kernel 31 --topk 1024 \
  --video-lambda 1.0 --delta-lambda 0.0 \
  --teacher-input --residual-calib --eval-full \
  --teacher-tag cbsms --teacher-w1 0.0 --teacher-w2 1.5 \
  --teacher-tau 2.0 --teacher-alpha 0.5 \
  --teacher-smooth 5 --n-teacher 800 \
  --out-name cimil_v5_xd.json --device cuda
```

## Reproduce the reported evidence

### Event-level metrics, matched-feature SOTA, significance tests, and controls

Quick path using the released per-video score caches:

```bash
python src/supplemental_experiments.py \
  --datasets ucf xd --seeds 0 \
  --variants full no_event no_cf random_anchor \
  --load-scores --out-name supplemental_results.json --device cuda
```

Full retraining path (remove `--load-scores`):

```bash
python src/supplemental_experiments.py \
  --datasets ucf xd --seeds 0 \
  --variants full no_event no_cf random_anchor \
  --out-name supplemental_results.json --device cuda
```

This produces the event precision/recall/F1, fragmentation, matched IoU, seed-level exact tests, paired video bootstrap, and temperature/smoothing/random-anchor controls reported in `results/supplemental_results.json`.

The recent-methods table (LEC-VAD, DSANet, TDSD, REBA) is not reproducible from this repository: those numbers are copied from the original papers, which use different training objectives. It is a recency check, not a controlled re-implementation, and no script here re-runs those baselines.

### Official-rule interval mAP and anchor-coverage probes

The current manuscript also reports a binary-segmentation mAP@IoU variant and an anchor-coverage analysis. Both are read-only analyses of the cached seed-0 scores; no training or GPU is needed.

```bash
python src/map_iou_probe.py
python src/anchor_coverage_probe.py
python src/anchor_coverage_bootstrap.py
```

`map_iou_probe.py` applies the REBA proposal/NMS/IoU-matching rules to one anomaly class and writes `results/map_iou_probe.json`. Because the official relative threshold saturates on a binary score, eight pre-specified policies are reported; the manuscript uses `official_rel` and `top20`. Absolute values are not comparable with published class-conditional mAP; only paired gaps under the same policy are meaningful. The REBA GT segment/label files are bundled in `third_party/REBA-official/list/`; override their location with `REBA_LIST_ROOT` if needed.

`anchor_coverage_probe.py` splits abnormal test videos by whether teacher pseudo-event anchors overlap an annotated interval and writes `results/anchor_coverage_probe.json`. `anchor_coverage_bootstrap.py` adds 1,000 paired video resamples of the event-F1 gaps and writes `results/anchor_coverage_bootstrap.json`. Both read the bundled REBA GT segment/label files under `third_party/REBA-official/list/` and reuse the standalone helpers in `src/interval_metrics.py` and `src/map_iou_probe.py`; neither imports the training stack, so no GPU or third-party checkpoints are required.

### Teacher-sensitivity probes (optional)

The three-teacher probe in the evaluation section swaps the frozen teacher while keeping the student fixed. `src/dsanet_teacher.py` and `src/reba_teacher.py` score the datasets with third-party checkpoints (DSANet, REBA) into the same cache layout, and `python src/cei_mil.py --teacher-tag dsanet|reba` trains the student on them. These scripts are not runnable without the third-party weights, which are not redistributed here; the headline protocol uses the screened VadCLIP teacher only.

### Figures

```bash
python src/make_paper_figures.py
python src/make_nature_figure.py
```

`make_paper_figures.py` reads the cached score files and writes `paper/CEI_examples.pdf`, `paper/CEI_examples.png`, and `paper/CEI_example_cases.json`. `make_nature_figure.py` writes a wrapped scholarly framework figure: the computation spine (untrimmed video → frozen CLIP → scene decomposition → temporal encoder → anchored event map → frame logit → top-k → video label) surrounds a central causal core that states the S→Y shortcut, the do(c→c') intervention, the event-map invariance, and the joint objectives. Four green links show where the causal constraints act, and the input node uses real surveillance-video frames; the separate detection-output panel has been removed because Figure~3 already reports detection instances. The bundled asset `paper/CEI_video_frames.png` makes rendering dataset-independent. QA reports (alignment, glyph floor, collision) are written alongside the figure in `paper/`.

## Evaluation protocol

- UCF-Crime: frame-level AUC.
- XD-Violence: frame-level AP.
- Headline result: best of three seeds, following the common VAD reporting convention; all seeds remain in the JSON.
- Full-resolution inference: the teacher is recomputed on the untrimmed sequence, and the sampled residual/event correction is interpolated onto the full timeline.
- Teacher screening, scene basis, and pseudo-event anchors use training data only. The test split is used only for evaluation.

## Troubleshooting

- **`Could not locate the official VadCLIP checkout`**: set `VADCLIP_ROOT`, or place the checkout at `third_party/VadCLIP-main`.
- **`Missing VadCLIP checkpoint`**: place `model_ucf.pth` and `model_xd.pth` in `third_party/VadCLIP-main/data/`.
- **CSV path errors**: update the `path` column in all four `*_CLIP_rgb*.csv` files.
- **Probe cannot find `gt_segment_*.npy`**: set `REBA_LIST_ROOT` to the directory containing the REBA GT segment and label `.npy` files; the release bundles them under `third_party/REBA-official/list/`.
- **CUDA out of memory**: reduce `--batch-size`; feature caching is the memory peak for XD.
- **Stale teacher cache**: delete the corresponding `features/*teacher*` files and rerun; caches are keyed by tag, not by weight values.
- **Figure import error**: ensure `third_party/nature_figure_scripts/audit_panel_alignment.py` exists, or set `NATURE_FIGURE_SCRIPTS` to the directory containing it.

## Citation

If you use this code, please cite the repository. Update the author list and venue once a publication is available.

```bibtex
@misc{ceimil2026,
  title        = {CEI-MIL: Teacher-Anchored Causal Event-Invariant MIL for Weakly Supervised Video Anomaly Detection},
  author       = {{CEI-MIL Authors}},
  year         = {2026},
  howpublished = {Software release},
  note         = {Author list and venue to be updated}
}
```

This code builds on VadCLIP. Please also cite:

```bibtex
@inproceedings{wu2024vadclip,
  title     = {VadCLIP: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection},
  author    = {Wu, Peng and Zhou, Xuerong and Pang, Guansong and Zhou, Lingru and Yan, Qingsen and Wang, Peng and Zhang, Yanning},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2024}
}
```

## Acknowledgements

This repository uses the official [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) implementation and features, and the [GBC-VAD](https://github.com/SVIL2024/GBC-VAD) calibration code. We thank the authors for releasing their work.

## Release status

This is a research code release distributed under the MIT License (see `LICENSE` in the release package). Third-party code, CLIP features, teacher weights, and datasets are not covered by this license; refer to the `LICENSE` file and the Acknowledgements section.
