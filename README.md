# CEI-MIL

Official research code for **Teacher-Anchored Causal Event-Invariant MIL for Weakly Supervised Video Anomaly Detection**.

CEI-MIL augments a teacher-anchored multiple-instance-learning (MIL) scorer with pseudo-event anchors extracted from a training-only causal teacher. The anchors fix event timing up to small bounded offsets; intensity is anchored by teacher-derived targets and learned under the video-label objective; a cross-stratum scene-code intervention constrains the event parameters to be scene-invariant. The event branch is additive, so setting its scale to zero recovers the CIMIL v5 baseline.

The manuscript is in [`paper/CIMIL.pdf`](paper/CIMIL.pdf), with LaTeX source in [`paper/CIMIL.tex`](paper/CIMIL.tex).

## Headline results

Best of three seeds, full-resolution evaluation:

| Method | UCF-Crime AUC | XD-Violence AP |
|---|---:|---:|
| VadCLIP (published reference) | 0.8802 | 0.8451 |
| CIMIL v5 (teacher-anchored baseline) | 0.8835 | 0.8513 |
| **CEI-MIL** | **0.8840** | **0.8516** |

The gains are modest and teacher-bound; the paper reports event-level metrics, a matched-feature SOTA comparison, paired significance tests, and trivial-recalibration controls to delimit the evidence.

## Repository structure

```text
.
├── src/
│   ├── causal_vad.py                 # causal teacher scoring and interventions
│   ├── causal_screen.py              # training-only graph-branch screening
│   ├── cimil.py                      # CIMIL v5 baseline and feature/teacher caches
│   ├── cei_mil.py                    # CEI-MIL: anchors, event branch, training/eval
│   ├── supplemental_experiments.py   # event metrics, SOTA table, tests, controls
│   ├── make_paper_figures.py         # detection-instance figure from cached scores
│   ├── make_nature_figure.py         # Nature-style three-panel framework figure
│   ├── make_method_paper.py          # regenerates paper/CIMIL.tex from result JSONs
│   ├── teacher_event_inference.py    # inference-level ablations
│   ├── bg_hv_cei.py                  # controlled negative-result extension
│   └── ...                           # earlier prototypes and negative studies
├── results/
│   ├── cei_mil_ucf.json              # CEI-MIL, UCF, three seeds
│   ├── cei_mil_xd.json               # CEI-MIL, XD, three seeds
│   ├── cimil_v5_ucf.json             # CIMIL v5 baseline, UCF
│   ├── cimil_v5_xd.json              # CIMIL v5 baseline, XD
│   ├── supplemental_results.json     # event/significance/recalibration evidence
│   └── supplemental_scores_*.npz     # cached seed-0 scores for the figures
├── paper/
│   ├── CIMIL.tex
│   ├── CIMIL.pdf
│   ├── CEI_framework.pdf             # main framework figure
│   ├── CEI_examples.pdf              # detection-instance figure
│   └── CEI_framework.*               # SVG/PNG and figure-QA reports
├── third_party/
│   ├── VadCLIP-main/                 # clone or place the official VadCLIP checkout
│   ├── GBC-VAD/                      # clone or place GBC-VAD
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

### 3. Reproduce the CIMIL v5 baseline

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

## Reproduce the paper evidence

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

This produces the event precision/recall/F1, fragmentation, matched IoU, seed-level exact tests, paired video bootstrap, and temperature/smoothing/random-anchor controls used in the paper.

### Figures

```bash
python src/make_paper_figures.py
python src/make_nature_figure.py
```

`make_paper_figures.py` reads the cached score files and writes `paper/CEI_examples.pdf`, `paper/CEI_examples.png`, and `paper/CEI_example_cases.json`. `make_nature_figure.py` writes the three-panel framework figure and its alignment/collision QA reports to `paper/`.

### Paper PDF

```bash
python src/make_method_paper.py
cd paper
pdflatex CIMIL.tex
pdflatex CIMIL.tex
```

`make_method_paper.py` reads the result JSONs and writes `paper/CIMIL.tex`; the two `pdflatex` passes resolve references and the bibliography. The expected output is `paper/CIMIL.pdf`.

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
- **CUDA out of memory**: reduce `--batch-size`; feature caching is the memory peak for XD.
- **Stale teacher cache**: delete the corresponding `features/*teacher*` files and rerun; caches are keyed by tag, not by weight values.
- **Figure import error**: ensure `third_party/nature_figure_scripts/audit_panel_alignment.py` exists, or set `NATURE_FIGURE_SCRIPTS` to the directory containing it.

## Citation

The manuscript is currently an anonymous submission. Update the author list and venue after acceptance.

```bibtex
@misc{ceimil2026,
  title        = {Teacher-Anchored Causal Event-Invariant MIL for Weakly Supervised Video Anomaly Detection},
  author       = {{CEI-MIL Authors}},
  year         = {2026},
  howpublished = {Manuscript and code release},
  note         = {Author list and venue to be updated upon publication}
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

This is a research code release accompanying the manuscript. A license file has not been added yet; choose and add a license before publishing the repository publicly.
