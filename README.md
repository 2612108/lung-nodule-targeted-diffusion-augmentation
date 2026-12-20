# Targeted diffusion synthesis of small lung nodules for CT detection

Code, the time-stamped protocol and aggregate results for a manuscript under review: "Targeted diffusion synthesis of small lung nodules for CT detection: an externally tested comparison with copy-paste and oversampling".

**Question.** Does inserting diffusion-generated small nodules into LIDC-IDRI training scans improve a CT nodule detector on external NLST-501 scans, compared with copy-paste insertion and simple oversampling?

**Short answer.** Over five seeds, no reliable gain over the unaugmented baseline was found for YOLO11n or YOLO26n, and diffusion insertion was never shown better than copy-paste. A 3D detector was harmed by the synthetic nodules.

## Contents

- `protocol/PROTOCOL.md`: the protocol and its dated amendments (A1 to A5), each written before the analysis it governs.
- `src/`: analysis code. Order: `prep_lidc.py`, `prep_nlst501.py` -> `diff_patches.py`, `train_diff.py` -> `insert.py` (arms B, C, D), `make_arm_E.py`, `make_arm_dataset.py` -> `train_yolo.py`, `detect.py` -> `evaluate.py` -> `analyze*.py` -> `figures*.py`. 3D detector: `det3d_makeD.py`, `det3d.py`.
- `run_all.sh`, `run_extra.sh`, `run_a4.sh`: the run queues.
- `results/`: aggregate results (`*.json`). No images or patient-level data are stored here.

## Data

All data are public, from The Cancer Imaging Archive:

- LIDC-IDRI, https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX
- LIDC-annot-NLST501, https://doi.org/10.7937/y2dx-e334
- National Lung Screening Trial CT images, https://doi.org/10.7937/TCIA.HMQ8-J677

Paths in the code point to the authors' local copies (`/data/paper17/...`, `/data/lidc_idri`, `/data/nlst501`); replace them with your own.

## Requirements

Python 3 with PyTorch, MONAI, Ultralytics 8.4.185, NumPy, pandas, SciPy, scikit-learn, SimpleITK and matplotlib.

## Contact

Corresponding author: Thanh-Nghia Nguyen, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), Vietnam.
