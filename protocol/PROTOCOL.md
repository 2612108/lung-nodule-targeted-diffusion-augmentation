# Supplementary file 1. Study protocol with dated amendments

Public copy of the protocol kept under version control (git). Wording is unchanged except that internal machine names, internal project numbers and two internal planning notes were replaced or removed, as marked. The table at the end lists every committed version of the protocol file.

# Protocol v1 (APPROVED by the first author 2026-12-11; data: NLST-501 full CT to be sent from a second project workstation instead of a TCIA download)
Working title: Targeted diffusion inpainting of lung nodules to close the shared blind spot of lightweight CT nodule detectors

## 1. Question
Does augmentation with diffusion-inpainted nodules, targeted at the nodule type × size stratum that lightweight YOLO detectors miss together, raise sensitivity in that stratum on an external NLST set, compared with:
- no augmentation;
- real-nodule copy-paste;
- untargeted diffusion augmentation?

## 2. Data (public only)
- **Training and development:** LIDC-IDRI with the earlier-benchmark recipe (read-only copy of src/prep_lidc.py).
  - Scans with slice thickness ≤2.5 mm, resampled to 1 mm in z.
  - Reference nodule: ≥3 readers, mean diameter ≥3 mm. Type from the median texture rating: 1–2 nonsolid, 3–4 part-solid, 5 solid.
  - Participant split 70/10/20 (seed 13).
  - Gate count: 897 scans, 1,192 reference nodules. Solid 938, part-solid 164, nonsolid 90.
- **External test:** NLST CT series of the public LIDC-annot-NLST501 annotations (492 series).
  - Full CT volumes must be downloaded from TCIA/IDC, about 70–80 GB; /data has 237 GB free.
  - Reference standard: the multi-reader annotations, with the same ≥3-reader and ≥3 mm rule where reader counts allow.
  - Nodule type from linkage to the NLST abnormality table (nlst_ctab attenuation). Unlinked nodules are reported separately.
- **Target stratum:** taken from the earlier-benchmark core-miss profile (earlier-benchmark results/analysis_primary.json, read-only, LIDC test split). It is fixed in an amendment BEFORE any model of this study sees NLST.
  - Rule: the type × size cell (sizes <6, 6–10, 10–20, ≥20 mm) with the highest rate of nodules missed by all YOLO versions, among cells with ≥15 LIDC training nodules.
  - If several cells tie, they are merged.

## 3. Generator
- 2.5D conditional diffusion inpainting:
  - input: 3 slices (z−2, z, z+2 mm) of a 64×64 mm patch;
  - inputs at generation: a masked region plus conditions (type, diameter).
- Trained on LIDC training-split nodules only.
- Insertion sites: nodule-free lung parenchyma of training scans, using a lung mask, ≥10 mm from any annotation.
- Realism gate before detector training, reported and not tuned on NLST:
  - frozen-FM feature distance (FMCIB features) between real and synthetic nodules of the same stratum;
  - a real-vs-synthetic linear classifier AUC (5-fold, by participant).

## 4. Arms (same synthetic count N in arms B–D; N = 1,000 inserted nodules, about the number of real training nodules)
- A. No augmentation (our earlier benchmark recipe).
- B. Copy-paste: real training nodules of the target stratum pasted at the same insertion sites.
- C. Untargeted diffusion: N synthetic nodules drawn from the overall LIDC type × size mix.
- D. Targeted diffusion: N synthetic nodules in the target stratum.

Detectors: YOLO11n and YOLO26n only, using the earlier-benchmark hyperparameters, epochs and val-based checkpoint. 3 seeds per arm per detector, 24 trainings in total.

## 5. End points
- **Primary:** sensitivity in the target stratum at 1 FP per scan on NLST-501.
  - Comparison D − A, with the seed-averaged score and a participant-clustered bootstrap 95% CI.
  - Superiority if the CI lower bound is above 0. A gain of at least 5 percentage points is called meaningful.
- **Key secondary:** D − C (does targeting add beyond diffusion?) and D − B.
- **Secondary:**
  - CPM (mean sensitivity at 1/8–8 FP/scan) overall and by type;
  - solid-nodule sensitivity (harm check, non-inferiority margin −3 percentage points);
  - shared-miss Jaccard between the two detectors;
  - the realism gate metrics.
- **Not done:** segmentation, malignancy, attribute counterfactuals; all 8 YOLO versions; any extra experiment not listed here.

## 6. Compute budget (RTX 5060, one GPU job at a time, CPU ≤70%)
- Diffusion training: about 24 h.
- Generation: about 2 h.
- 24 YOLO runs at about 1.5 h each: about 36 h.
- NLST inference: about 3 h.
- Total about 3 days of GPU.

## 7. Statistics
- Participant-clustered bootstrap (2000 resamples) for all differences; Holm adjustment over the three arm contrasts of the primary end point per detector.
- Results are reported for both detectors.

## 8. Journal
[Internal note on journal choice removed in this public copy.]

## 9. Risks
- **Few subsolid training nodules** (164 part-solid, 90 nonsolid). The diffusion model may not learn realistic subsolid nodules; the realism gate will show this.
- **The NLST-501 type link may cover only part of the nodules.**
- [Internal note on related preprints removed in this public copy.]

## Note N1 (2026-12-11, written after counting NLST-501 metadata only: no model output and no earlier-benchmark miss profile seen yet)
- The NLST-501 reference standard (our earlier benchmark definition: ≥2 readers, ≥3 mm) has 1,612 nodules.
- Type is known for only 255 of them: solid 219, part-solid 17, nonsolid 19. The other 1,357 are unknown.
- Size: <6 mm 855, 6–10 mm 511, 10–20 mm 191, ≥20 mm 55.
- Consequence: a TYPE-defined target stratum cannot be tested with adequate numbers on NLST-501.
- Rule fixed now, before the miss profile is seen:
  - (a) If the earlier-benchmark core-miss target cell is defined by size only, or the size bin carries the miss excess, the NLST primary end point uses that size bin over all types.
  - (b) If the target is a subsolid type cell, the primary end point moves to the LIDC test split. The target-type cell on LIDC test is primary. The NLST end point becomes the size bin of the target cell over all types (secondary), plus typed subsolid nodules reported descriptively.
- The user is informed before training starts.

## Amendment A1 (2026-12-11; decided by the first author after the frozen rule gave nonsolid 6–10 mm; before any model of this study was trained and before any detector output on NLST)

**Reason.** The rule-selected cell (nonsolid 6–10 mm) has too few nodules to test: 8 on LIDC test and 12 typed on NLST-501. The miss profile was seen when this choice was made; the change is disclosed as such.

**New target:** reference nodules of 3 to <6 mm, all types.
- On LIDC test, the solid <6 mm cell had a core-miss rate of 27% (6/22), the highest among cells with adequate numbers.
- NLST-501 has 855 reference nodules of <6 mm.

**Arms** (N unchanged):
- B. Copy-paste: N real LIDC training nodules of <6 mm, inserted at the same sites as D.
- C. Untargeted diffusion: N synthetic nodules with type and size drawn from the overall LIDC training mix.
- D. Targeted diffusion: N synthetic nodules of 3 to <6 mm, with type drawn from the LIDC training mix of <6 mm nodules.

**Primary end point:** sensitivity for NLST-501 reference nodules of <6 mm at 1 FP/scan.
- The operating point is set on LIDC validation, as in our earlier benchmark.
- Comparison D − A, with a participant-clustered bootstrap 95% CI; superiority if the lower bound is above 0. A gain of ≥5 percentage points is called meaningful.
- Key secondary: D − C and D − B.

**Secondary:**
- LIDC test sensitivity for <6 mm nodules;
- CPM overall;
- sensitivity for ≥6 mm nodules (harm check, non-inferiority margin −3 percentage points);
- the rule-selected cell (nonsolid 6–10 mm) and typed subsolid nodules on NLST, reported descriptively only;
- shared-miss Jaccard;
- realism gate.

Note N1 (b) no longer applies.

## Amendment A2 (2026-12-11 22:28 UTC; requested by the first author after a question on baselines; written before any result of this study for <6 mm nodules was computed or viewed)

**State when written.** 5 of 24 YOLO runs (seed 0: A/B/C/D for YOLO11n, A for YOLO26n) had finished evaluation. Only the aggregate JSON of arm A, YOLO11n, seed 0 was opened, to check that it reproduced our earlier benchmark (CPM LIDC test 0.781 vs 0.773; NLST-501 0.477 vs 0.475). No per-size result of any arm was computed.

**A2.1 Arm E: classic oversampling baseline (YOLO11n and YOLO26n, 3 seeds; 12 more runs).**
- The pool contains every LIDC training image (2.5D slice) inside the z-extent of a real reference nodule of 3 to <6 mm. There are 67 such nodules and 344 slices.
- N = 1,000 copies are drawn from the pool with replacement (seed 1705) and added to the training set unchanged, with their labels. Arm E therefore adds the same number of images as arms B–D.
- New key secondary comparison: D − E, analysed like D − A.

**A2.2 Second detector family: 3D RetinaNet (MONAI), arms A and D only, 3 seeds (6 runs).**
- nnDetection was planned. It cannot be built on this machine: the RTX 5060 Ti needs CUDA ≥ 12.8 for its compiled operations, the system CUDA toolkit is 12.0, and its pinned dependencies are old. MONAI's 3D RetinaNet is used instead. It is the standard RetinaNet detector of the MONAI LUNA16 detection tutorial: ResNet-50 3D with FPN, the tutorial anchor shapes, and focal loss.
- Input: the same 1-mm uint8 volumes as YOLO (native in-plane spacing, window −1000 to 400 HU). Training patches are 160×160×64 voxels; half are centred near a reference box and half are random. Augmentation: random flips and in-plane 90° rotations. The iteration budget is fixed after a speed test and stated before training. The final weights are used; there is no checkpoint selection.
- Arm D (3D): the same 1,000 sites and the same generated nodules as YOLO arm D, read back from the arm D images. Slices z−2, z and z+2 come from the generated triplet; slices z±1 are linear interpolations inside the insertion disk. Nodules are therefore at most 5 slices (5 mm) thick. This is a stated limitation for nodules of 5 to <6 mm. Inserted nodules are written into copies of their LIDC training volumes, which replace the originals in the arm D training list. Boxes are centred on the site, with diameter/spacing in-plane and the diameter in z.
- Evaluation is unchanged: whole-volume sliding-window inference, then candidates (box centre, score) through the earlier-benchmark hit rule and evaluate.py, with the operating point at 1 FP/scan on LIDC validation.
- End point: D − A on the primary measure (NLST-501 <6 mm sensitivity) for the 3D detector, reported as a secondary analysis on generality. It is not part of the primary test.

**Order:** the YOLO queue (24 runs), then arm E (6 runs), then the 3D detector (6 runs). One GPU job at a time.

## Deviation note D1 (2026-12-12 01:51 UTC)
- **Realism gate run late.** Section 3 required the realism gate before detector training. It was missed and is run now, after the YOLO runs started. No <6 mm result had been computed when it was run. It remains report-only: no model, arm or setting is changed by it.
- **How it is built** (src/realism_gate.py):
  - Patches are 64³ at 1 mm. Real and synthetic nodules are built the same way: triplet slices, interpolated z±1.
  - Features come from the frozen FMCIB trunk.
  - Metrics: Fréchet distance on PCA-32 features, with a real-vs-real half-split reference; and a real-vs-synthetic logistic AUC, 5-fold grouped by participant.
  - Comparisons: arm D vs real nodules of 3 to <6 mm, and arm C vs all real nodules.
- **Frozen analysis script.** src/analyze.py implements sections 5, 7, A1 and A2. It was committed before any per-size result was computed, and was checked only on fabricated data.

## Amendment A3 (2026-12-15; approved by the first author; written after the run D_r3d seed 1 was seen to fail, and before any <6 mm result of the 3D detector was computed or viewed)

**State when written.** Four of the six 3D runs had been evaluated: A s0, D s0, A s1 and D s1. Only whole-set numbers were opened (CPM and sensitivity at 1 FP/scan, all sizes). D s1 scored CPM 0.000 on LIDC test and 0.001 on NLST-501. Its training ran all 30,558 iterations with no NaN loss. Its scores are almost flat (0.165–0.235 on LIDC validation, compared with 0.01–1.00 for the other runs). Mean training loss over the last 20% of iterations was 0.52, compared with 0.27–0.28 for arm A and 0.38 for D s0. Arm D started with a higher loss than arm A in both seeds.

**A3.1 The failed run is kept.** D s1 is not rerun, replaced or excluded from the main result. The A2.2 end point (r3d D − A, NLST-501 <6 mm, at 1 FP/scan) is the mean over all three seeds, D s1 included, as planned.

**A3.2 Added sensitivity analysis.** The A2.2 end point is also reported using only runs that learned. Definition, fixed now: a run did not learn if its candidate scores on LIDC validation span less than 0.5 (maximum − minimum). This uses validation data only. In that analysis, arm D is the mean of its learned seeds and arm A is the mean of all of its seeds. This analysis is labelled as added after the failure was seen. It does not replace A3.1.

**A3.3 Reporting.** The paper states how many 3D runs did not learn, per arm, with their training loss curves in the supplement. Training instability of the 3D detector with inserted nodules is reported as a result.

**A3.4 Unchanged.** The YOLO analyses, the primary end point and src/analyze.py up to this amendment are unchanged. The code for A3.2 is added as a separate function and committed before the last 3D run is evaluated.

## Amendment A4 (2026-12-16; requested by the first author after a blind mock review; written AFTER all 3-seed results, the <6 mm results included, were known, and before any seed 3 or 4 run was started)

**Reason.** The review noted that the differences (0.4 to 3.5 points) are of the same size as the variation between seeds, and that the confidence intervals do not include seed variation.

**A4.1 Runs.** Seeds 3 and 4 are added for YOLO11n and YOLO26n, arms A to E (20 runs). Recipe, data, thresholds and evaluation are unchanged. The number is fixed now: no further seeds are added whatever the result, and no run is dropped. A run that fails to learn (A3.2 rule) is kept and reported.

**A4.2 Analysis (src/analyze_a4.py).** The same contrasts (D−A, D−B, D−C, D−E) on NLST-501 nodules of 3 to <6 mm, with five seeds. The 95% CI comes from a two-level bootstrap (2,000 resamples, seed 17): participants are resampled, and seeds are resampled independently within each arm. Holm adjustment covers the eight contrasts of both detectors together. The same CI is given for D−A in nodules ≥6 mm. With five seeds, the seed part of the interval is itself imprecise; this is stated.

**A4.3 Reporting.** The original 3-seed analysis (results/analysis_36runs_3seeds.json) stays the protocol analysis and is reported. The five-seed analysis is reported next to it and labelled as added after the 3-seed results were known. If the two disagree, the paper says so, and the conclusion follows the more cautious one.

**A4.4 3D RetinaNet.** Its full results move to the appendix. The main text still states that it was run, that one arm D run failed, and where the results are. No 3D run is added.

## Amendment A5 (2026-12-17; written after the five-seed results and a second blind mock review, before any analysis below was computed)

All analyses here are post hoc, use stored outputs only, and are labelled exploratory. They do not replace the primary end point. No model is trained. All results are reported whatever their direction.

1. Contrasts D−A, D−B, D−C, D−E, B−A and E−A with five seeds and the two-level bootstrap, for nodules of 3 to <6 mm: (a) at the fixed LIDC-validation threshold, (b) at 1 FP/scan on NLST-501 (threshold of each run recomputed in every resample), (c) small-nodule CPM (mean sensitivity at 1/8 to 8 FP/scan on NLST-501). No multiplicity adjustment.
2. 2 × 2 comparison for D−A: three or five seeds, participant-only or two-level bootstrap.
3. Small-sample interval for the five-seed contrasts at the fixed threshold: seed-mean variance (unbiased, n−1) plus participant variance, with a t quantile and Satterthwaite degrees of freedom. If it disagrees with the bootstrap, the more cautious result is used.
4. Contrasts at the fixed threshold for nodules of 4.5 to <6 mm, and D−A for nodules ≥6 mm and solid nodules; D−A on LIDC test nodules <6 mm with five seeds.
5. Generator checks: AUC with interval for arm B, C and D against the same real nodules (<6 mm) if features allow; largest similarity of each generated nodule to the real training nodules.

**A5 addendum (2026-12-17, after the A5 results and a third blind review; before computing the items below).** Post hoc, exploratory, all reported: (6) t-based intervals (rule of item 3) also for the contrasts at 1 FP/scan and for small-nodule CPM, with Holm over the eight D contrasts; participant variance from a bootstrap with the trained models fixed; (7) nodules >=6 mm and 4.5 to <6 mm at 1 FP/scan; (8) paired AUC difference B against D; (9) requested diameters, and diameters measured by one fixed half-maximum rule on real and inserted nodules.

**A5 addendum 2 (2026-12-17, after a fourth blind review; before computing).** Post hoc: (10) nodules of 3 to <6 mm marked by at least 3 of the 4 NLST-501 readers, at the fixed threshold and at 1 FP/scan, t-based rule of item 6; nodules with fewer readers are then treated as irrelevant findings; (11) minimum detectable difference (80% power, two-sided 5%) from the t-based standard errors.


## Version history of the protocol file

| Commit | Time | Message |
|---|---|---|
| 664bc75 | 2026-12-11 04:19 UTC | This study Protocol v1, approved 2026-12-11; novelty scan; data gate script |
| 7ee1c2c | 2026-12-11 04:20 UTC | Protocol note N1: NLST-501 type availability rule (before miss profile) |
| 3ac6305 | 2026-12-11 06:02 UTC | Protocol amendment A1: target = nodules <6 mm (decision of the first author), before any model of this study or NLST detector output |
| d8aed8a | 2026-12-11 22:28 UTC | Protocol amendment A2: oversampling arm E and 3D RetinaNet second detector (before any <6 mm result) |
| 1a97bba | 2026-12-11 22:28 UTC | A2: correct timestamp to the commit time |
| 56e2800 | 2026-12-12 01:51 UTC | Deviation D1 (late realism gate); frozen analysis script before any per-size result |
| f5c42a4 | 2026-12-12 01:51 UTC | D1: timestamp = commit time |
| ee92a72 | 2026-12-15 10:27 UTC | Protocol Amendment A3: keep failed 3D run D s1, add learned-runs sensitivity analysis |
| c0c4e2b | 2026-12-16 06:18 UTC | Protocol Amendment A4: two more YOLO seeds, two-level bootstrap, 3D results to appendix (before any new run) |
| fd94021 | 2026-12-17 20:34 UTC | Amendment A5: post hoc analyses after blind review, fixed before computing them |
| df3277f | 2026-12-17 20:46 UTC | A5 addendum, fixed before computing |
| c0a0639 | 2026-12-17 20:51 UTC | A5 addendum 2 fixed before computing |
