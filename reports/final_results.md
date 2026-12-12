# Final results (2026-12-07)

Results for review before the report is written. It supersedes `first_results.md`, which
covered the first two models only. Full output: `checkpoints/executed/evaluate_detectors.ipynb`
(local, not committed). The run script is `checkpoints/executed/run_final.sh`.

**Reading guide.** Unless stated otherwise, every number is on the **test split** (280 chips,
17.5 km², 203 location groups, **54 whales**, 240 boats). Brackets are 95% bootstrap confidence
intervals over location groups (500 resamples). Cutoffs were chosen on validation and applied
unchanged to test. Whales are the target class; boats are secondary.

---

## 1. Headline

1. **The detectors learn whales well above an untrained baseline.** Whale AP is 0.46–0.54 vs
   0.10 for a bright-blob detector. The baseline finds about as many whales at its best cutoff
   but raises ~20x the false alarms.
2. **The soft-voting ensemble (Faster R-CNN + DETR) scores the highest whale AP (0.54)**, but its
   gain over Faster R-CNN alone is not conclusive (+0.07 [−0.002, 0.13]).
3. **Labeled-whale count is the clearest limit.** Validation whale AP rises steadily from 58 to
   227 training whales with no plateau, and training AP stays far above validation (high
   variance).
4. **NIR input does not improve whale AP** once training is repeated with 3 seeds (0.49 ± 0.04 vs
   0.46 ± 0.06), nor against RGB with its first layer also trained (0.50 ± 0.04). The 3 local NIR
   runs find more whales at ~3x the false alarms, but Joe's NIR run does not.
5. **Training randomness alone moves test whale AP by about ±0.05.** Single-run differences
   smaller than that (Faster R-CNN vs DETR, weather augmentation on/off) are not evidence either
   way.
6. **Weather augmentation** doesn't change whale AP but reduces whale false alarms (−0.63/km²
   [−1.30, −0.10]).

---

## 2. Setup (for the methods section)

### Data and split

| Split | Chips | Whales | Boats | Use |
|---|---|---|---|---|
| Train | 1,400 | 227 | 650 | Fitting |
| Validation | 283 | 59 | 154 | Hyperparameter search, epoch selection, cutoffs, learning curve |
| Test | 280 | 54 | 240 | Final scores only |

- 500 × 500 px SkySat chips at 0.5 m/px (4 bands: B, G, R, NIR), from West Maui, 2021–2023, plus
  the 144 original chips.
- **Grouped split**: chips from the same day whose footprints overlap stay in one split
  (StratifiedGroupKFold, seed 42), so the same animal or patch of water is never in two splits.
- Labels are **points**. They become fixed-size training boxes (32 px), and scoring matches a
  detection to a point within **10 m**.
- 22 / 11 / 11 "possibly a whale" points (certainty 0) are ignored in train / val / test.
  Separate uncertain-whale chips (279 whales) are scored only in section 9.

### Models

| | Faster R-CNN (CNN baseline) | Conditional DETR (transformer) |
|---|---|---|
| Pretrained weights | ResNet-50 FPN v2, COCO | `microsoft/conditional-detr-resnet-50`, COCO |
| Input scale | 1.0 (500 px) | 1.6 (800 px) |
| Learning rate / weight decay | 9.3e-5 / 3.7e-5 | 9.5e-5 / 5.8e-5 |
| Water chips per epoch | as in the data | reduced to 30% |
| Extra tuned settings | smallest anchor 32, 3 backbone stages trained | — |
| Search | Optuna TPE, 15 trials × 8 epochs, median pruning | 15 trials × 15 epochs |
| Final training | ≤24 epochs, patience 6 (trained 24) | ≤60 epochs, patience 12 (trained 50) |
| Fixed | AdamW, 5% warmup + cosine, batch 4, AMP, flips/rot90, weather aug | same, grad clip 0.1 |

Selection metric: validation mean AP (whale + boat).

**Variants (all reuse Faster R-CNN's split and tuned settings, no new search):**
- **RGB+NIR**: 4th input channel, first-conv NIR weights copied from red (Joe's code). The NIR
  model trains its first conv layer; the RGB model keeps it frozen.
- **First-layer control**: RGB input with the first conv layer trained (`TRAIN_CONV1=True`), so it
  differs from RGB+NIR only in the input band. Seeds 42, 1, 2.
- **Seed repeats**: training seeds 42, 1, 2 for RGB and RGB+NIR. The split and band stretch are
  unchanged; initialization, batch order and augmentation change.
- **Learning curve**: 25 / 50 / 75 / 100% of training location groups (nested subsets).
- **Ensemble**: no training. Per chip and class, detections within 10 m are clustered, and the
  score is the mean of the two models' best scores (0 if a model missed it).
- **Blob baseline**: no training. Local brightness anomaly (z > 6), each blob scored by its peak.

### Operating points (cutoffs, chosen on validation)
- **find**: maximize F2 (recall weighted 4x precision). This is the main cutoff.
- **review**: the most whales found within 16 false alarms/km² (about one per chip).
- **count**: predicted total equals true total. Used only for counting.

---

## 3. Main whale results (test)

| Method | Whale AP | Recall (find) | Precision (find) | False alarms/km² (find) | Recall (review) | FA/km² (review) |
|---|---|---|---|---|---|---|
| Blob baseline (no training) | 0.10 [0.03, 0.26] | 0.48 [0.31, 0.64] | 0.05 [0.02, 0.22] | 25.5 [7.9, 41.9] | — | — |
| Faster R-CNN | 0.47 [0.29, 0.66] | 0.44 [0.27, 0.63] | 0.52 [0.34, 0.69] | 1.3 [0.5, 2.4] | 0.74 [0.60, 0.90] | 10.6 |
| Faster R-CNN (RGB+NIR) | 0.52 [0.37, 0.70] | 0.59 [0.45, 0.76] | 0.33 [0.20, 0.46] | 3.8 [2.6, 5.4] | 0.78 [0.66, 0.92] | 13.1 |
| Conditional DETR | 0.46 [0.29, 0.64] | 0.44 [0.25, 0.65] | 0.65 [0.45, 0.85] | 0.7 [0.2, 1.6] | 0.57 [0.40, 0.77] | 9.5 |
| **Ensemble (soft vote)** | **0.54 [0.37, 0.72]** | 0.57 [0.41, 0.77] | 0.43 [0.28, 0.57] | 2.3 [1.2, 4.0] | 0.74 [0.59, 0.90] | 10.7 |

One SkySat scene is ~65 km², so 1 false alarm/km² ≈ 65 per scene.

![Precision-recall curves, test](figures/final_pr_curves.png)

**Observations**
- The baseline's recall is comparable, but its precision is 5% vs 33–65%. **The value of learning
  is precision.** The models tell whales apart from whitecaps, glint and boats.
- Faster R-CNN and DETR are tied on AP. DETR is the most precise at the find cutoff, but it
  reaches only 57% recall at the review budget, vs 74% for Faster R-CNN. For a recall-first
  review, Faster R-CNN or the ensemble is the better choice.
- The table's RGB+NIR row is one seed (42). Section 5 has the 3-seed comparison.
- All AP intervals overlap; with 54 test whales, single-split differences below ~0.1 AP are hard
  to resolve.

---

## 4. Seed-to-seed variation (3 training seeds each)

| Model | Seed | Val whale AP | Test whale AP | Recall (find) | Precision (find) | FA/km² |
|---|---|---|---|---|---|---|
| RGB | 42 | 0.442 | 0.466 | 0.44 | 0.52 | 1.26 |
| RGB | 1 | 0.449 | 0.512 | 0.30 | 0.76 | 0.29 |
| RGB | 2 | 0.434 | 0.401 | 0.35 | 0.37 | 1.83 |
| RGB+NIR | 42 | 0.409 | 0.519 | 0.59 | 0.33 | 3.77 |
| RGB+NIR | 1 | 0.396 | 0.441 | 0.54 | 0.27 | 4.46 |
| RGB+NIR | 2 | 0.426 | 0.501 | 0.63 | 0.39 | 3.09 |
| RGB, first layer trained | 42 | 0.402 | 0.463 | 0.46 | 0.51 | 1.37 |
| RGB, first layer trained | 1 | 0.434 | 0.531 | 0.43 | 0.74 | 0.46 |
| RGB, first layer trained | 2 | 0.427 | 0.512 | 0.44 | 0.69 | 0.63 |

| Mean ± SD (n=3) | Val whale AP | Test whale AP | Recall (find) | Precision (find) | FA/km² |
|---|---|---|---|---|---|
| RGB | 0.442 ± 0.008 | 0.460 ± 0.056 | 0.36 ± 0.08 | 0.55 ± 0.20 | 1.1 ± 0.8 |
| RGB+NIR | 0.410 ± 0.015 | 0.487 ± 0.041 | 0.59 ± 0.05 | 0.33 ± 0.06 | 3.8 ± 0.7 |
| RGB, first layer trained | 0.421 ± 0.017 | 0.502 ± 0.035 | 0.44 ± 0.02 | 0.65 ± 0.12 | 0.8 ± 0.5 |

**Observations**
- Test whale AP for the *same* RGB model spans 0.40–0.51 across seeds. Validation AP is far more
  stable (±0.01). Separately, the find cutoff is set on only 59 validation whales, and
  small shifts in where it lands move test recall and precision a lot (AP uses no cutoff).
- **This is the measured noise floor for every single-run comparison in the project.**

---

## 5. Ablation: NIR input

| | RGB | RGB+NIR | Read |
|---|---|---|---|
| Test whale AP (3 seeds) | 0.46 ± 0.06 | 0.49 ± 0.04 | No difference beyond seed noise |
| Val whale AP (3 seeds) | 0.44 ± 0.01 | 0.41 ± 0.02 | NIR slightly *lower* on validation |
| Recall at find cutoff | 0.36 ± 0.08 | 0.59 ± 0.05 | Higher in all 3 local runs, not in Joe's |
| Precision at find cutoff | 0.55 ± 0.20 | 0.33 ± 0.06 | Lower in all 3 local runs, not in Joe's |
| Whale FA/km² at find cutoff | 1.1 ± 0.8 | 3.8 ± 0.7 | ~3x |

Paired single-seed test (seed 42 vs seed 42): whale AP +0.05 [−0.09, 0.17], recall +0.15
[0.06, 0.26], whale FA/km² +2.5 [1.2, 3.9].

**Observations**
- NIR does not rank whales better (AP), and validation even favors RGB slightly. On validation the
  NIR models produce score distributions for which the F2-optimal cutoff sits lower, so they flag
  more. Whether that is useful depends on the review budget: at the fixed review budget the two
  are close (recall 0.78 vs 0.74).
- Where NIR's extra recall shows on test: calm water (0.74 vs 0.61) and medium water (0.33 vs
  0.19), seed 42.
- **Joe's run, re-evaluated here from his checkpoint** (his machine, same code, split, settings
  and seed 42 as the local `frcnn_rgbnir`): val whale AP 0.491, test 0.546, recall 0.46, precision
  0.68, 0.69 false alarms/km² at the find cutoff. It is the best whale AP of the ten full-data Faster R-CNN
  runs on both splits, and unlike the local NIR runs it lands at a precise, low-false-alarm operating point.
- **With all four NIR runs:** test whale AP 0.50 ± 0.05 vs RGB 0.46 ± 0.06, a gap smaller than the
  run-to-run spread. Conclusion: no reliable NIR effect on AP *or* on the operating point.
  Same code and seed on two machines gave val 0.41 vs 0.49: GPU
  nondeterminism and library versions make runs irreproducible across machines (Reproducibility).
  Still worth asking him whether it was his only run.
- **First-layer control (2026-12-09).** RGB with the first conv layer trained, 3 seeds (section 4).
  - Against plain RGB: test whale AP +0.04 on average (−0.003, +0.02, +0.11 by seed), val −0.02.
    The splits disagree in direction, so there is no clear effect of training that layer on AP.
  - Against RGB+NIR (the matched comparison): NIR − control is −0.015 test AP on average (+0.06,
    −0.09, −0.01) and −0.01 val. No NIR gain in AP.
  - Operating point: the control stays at recall 0.44 and 0.8 false alarms/km², far from the
    local NIR runs (0.59 and 3.8). Training the layer does not explain that shift. Joe's NIR run
    (0.46 and 0.69) looks like the control, so the band isn't shown to cause it either.
- A plausible but untested explanation for the lack of gain: water absorbs NIR, so it helps
  only for surfaced animals, and the new first-layer weights must be learned from ~1,400 chips.

---

## 6. Ensemble vs Faster R-CNN alone (paired, seed 42)

| Metric | Ensemble | Faster R-CNN | Difference [95% CI] |
|---|---|---|---|
| Whale AP | 0.536 | 0.466 | +0.071 [−0.002, 0.133] |
| Whale recall (find) | 0.574 | 0.444 | **+0.130 [0.024, 0.261]** |
| Whale FA/km² (find) | 2.34 | 1.26 | +1.09 [0.50, 1.89] |
| Boat AP | 0.330 | 0.278 | +0.052 [0.007, 0.068] |

**Observations**
- The ensemble finds more whales at the find cutoff (interval excludes 0) at the cost of ~1 more
  false alarm per km². The AP gain is borderline.
- The +0.07 is about one seed-SD of Faster R-CNN's test AP, and the ensemble was built from one
  seed of each model. "Suggestive, not conclusive."
- **Follow-up check across seeds (section 13b of the notebook, fig 8):**

  | Ensemble | Comparisons with a gain | Mean whale AP gain ± SD | CI excludes 0 | Ensemble AP range |
  |---|---|---|---|---|
  | Faster R-CNN seed k + DETR (3) | 3 of 3 | +0.073 ± 0.029 | 1 of 3 | 0.50–0.56 |
  | Faster R-CNN + Faster R-CNN (3 pairs, 6 comparisons) | 5 of 6 | +0.044 ± 0.044 | 2 of 6 | 0.49–0.53 |
  | Single Faster R-CNN (3 seeds) | — | — | — | 0.40–0.51 |

  Soft voting reliably helps and makes results steadier. Most of the gain comes from averaging any
  two models; pairing with DETR adds ~0.03, which fits complementary errors but is within noise.
- Biggest gains by condition: medium-rough water 0.38 vs 0.19, calm 0.71 vs 0.61, mid sun 0.74 vs
  0.59.

---

## 7. Ablation: weather augmentation (DETR, seed 42, paired)

| Metric | With | Without | Difference [95% CI] |
|---|---|---|---|
| Whale AP | 0.456 | 0.459 | −0.003 [−0.083, 0.067] |
| Whale recall (find) | 0.444 | 0.407 | +0.037 [−0.082, 0.152] |
| Whale FA/km² (find) | 0.74 | 1.37 | **−0.63 [−1.30, −0.10]** |

**Observations**
- No effect on finding whales; fewer false alarms from clutter. Single seed per arm, so the
  false-alarm result is the one to state, with that caveat.
- Medium water recall 0.29 with vs 0.19 without (21 whales); heavy haze 1.00 vs 0.83 (6 whales).
  Too few whales to claim.

---

## 8. Learning curve and train/val/test (bias vs variance)

| Training groups | Chips | Whales | Train whale AP | **Val whale AP** | Val boat AP | Epochs |
|---|---|---|---|---|---|---|
| 25% | 360 | 58 | 0.71 | **0.30** | 0.93 | 22 |
| 50% | 679 | 99 | 0.60 | **0.34** | 0.93 | 15 |
| 75% | 1,024 | 151 | 0.66 | **0.39** | 0.92 | 20 |
| 100% | 1,400 | 227 | 0.80 | **0.44** | 0.94 | 24 |

![Learning curve](figures/final_learning_curve.png)

| AP | Faster R-CNN | RGB+NIR | Conditional DETR |
|---|---|---|---|
| Whale, train (227) | 0.80 | 0.78 | 0.87 |
| Whale, val (59) | 0.44 | 0.41 | 0.41 |
| Whale, test (54) | 0.47 | 0.52 | 0.46 |
| Boat, train (650) | 0.97 | 0.97 | 0.98 |
| Boat, val (154) | 0.94 | 0.95 | 0.96 |

**Observations**
- **Whales: high variance.** There is a train-val gap of ~0.35–0.45 at every data size, and
  validation AP rises roughly linearly with labeled whales (+0.14 from 58 to 227) with no
  plateau. Per lesson 3.0: a persistent gap with a still-rising validation curve means more data
  (or regularization) should help.
- **Boats: saturated.** Train and val are both ~0.93–0.97 from 25% upward. More boat labels
  wouldn't help.
- Val ≈ test for every model, so model selection didn't overfit the validation split.
- One run per point. The training curve is noisy (0.71 at 25% vs 0.60 at 50%), so read the shape,
  not individual steps.

---

## 9. What makes a whale easy or hard (find cutoff, seed 42)

### By annotator certainty

| Certainty | Whales | Faster R-CNN | RGB+NIR | DETR | Ensemble |
|---|---|---|---|---|---|
| 2 "clearly a whale" | 13 | 0.69 | 0.62 | 0.54 | 0.69 |
| 1 "likely" | 41 | 0.37 | 0.59 | 0.41 | 0.54 |
| 0 "possibly" (separate chips, never trained on) | 279 | 0.32 | 0.52 | 0.33 | 0.53 |

### By conditions (whale recall)

| Subgroup | Whales | Faster R-CNN | RGB+NIR | DETR | Ensemble |
|---|---|---|---|---|---|
| Calm water | 31 | 0.61 | 0.74 | 0.55 | 0.71 |
| Medium water | 21 | 0.19 | 0.33 | 0.29 | 0.38 |
| Rough water | 2 | 0.50 | 1.00 | 0.50 | 0.50 |
| Clear | 48 | 0.40 | 0.54 | 0.38 | 0.52 |
| Heavy haze | 6 | 0.83 | 1.00 | 1.00 | 1.00 |
| Low sun | 15 | 0.33 | 0.47 | 0.27 | 0.33 |
| Mid sun | 27 | 0.59 | 0.67 | 0.56 | 0.74 |
| High sun | 12 | 0.25 | 0.58 | 0.42 | 0.50 |

**Observations**
- Clear whales are found ~2x as often as "likely" ones for the RGB models. Many misses are faint,
  partly submerged animals that annotators also flagged as uncertain.
- **Rough or medium water is the clearest failure condition** (19–38% recall vs 55–74% in calm).
- Heavy-haze recall is high but rests on 6 whales from one or two captures. Don't claim haze
  robustness.
- High-sun recall is low for Faster R-CNN (0.25), plausibly from glint. 12 whales, so suggestive
  only.
- Per date, recall ranges from 0% to 100% on 1–15 whales per date. Performance depends on the
  capture, and per-date numbers are too small to rank.

![Missed whales, Faster R-CNN](figures/final_missed_whales.png)

### Whales detected as boats (Faster R-CNN, find cutoffs)

Checks a teammate's idea that the boat class pulls whale learning off course. Each scored whale is
put in one bin. "Found" uses the evaluation's one-to-one matching, so it equals the reported recall
(24/54 = 0.44). The other bins describe what is within 10 m of each whale that was not found:
a whale detection already credited to a neighboring whale ("shared"), only a boat detection
("boat only"), or no detection above either cutoff ("nothing").

| Model | Split | Whales | Found | Not found: shared | Not found: boat only | Not found: nothing |
|---|---|---|---|---|---|---|
| Faster R-CNN | val | 59 | 27 | 2 | 0 | 30 |
| Faster R-CNN | test | 54 | 24 | 2 | 7 | 21 |
| DETR | val | 59 | 27 | 2 | 1 | 29 |
| DETR | test | 54 | 24 | 2 | 4 | 24 |

- The 7 Faster R-CNN boat-only whales come from 6 distinct boat detections (cases 2 and 3 share one).
- No *labeled* boat is within 30 m of any test whale. An unlabeled boat is still possible.
- The 7 Faster R-CNN cases span 6 location groups and 5 dates (not one scene); 6 of 7 are "likely"
  (certainty 1). Boat scores 0.20–0.97, whale scores ≤ 0.27.
- By eye (appendix figure): most are bright, compact, boat-like objects. Cases 2–3 are **one**
  object carrying **two** whale points a few meters apart, with a cast shadow (something above the
  water), on a chip with 9 whale labels
  (`skysat/20220129_204113_ssc2_u0002_pansharpened_c3790_r3362`): a possible label error worth
  checking with HIMB.
- Reading: most whales not found (21 of 30 for Faster R-CNN, 24 of 30 for DETR) have no detection
  of either class nearby, so whale-boat confusion is not the main problem. The confused cases look
  ambiguous and boat-like. This doesn't show what training without boats would do; that needs
  retraining and wasn't tested.

![Whales detected as boats](figures/appendix_whales_as_boats.png)

---

## 10. Counting whales per capture (count cutoff)

| | Predicted / true | Mean abs. error per capture | Captures counted exactly |
|---|---|---|---|
| Faster R-CNN | 39 / 54 | 0.92 | 52% |
| RGB+NIR | 35 / 54 | 1.40 | 40% |
| DETR | 37 / 54 | 1.08 | 40% |
| Ensemble | 45 / 54 | 0.92 | 48% |

All models undercount (25 captures); the ensemble comes closest in total.

![Counting](figures/final_counting.png)

---

## 11. Boats (secondary)

- Validation boat AP is 0.94–0.96; test boat recall on SkySat scenes is 0.94–1.00 (24 boats).
- Test boat AP looks low (0.25–0.35) because **216 of 240 test boats are from one marina location
  (`original_loc67`)** where most docked boats are unlabeled, so correct detections count as false
  alarms. Report boats with the marina separated (see `first_results.md`, marina figure).

---

## 12. DETR attention

![DETR cross-attention](figures/final_detr_attention.png)

Last-decoder-layer cross-attention of the top query (mean over heads). For the report's
DETR-analysis paragraph: check whether attention sits on the animal in found cases and spreads
over glint or haze in the hard ones.

---

## 13. Limitations (draft list)

1. **Few test whales (54)**: wide intervals, and AP differences under ~0.1 are unresolved.
2. **Training randomness**: ±0.05 test whale AP across seeds. Faster R-CNN vs DETR, weather
   augmentation and the ensemble are single-seed comparisons.
3. **Cutoffs from 59 validation whales** shift between seeds, so the recall/precision at a cutoff
   is less stable than AP.
4. **Labels**: one annotator pass per scene, about half the whale points are "possibly", and
   "water" means "cell scanned, nothing marked", so a false alarm may be a missed whale.
   Precision is a lower bound.
5. **Point labels**: boxes are invented (32 px), and scoring is by a 10 m distance.
6. **Marina**: incomplete boat labels at one location dominate test boat scores.
7. **Distribution**: one region (West Maui), 2021–2023, mostly 2022/2023 captures. Nothing here
   tests other sites, seasons or sensors.
8. **Test reuse**: the test split was first scored for Faster R-CNN and DETR on Nov 16; the
   ensemble, NIR, seed and first-layer control runs were scored later. None was tuned on test (all settings and cutoffs
   come from validation), but the test set has been consulted more than once.
9. **NIR comparison**: the RGB model freezes its first conv layer and the NIR model trains it. The
   first-layer control (section 5) removes this difference; three seeds still can't resolve AP
   effects smaller than about ±0.05.

---

## 14. Changes from the proposal

- Scope narrowed per professor feedback: one CNN detector + one DETR. Handcrafted features
  (HOG/LBP/GLCM + SVM/RF/XGBoost), YOLO, RetinaNet, stacking, dehazing/deglinting filters and
  TreeSHAP were dropped.
- Kept: Optuna tuning, scene-grouped evaluation (one grouped split, not cross-validation),
  per-condition results, the weather augmentation ablation, NIR (as an input channel, not
  deglinting).
- Added: ensemble (soft voting), seed repeats, learning curve, blob baseline.
- Data: the proposal says 93 scenes; 67 are annotated (60 usable).

---

## 15. Questions to discuss

1. **Headline model for the report**: Faster R-CNN (simplest, recall-first), or the ensemble
   (best AP, not conclusively better)?
2. **How to frame NIR**: "no reliable gain in AP, also against the first-layer control"? Ask Joe whether his run was a
   single run.
3. **Single-seed DETR**: is it worth 2 DETR seed repeats (~3 h each locally) to firm up Faster
   R-CNN vs DETR and the weather ablation, or state it as a limitation? Recommendation: state it.
4. **Boats**: report the marina-separated numbers only, or drop boats to a short paragraph since
   whales are the goal?
5. **Uncertain whales**: are the 52–53% "possibly" recalls for NIR / ensemble a feature
   (candidates for review) or a sign of over-flagging?

---

## Reproducibility

- Branch `final-eval`. Notebooks: `notebooks/train_faster_rcnn.ipynb`, `notebooks/train_detr.ipynb`,
  `notebooks/evaluate_detectors.ipynb`. Shared code: `src/whaleboat/`.
- Run folders (local, `checkpoints/`): `frcnn_main`, `frcnn_seed{1,2}`,
  `frcnn_rgbnir{,_seed1,_seed2}`, `frcnn_conv1{,_seed1,_seed2}`, `frcnn_frac{25,50,75}`, `detr_main`, `detr_noweather`. Each
  holds `run.json` (split, band stretch, params, seeds, history, validation metrics) and
  `detector.pt`.
- Hardware: RTX 2060 Max-Q (6 GB), PyTorch 2.14.1; Faster R-CNN ~1 h, DETR ~3 h per final run.
- Seeds: split/search/band stretch 42; training seeds 42, 1, 2.
