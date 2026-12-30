# EP006 verdict: Platinum under the rules, not yet an engine diagnostician

**A small residual CNN scored 0.9582 macro F1 on the 111 sealed test clips, against 0.8720 for the frozen baseline.**
Gain: +8.62 percentage points, 95% paired interval +2.53 to +16.24, so strong evidence of improvement on this sample.
The award stands on the project's own rules after removing leaked training clips. It is not external validation.

| Measure | B0 | Finalist (C-res) |
|---|---:|---:|
| Validation macro F1, seed 606 (103 clips) | 0.8496 | 0.8946 |
| Validation, seeds 606 / 607 / 608 | 0.850 / 0.827 / 0.802 | 0.895 / 0.864 / 0.880 |
| **Test macro F1 (111 real clips)** | **0.8720** | **0.9582** |
| Recall healthy | 50/53 (94.3%) | 49/53 (92.5%) |
| Recall knock | 34/42 (81.0%) | 41/42 (97.6%) |
| Recall misfire | 14/16 (87.5%) | 16/16 (100%) |
| Healthy false alerts | 3/53 | 4/53 |
| Extra knock clips detected (95% interval) | 27/38 (55-83%) | 33/38 (73-94%) |
| Mixed 154-clip test, incl. synthetic | 0.7823 | 0.8650 |
| Balanced accuracy | 0.876 | 0.967 |
| Calibration error (10-bin) / log loss | 0.097 / 0.394 | 0.109 / 0.234 |
| Parameters | 98k | 1.24M (ONNX 4.7 MiB) |

Test confusion, rows = true label, columns = predicted (healthy, knock, misfire):
B0 `[50,2,1] [6,34,2] [0,2,14]`; finalist `[49,3,1] [1,41,0] [0,0,16]`.

## Biggest weakness: the benchmark can be gamed without hearing an engine
Every real knock clip comes from AudioSet and every misfire from one Hugging Face collection.
A rule that knows **only the source website** scores **0.8665** on the same test, about level with B0.
- Knock versus healthy is always also "source A versus source B or C" for real clips. This data cannot show whether the
  model learned knock or the recording pipeline.
- Misfire versus healthy within the Hugging Face source is a fairer test: finalist 26/28 correct on test, but only
  19/24 on clean validation (B0 20/24), where it did not beat B0.
- On validation, low-pass filtering at 3.4 kHz drops the finalist from 0.895 to 0.615, and a phone-call band to 0.488.
  Noise at 10 dB SNR drops it to 0.752, below B0 at 0.795.

- Added 30 December, after the medal run: on 40 engine clips from outside the dataset (condition unknown), the app called 21 knock.
  See `reports/external_engine_check.json`.

## Leakage found and handled
The published split treats each Hugging Face file as independent. Alignment found exact copies and what appear to be two
phones recording one engine at once: 22 train/test and 26 train/validation pairs.
All 41 related training clips were purged for both models. Eight validation clips related to test were excluded from selection.
Two or more recordings carry contradictory healthy/misfire labels (e.g. `healthy_058` = `misfire_044`).
Residual risk: different recordings of the same car cannot be detected from the available metadata.
Merging related test clips in the bootstrap gives an interval of +2.5 to +16.1 points.

## What each change contributed (validation, single seed; differences of a few points are within noise)
| Run | Seed | Val (103) | Val (111) | Worst recall | Params | Seconds | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 606 | 0.8496 | 0.8346 | 0.826 | 98k | 12 | 292 |
| B0 | 607 | 0.8268 | 0.8136 | 0.791 | 98k | 12 | 292 |
| B0 | 608 | 0.8017 | 0.7910 | 0.786 | 98k | 12 | 292 |
| A | 606 | 0.8115 | 0.7993 | 0.674 | 98k | 25 | 293 |
| B | 606 | 0.8370 | 0.8175 | 0.848 | 98k | 38 | 293 |
| C-res | 606 | 0.8946 | 0.8775 | 0.826 | 1,239k | 162 | 408 |
| C-res-att | 606 | 0.8795 | 0.8635 | 0.804 | 1,239k | 154 | 422 |
| C-res-top | 606 | 0.8557 | 0.8411 | 0.804 | 1,239k | 93 | 437 |
| C-ds | 606 | 0.8739 | 0.8581 | 0.860 | 67k | 76 | 433 |
| D-mnv3 | 606 | 0.8559 | 0.8411 | 0.826 | 929k | 45 | 333 |
| D-r18 | 606 | 0.8894 | 0.8733 | 0.826 | 11,178k | 66 | 482 |
| F-res-ema | 606 | 0.8891 | 0.8727 | 0.870 | 1,239k | 149 | 413 |
| F-res-ema-mix | 606 | 0.8739 | 0.8588 | 0.870 | 1,239k | 204 | 431 |
| F-res-ema-mix-syn | 606 | 0.8629 | 0.8410 | 0.783 | 1,239k | 310 | 450 |
| F-r18-ema-mix | 606 | 0.8874 | 0.8850 | 0.848 | 11,178k | 88 | 525 |
| C-res | 607 | 0.8635 | 0.8631 | 0.739 | 1,239k | 100 | 408 |
| C-res | 608 | 0.8800 | 0.8638 | 0.870 | 1,239k | 143 | 408 |

Augmentation alone did not help B0. The residual backbone with augmentation did. Synthetic knock helped B0+augmentation (A to B) but not the
residual model. Attention and top pooling, ImageNet pretraining, weight averaging and mixup gave no gain over plain C-res.
Arm E (distillation) was not run: the 12-fit budget was used and the winner is already small.

## Gates and what is blocked
| Gate | Status |
|---|---|
| Valid medal, both fault recalls >= 0.70, leakage audit | Pass, after purge |
| Data and model terms allow the intended use | **Not met**: HF source states no licence; YouTube audio belongs to uploaders |
| KMP integration | Not started: rights gate, and MotorNote-source.zip is not in this folder |
| OtoMobile transfer study | Blocked: the Zenodo record is access-restricted; no transfer result exists |

## Time and cost
Logged training time 28 min on an RTX 2070 Max-Q (laptop); wall time so far about 51 min; cash spend 0.
Human minutes and energy: unknown (not measured; please fill in). Dataset revision and digests: `reports/freeze_manifest.json`.
