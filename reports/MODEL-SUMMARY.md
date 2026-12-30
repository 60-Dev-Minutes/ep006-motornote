# MotorNote detection model: technical summary

> This describes the first model (v1), which earned the benchmark score. The app now uses v2: see `V2-RELIABILITY.md`.

**Headline:** 0.958 macro F1 (106 of 111 correct, 95.5%) on a sealed test set, against 0.872 for the baseline.
**Read it with this:** on 40 engine clips from outside the dataset, the app called 21 "knock". The score does not carry over to arbitrary recordings.

## Task and data
Classify a clip as healthy, engine knock or misfire. Labels are tags from public datasets, not mechanic diagnoses.
Data: KweriMoto Engine Sounds, 16 kHz mono, clips up to 10 s. After removing leaked clips, 480 real training clips; 103 clips for model
selection; 111 sealed test clips (53 healthy, 42 knock, 16 misfire).

## Pipeline
1. **Windows:** 2 s long, 1 s hop, mean removed.
2. **Features:** log-mel spectrogram, 64 bands from 50 to 7,600 Hz, 25 ms frames every 10 ms (64 x 198 per window), normalised per band.
3. **Network (C-res):** residual CNN trained from scratch. A 3x3 stem, then four stages of two residual blocks (24, 48, 96, 160 channels,
   halving resolution per stage), average pooling, dropout 0.3, three-way output. 1,238,779 parameters, 4.7 MiB as ONNX.
4. **Clip result:** average the window probabilities, take the highest.

## Training
AdamW (learning rate 0.001, weight decay 0.0001), batch 32, class-weighted cross-entropy, one random 2 s crop per clip per epoch, early stopping
(best epoch 60 of 76). Augmentation: room echo, coloured noise, random EQ, gain and frequency masking; no pitch or speed changes.
162 s on an RTX 2070 Max-Q laptop. It was picked by validation score from 12 candidates, then frozen before the test set was scored once.

## Results
| | Baseline (98k parameters) | C-res |
|---|---:|---:|
| **Test macro F1** | 0.872 | **0.958** |
| Test F1: healthy / knock / misfire | 0.917 / 0.850 / 0.848 | 0.951 / 0.953 / 0.970 |
| Validation macro F1, seed 606 | 0.850 | 0.895 |
| Validation, mean of three seeds | 0.826 | 0.879 |
| Extra knock clips caught | 27/38 | 33/38 |

Test gain +8.6 points, 95% interval +2.5 to +16.2. Validation is lower than test, so 0.958 may be on the lucky side for a set this small.

## Why 0.958 overstates it
- **Source shortcut:** in the real clips, every knock comes from AudioSet and every misfire from one Hugging Face set. A rule that sees only the source name, no
  audio, scores 0.867 on the same test.
- **Outside data:** 40 ESC-50 "engine" clips (condition unknown) under the app's rules: 21 knock, 4 healthy, 11 unclear, 4 no engine.
- **Healthy phone recordings (validation):** 4 of 12 shown as misfire.
- **Muffled audio (validation):** the score falls from 0.895 to 0.488 at phone-call bandwidth.
- No test yet on a real phone beside a car whose condition a mechanic confirmed.

## In the app
The network runs on the device through ONNX Runtime, with JavaScript and Python probabilities agreeing to about 1e-6. A second small network
(67k parameters) checks for an engine first: on unseen sounds it accepted 8/8 engines, 0/160 speech clips and 18/391 other sounds.
Results under 0.6 are shown as "No clear match".

## What would make it trustworthy
Healthy and faulty engines recorded on the same phones, with a mechanic confirming each, split by vehicle. Then retrain and test on unseen cars.

Sources: `results/score.json`, `results/extra_metrics.json`, `reports/external_engine_check.json`, `reports/app_rule_validation.json`,
`reports/stress_validation.json`, `reports/gate.json`. Full research report: `reports/EP006-REPORT.md`.
