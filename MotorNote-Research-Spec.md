# MotorNote • EP006
## Can AI improve engine sound detection in 60 minutes of human effort?

**Research specification 1.0 • 28 December 2026 • Martin Kambla • 60 Dev Minutes**

The first deliverable is a measured improvement over a reproducible automotive audio classifier trained on public recordings, or a documented failure to improve it. Only then investigate deployment of the winning model on a phone. The existing Kotlin Multiplatform app is a future inference host. Its hand-written sound checks do not classify engine conditions.

### 1. The experiment

A driver hears an unfamiliar sound for a second after turning the key. Could a pocket microphone eventually help them decide what to show a mechanic? Start by testing the narrower question the public labels support. Can a model distinguish recordings labelled healthy, engine knock and misfire, and can it beat a fixed baseline on unseen, non-synthetic recordings?

The labels describe supplied audio tags. They do not establish engine health, urgency, a failed part or cold-start performance. A car in an ordinary video may have a fault. Knock tags need not describe a verified mechanical diagnosis. Do not relabel generic knock as timing-chain or bearing failure. Do not imply the benchmark validates the Audi Q7 example.

**Order of work**

1. Audit public audio and lock the experiment.
2. Build a reproducible supervised baseline. Record its validation performance and freeze its checkpoint.
3. Improve the model on the GPU using training and validation only.
4. Freeze the winner, evaluate once and issue a medal or a no-medal result.
5. Test transfer to unrelated real recordings and report gaps. Prepare the export if justified.
6. Integrate the selected classifier into KMP only after the gates below. Treat workshop validation as separate work.

Count up to 60 minutes of human planning, prompting, monitoring, debugging and QA. Log actual minutes and any overrun. Machine execution can run longer. Separate GPU-active time, wall time, human time, energy if measured, hardware and cash costs. Do not estimate human effort from process timestamps. Record unknown values as unknown.

### 2. Medal rules, fixed before training

Primary score is **clip-level macro F1** on the 111 non-synthetic rows of the upstream test split. Compute each class F1 as 2TP / (2TP + FP + FN), using zero for an undefined value. Average the three F1 values equally. Score the frozen baseline and one preselected candidate on identical files.

| Award | Minimum candidate macro F1 | Additional requirement |
|---|---:|---|
| Bronze | 0.7500 | Beat the baseline |
| Silver | 0.8500 | Beat the baseline |
| Gold | 0.9000 | Beat the baseline |
| Platinum | 0.9500 | Beat the baseline |

Award the highest qualifying tier on unrounded values. A tie, regression or score below 0.75 earns no medal. Report the absolute score tier separately if the baseline already reaches it. If leakage, missing rows or test-driven tuning invalidates the run, withhold the medal. A clean, small positive gain can earn a medal even if statistically inconclusive. Mark that uncertainty prominently. Call only a positive paired interval excluding zero strong evidence of improvement on this sample. No award constitutes a world record, external validation or release approval.

**Example** — A baseline of 0.862 and candidate of 0.903 earn Gold with +4.1 percentage points. A candidate of 0.952 against 0.957 earns no medal. Both examples are hypothetical.

### 3. Primary data contract

Use [KweriMoto Engine Sounds](https://huggingface.co/datasets/rayyyyy007/kwerimoto-engine-sounds). The audited manifest has 1,067 clips and 721 distinct group identifiers. Its SHA-256 is `348880708e7aa362a291406c9be74f13fc7fa424c3862a751988e2667d50a9da`. Resolve the repository commit, record it and pin that snapshot. Confirm manifest bytes before audio processing. If main has changed, locate the matching historical revision or document a new protocol before proceeding. Never silently adjust the scorer.

| Split | Healthy | Real knock tag | Misfire | Synthetic knock | Use |
|---|---:|---:|---:|---:|---|
| train | 246 | 199 | 76 | 200 | 521 real examples, plus optional synthetic ablation |
| validation | 52 | 43 | 16 | 43 | 111 real examples for selection |
| test | 53 | 42 | 16 | 43 | 111 real examples for medals |
| real_test | 0 | 38 | 0 | 0 | Separate knock recall only |

The misleadingly named real_test split has no negatives and cannot determine false positives or three-class performance. Report hits out of 38 and a recall interval. Separately show the full 154-clip mixed test result for comparability. Never pool the 38 extra positives into the medal calculation. A single misfire prediction changes class recall by 6.25 percentage points.

**Acquisition example** — Run from the bundle root after installing huggingface_hub. Store original downloads outside version control. Review the card and upstream licences before use. The sources have mixed rights, including material without an explicit licence. Public access alone does not establish training, redistribution or commercial rights. Keep uncertain material out of any distribution. If lawful use of a required source cannot be established, report the blocker and keep any substitute benchmark separately named and unmedalled.

```python
from huggingface_hub import HfApi, snapshot_download
from pathlib import Path
from benchmark import audit
repo = "rayyyyy007/kwerimoto-engine-sounds"
rev = HfApi().dataset_info(repo).sha
print("Revision", rev)
root = Path(snapshot_download(repo, repo_type="dataset", revision=rev,
                              allow_patterns=["manifest.csv","README.md"]))
print(audit(root/"manifest.csv")[1])
# After provenance review, fetch training and validation first.
snapshot_download(repo, repo_type="dataset", revision=rev,
                  allow_patterns=["prepared/train/**","prepared/validation/**"])
```

**Leakage audit** — Validate every row, safe relative paths, decode success, duration, channels and sample rate. Check group, original recording, original sound overlay, video IDs and hashes across roles. Hash decoded PCM separately. The supplied digest column may describe source bytes. Check near duplicates using audio fingerprints and correlation of aligned overlaps. Group related synthetic mixtures with both parents. Freeze findings before modelling. Exact manifest checks in benchmark.py are only the first pass. Do not listen to held-out examples or extract features for optimisation. An isolated audit may check all splits for overlaps, returning only exclusion IDs and integrity counts. If an evaluation recording has a training relative, purge the relative before training both models. If the test population itself must change, report the new study separately.

**Shortcut risk** — Misfires originate from one upstream source. Some healthy and knock labels come from different recording pipelines. Fit a training-only metadata control using duration, original rate and source. Compare it on validation with the audio model. Never give filenames, source, clip length fields or vehicle tags to the scored neural model. Report per-source confusion and within-source healthy versus misfire. Use matched-duration and recording-quality stress tests. Document possible pretraining overlap with AudioSet. A group split cannot guarantee unseen vehicles.

### 4. GPU implementation brief

Discover OS, GPU, driver, CUDA, VRAM, storage and installed frameworks. Prefer a project-local Python 3.11 environment with compatible PyTorch and torchaudio, soundfile, scikit-learn, NumPy and a plotting library. Support Windows and Linux paths. Use existing compatible GPU packages where possible. Record exact versions and a lockfile. Verify accelerator execution with a short forward and backward pass. No paid compute, remote uploads or unrelated machine changes. If no GPU is usable, run CPU smoke tests and document the blocker.

Implement a resumable CLI for prepare, audit, train, validate, freeze, evaluate, export and report. Save commands, configuration hashes, dataset revision, seeds, optimizer state, metrics and checkpoints per run. Resume after interruption without changing data splits. Check reproducibility on a tiny subset and confirm the model can overfit a small balanced training batch. Test silence, all-zero gradients, NaNs, label order, short clips, duplicate group rejection, and equality between whole-file and streaming preprocessing.

**Frozen B0 model** — Train from scratch on non-synthetic train only. Use seed 606. Save the exact code and checkpoint before candidate search.

- Decode mono float32 PCM, deterministic anti-aliased resampling to 16 kHz. Remove DC per window. Use 2.0 second windows, 1.0 second hop at evaluation. Right-pad short clips with zeros. Include the last full window ending at the last sample exactly once. Train on one uniformly sampled crop per recording per epoch.
- Compute power spectrogram with 400-sample periodic Hann, 512-point FFT, 160-sample hop, no centering, 64 HTK mel bands from 50 to 7,600 Hz without mel normalisation. Natural log after flooring power at 1e-6. Per-band mean and standard deviation learned on training windows only. Save the exact matrix, window, scaling constants and normalization statistics.
- Four 3×3 padded convolution blocks with 16, 32, 64 and 128 channels, batch normalization, ReLU and 2×2 max pooling. Global average pooling, dropout 0.2, linear three-way head. Inverse-frequency weighted cross entropy. AdamW, learning rate 0.001, weight decay 0.0001, effective batch 32. Up to 40 epochs, patience 8 on real validation macro F1. Earliest maximum wins.
- Average class probabilities across windows per clip, then argmax. Never count windows as independent observations. Fix class order as healthy, engine_knock, misfire. No inference-time abstention on the medal task. This is a new reproducible baseline. Do not present it as the original authors' result.

**Improvement ladder** — Run B0 and at least two serious alternatives if feasible. Prioritise source robustness and a compact deployable model. Default search budget is 12 candidate fits, excluding B0 and stability checks. Stop early if the validation evidence stalls. Do not chase a test medal.

| Arm | Hypothesis and controlled change |
|---|---|
| A | Keep B0. Add random gain, small time shifts, limited band masking and training-only noise or room response. Avoid pitch changes that erase cadence. |
| B | Repeat A with synthetic knock added only to training, capped at 25% of each batch. Compare recall on real validation clips. |
| C | Replace the backbone with a small residual or depthwise CNN. Compare mean pooling with attention or top-window pooling to retain brief transients. |
| D | Try a pretrained audio encoder such as BEATs or PANNs. Train a frozen-feature head first, then selectively fine-tune. Check weight rights and AudioSet overlap. Treat suspected overlap as exploratory, ineligible for the medal unless resolved. |
| E | Distil a strong eligible teacher into a compact student using train only. Evaluate the student independently. Preserve the teacher score separately. |

Use mixed precision if stable. Reduce physical batch size with gradient accumulation under memory pressure. Keep preprocessing and evaluation fixed except for explicitly recorded candidate changes. Never let external evaluation audio enter augmentation. Run seeds 606, 607 and 608 for B0 and the validation finalist when feasible. Report validation dispersion. Score seed 606 only for both primary models. Do not cherry-pick seeds. Select the eligible candidate by real validation macro F1 at seed 606, then higher worst-class recall, then smaller model on ties. Freeze even if no challenger exceeds B0 on validation.

### 5. Final evaluation and evidence

Write a timestamped freeze manifest containing B0 and finalist run IDs, checkpoint digests, split hash, class map, preprocessing, aggregation and selected calibration rule. Save it before unsealing evaluation. Run a single final job, preserving all outputs. Do not retry different models on these labels. A documented infrastructure rerun may use only the frozen artifacts.

Export exactly one row per primary test file for each model. Use upstream file_name strings and softmax probabilities summing to one. Do not pass logits, labels inferred from paths, augmented rows or omitted abstentions.

```text
file_name,healthy,engine_knock,misfire
```

```sh
python benchmark.py data/manifest.csv results/baseline.csv results/candidate.csv > results/score.json
```

The bundled standard-library scorer checks the audited manifest, row identity and probabilities. It computes both confusion matrices, precision, recall, F1, macro F1, paired difference and a 95% percentile interval from 5,000 paired group resamples using seed 606. Replicates missing a class are skipped and counted separately via the valid count. The numeric award stays provisional until the integrity review passes. Also report healthy false-alert rate, each fault's false-healthy rate, balanced accuracy, calibration and uncertainty. Label the axes of every matrix. Include raw counts beside percentages.

### 6. Transfer study and diagnostic limits

Use [OtoMobile](https://zenodo.org/records/3382945) only after checking provenance, rights, overlap and the diagnosis mapping. Predeclare which examples genuinely match each label. Report counts and known-class recall only where supported. Keep unmatched faults as an out-of-scope challenge. A collection of faulty vehicles cannot establish specificity on healthy starts. If no valid matches exist, report that limitation. [DCASE](https://huggingface.co/datasets/renumics/dcase23-task2-enriched) can support method development, never automotive accuracy claims.

For future cold-start testing, collect consented mechanic-reviewed cases, including ordinary startup rattles, healthy engines, confirmed faults and paired repairs. Keep the same vehicle in one split. Hold out a workshop, engine family and phone type. Record engine temperature and microphone position. Evaluate short onset events separately from steady idle. The user's Audi is a personal demonstration only. A single anecdote cannot validate diagnosis.

### 7. KMP integration contract after research

Only proceed to prototype integration if the candidate earns a valid medal, both fault recalls are at least 0.70 on the primary set, all eligible splits pass the leakage audit, and model and data terms allow the intended use. These are project gates for an experimental build, not safety criteria. Otherwise preserve the research outputs, explain the gap and leave the existing app untouched. A failed improvement is a valid episode.

1. Export the frozen winner in FP32 to a supported mobile runtime format such as ONNX. Bundle model, model card, input and output tensor contracts, label map, normalization arrays, frontend constants, calibration, revision, licence notes and checksum. Target under 25 MiB and 200 ms per hop on a representative phone. Measure actual size, memory and latency. If a student or quantised model differs, report its performance separately. It does not inherit the teacher's medal.
2. Implement a shared Kotlin streaming frontend with the same resampling, DC removal, padding and timing. Connect Android and iOS inference behind a common interface. Reuse the existing recording, playback and reference controls. Train nothing on device. Keep handcrafted acoustic observations visually separate from model estimates.
3. Use at least 20 redistributable synthetic or authorised validation vectors. Compare intermediate features and class probabilities with Python. Require FP32 maximum absolute probability error ≤0.001 and identical top labels on non-tied vectors. Investigate discrepancies before enabling inference. Record platform-specific results. Do not claim device parity without actual device tests.
4. Display live provisional updates after 2 seconds and every second thereafter. The saved-file and stop-recording paths must reproduce offline clip aggregation. Keep a timeline for brief noises. Use a separately validated quality and out-of-distribution gate for an uncertain result. Softmax confidence alone cannot verify engine presence. Show “Insufficient evidence” when unsupported. Never display “safe to drive”.
5. Pilot only. Production use requires independent workshop evidence, verification of model rights, failure-mode review and device validation. Preserve local processing and explicit consent for any sharing.

### 8. Required project handback

| Artifact | Contents |
|---|---|
| README, environment lock and commands | Fresh setup, exact replay, GPU details, resume and smoke tests |
| Data audit | Pinned revision, licence findings, group audit, exclusions, source shortcuts, sample counts |
| Run ledger | Hypothesis, seed, checkpoint, validation score, cost, time, memory and failure notes per attempt |
| Frozen artifacts | B0 and finalist weights, preprocessing, model cards and immutable freeze manifest |
| Evaluation | Paired prediction CSVs, score.json, confusion matrices, validation learning curves, external results and error examples where authorised |
| EP006 report | A one-page verdict, medal or reason withheld, uncertainty, biggest failure, contribution of each change, actual time and costs |
| Mobile handoff | Export and parity evidence if eligible, otherwise the written blocker and work remaining |

**Scorecard to populate**

| Measure | B0 | Finalist |
|---|---:|---:|
| Validation macro F1 and seed spread | pending | pending |
| Non-synthetic test macro F1 | sealed | sealed |
| Healthy / knock / misfire recall | sealed | sealed |
| Extra knock positives detected out of 38 | sealed | sealed |
| Model size and inference latency | pending | pending |

Record paired gain in percentage points, 95% interval, eligibility, medal, human minutes, GPU hours, wall time and total spend. Keep results pending until executed. Do not automatically publish or push anything.

---

## Appendix • Existing phone prototype and downstream requirements

The following archived engineering notes preserve the original capture design, controls, signal checks and workshop plan. The research protocol above takes precedence for scope, execution order and scoring. The old absolute thresholds are engineering heuristics and are excluded from the competition.
## 60 Dev Minutes • EP006 • Product and engineering specification • 0.1

**Question** — Can an ordinary phone identify a sound worth checking when a parked car starts or idles?

**First use case** — A driver hears a brief rattle on a cold morning. They want to replay the sound, see when it appeared, compare it with another morning and show the recording to a workshop. A second use case is consistent intake recordings at a dismantler. No special hardware, account or connectivity should be necessary.

### 1. Decision boundary

The prototype reports acoustic observations. It cannot determine roadworthiness, exclude damage, predict a breakdown or verify that the input contains an engine. “No pattern flagged” means only that the listed rules did not fire. A recording of a fan might pass. A serious defect might be inaudible. A sharp sound can be a normal injector, a key ring or a phone being moved. Never give a drive/stop recommendation based on the score. Do not delay service for a warning light or concerning symptom in order to collect audio.

**Delivered** — Shared Kotlin analysis, Android and iPhone client source, local WAV recording, provisional results during capture, playback, import, history, deletion, export and one reference per mode. The Android APK is for evaluation. Device validation remains open on both platforms. No trained classifier is bundled.

**Subsequent research** — Fault recognition, automatic identification of engine type, RPM, cylinder-specific misfire, service recommendations, long-term trends, OBD-II and workshop integration. Each requires different ground truth.

### 2. User flows and acceptance criteria

| Action | Required outcome |
|---|---|
| Launch | No microphone access before an explicit request. Explain how to record outdoors while parked. |
| Choose Cold start | Capture 1–2 seconds of quiet, normal ignition, and at least 5 seconds after onset. Aim for 15 seconds total. |
| Choose Idle | Capture at least 6 seconds of steady idle. Analyse the last 3 seconds. |
| Tap Record | Request consent. On refusal, keep import available. Show elapsed time and recent levels. A user can stop early. |
| Capture | Recalculate after incoming buffers. Never show a usable reading on insufficient, overloaded or very faint input. Auto-stop at 30 seconds. |
| Leave app | Stop recording on Android pause and iOS background. Preserve any meaningful partial clip. Verify interruption behaviour on phones. |
| Import | Read RIFF/WAVE signed little-endian PCM16, mono or stereo, 8–96 kHz, at most 12 MiB. Average stereo channels and retain the first 30 seconds. Reject unsupported codecs. |
| Review | Distinguish insufficient evidence, a pattern worth reviewing and no threshold crossed. Show a reason and measured features. Playback uses the stored audio. |
| Set reference | Require a usable reading. One active reference per mode. A replacement leaves the previous WAV in history. Reopening a clip recalculates against the current reference. |
| Share or delete | Explicit user export only. Deleting the reference clears the comparison. No remote retention. |

A “cold start” is the user's choice. Audio alone cannot verify coolant temperature. Compare the same car under similar conditions. For the Q7 example, use a consistent cabin location with windows and ventilation in the same state. Do not infer that a noise is normal for a particular engine from another model year.

### 3. Architecture

| Layer | Implementation |
|---|---|
| Android 8+ | Kotlin Activity, AudioRecord mono 16 kHz, MediaPlayer, system document picker, private files and SharedPreferences |
| iOS 16+ | SwiftUI, AVAudioEngine hardware-rate mono first channel, AVAudioPlayer, Files import and ShareLink, Application Support and UserDefaults |
| Shared | Kotlin Multiplatform Engine and immutable Reading. The Apple bridge transports PCM bytes as Base64 to avoid per-sample Kotlin/Swift calls. |
| Persistence | Mode and epoch milliseconds in WAV filenames. Store only the active reference's filename per mode. Analysis is recomputed. |
| Privacy | No cloud processing, remote analytics, VIN, GPS or sign-in. Audio can capture speech. Export with consent. Recordings remain until deleted or app storage is cleared. |

Data path — microphone or WAV → PCM16 → 50 ms frames → quality checks → absolute and relative features → provisional or final reading → local playback and export. All readings use the same code. Rendering and storage are platform-specific. The current version performs analysis on the UI thread. Profile on older devices before release, especially large imports. Move work to a serial worker and cache reference features if measured latency threatens responsiveness.

### 4. Signal rules

All numbers below are adjustable engineering hypotheses. No threshold is calibrated against repair outcomes. dBFS measures digital amplitude and is affected by phone gain. It cannot be compared to a sound pressure meter.

| Check | Implementation and meaning |
|---|---|
| Adequacy | At least 6 seconds. Reject if over 0.2% of samples reach 99.5% of full scale, or if median final level falls below −55 dBFS. |
| Start onset | Median of first 0.5 seconds as ambient floor. Find four consecutive frames above both −55 dBFS and floor +10 dB. Require 5 seconds remaining. This locates a sound transition, potentially the starter, rather than proving combustion. |
| Sharp startup | Compare high-frequency energy fraction to final 3-second median. Count first 40 frames with over 7 dB extra brightness and crest factor over 10 dB. Review at 4 frames. Frames need not be adjacent. Do not interpret count as duration of a defect. |
| Brightness | Subtract a first-order 1.7 kHz low-pass from the input and take residual power relative to frame power in dB. |
| Idle variation | Difference between sorted frame levels at indices 54 and 6 of the final 60 frames. Review at 8 dB or 4 dB above reference. |
| Repeated impacts | At least 6 of 60 frames with crest factor ≥15 dB and peak >12 dB above final median. |
| High tone | Use upward crossing intervals in 20 sampled frames. Flag a highly periodic 750–3500 Hz signal agreeing within 8% in 12 or more frames. Sensitive to alarms and other pure tones. |
| Rhythm | Average into 1 ms bins, remove mean, measure maximum normalised autocorrelation for 10–56 ms lags in six half-second windows. Use upper median ×100. A reference ≥55 dropping by ≥25 points triggers review. This index is neither a probability nor RPM. |
| Other changes | Flag absolute brightness shift ≥6 dB or ≥3 additional sharp startup frames. Phone processing, wind, stereo cancellation and different microphones can change all metrics. |

### 5. Verification before a pilot

The supplied JVM checks exercise synthetic waveforms and input handling. They cannot validate a diagnostic claim. Run the same fixture files on both phones. Expect matching readings, except for formatting. Then test permission refusal, stopping at 30 seconds, a phone call, screen lock, incoming Bluetooth routes, interrupted saving, no disk space, history after restart, deletion of an active reference, export and offline use. Verify that the microphone indicator turns off. Measure end-to-end display latency and peak memory at 96 kHz. Initial goals are under 500 ms to update during capture and no lost buffers in 30 seconds. Record hardware, OS and app version for each test.

### 6. Workshop validation and machine learning

1. **Collect paired cases.** With consent, capture normal starts, suspected faults and a repeat after repair where available. Do not induce damage. Use a random vehicle ID. Record engine family, fuel, cylinders, cold/warm status, outside temperature, microphone position, distance, phone, audio route, background noise, observed symptoms and optional time-aligned OBD data.
2. **Establish labels.** Keep an acoustic tag separate from the mechanic's diagnosis. Use independent inspection, diagnostic measurements and repair outcome where available. Preserve uncertain cases. A missing fault code alone cannot establish health. Include benign injector ticking, normal cold fast idle, cabin chimes, wind, conversation and unrelated vehicles.
3. **Prevent leakage.** Group by vehicle and original recording before segmentation. Keep pre/post pairs together. Reserve a workshop and phone family for external testing. Lock thresholds on development data. Do not mix synthetic or relabelled copies into the independent test set.
4. **Compare models.** Start with these rules, then log-mel features plus a small classifier, then a pretrained audio encoder with a lightweight head. Compare generic classification to within-vehicle changes. Add a separate engine-presence and noisy-input rejection stage. For offline deployment evaluate a quantised model on both phone platforms with shared preprocessing and feature parity tests.
5. **Evaluate.** Report sensitivity per confirmed condition, specificity on benign starts, false alerts per 100 normal checks, precision at realistic prevalence, abstention rate, and macro F1. Include vehicle-level confidence intervals and separate results by device, fuel and temperature. Report startup findings separately from idle. Review every false reassurance. Never use a curated clip score as proof of prospective performance.
6. **Release decision.** Keep named faults disabled until independent vehicle tests support each label. Proposed research gates include at least 90% sensitivity and 90% specificity for a referral flag with uncertainty reported, no more than 15% abstention on in-protocol recordings, and a pre-agreed review of missed cases with mechanics. These are targets, not measured performance or a safety certification.

### 7. Dataset leads

- [Kwerimoto engine sounds](https://huggingface.co/datasets/rayyyyy007/kwerimoto-engine-sounds) includes real and synthetic sources. Use source-aware splits and inspect provenance.
- [OtoMobile](https://zenodo.org/records/3382945) is a small collection of diagnosed examples with operating context. Useful for exploratory listening, insufficient for deployment validation.
- [DCASE 2023](https://huggingface.co/datasets/renumics/dcase23-task2-enriched) provides an industrial anomaly detection exercise. It cannot measure automotive accuracy.

Check licensing, consent and redistribution rights before training or publishing. No external samples are included in this build.
