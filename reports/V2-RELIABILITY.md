# v2: trading benchmark score for fewer false alarms

**The first model (v1, 0.958 on the benchmark) called 227 of 320 ordinary idling cars "knock" under the app's rules.** It had learned recording style.
v2 calls 0 of 80 held-out cars from that set a fault, but it misses more real knocks. The app now uses v2.

## New data
| Source | Used | Licence | Note |
|---|---|---|---|
| [Sounds of Vehicle Internal Combustion Engines](https://zenodo.org/records/18777405) | 320 idling cars: 189 train, 45 validation, 80 test, 6 dropped at the borders | CC BY 4.0 | Split by contiguous recording number, so repeats of one car should stay together |
| [FSD50K](https://huggingface.co/datasets/Fhrozen/FSD50k) engine clips | 98 train, 13 validation, 41 test | CC0 or CC BY per clip, credits in `fsd50k_engine_clips.json` | Split by uploader; clips describing faults removed |
| [ESC-50](https://github.com/karolpiczak/ESC-50) engines | 40, test only for this classifier | CC BY-NC | Uploaders excluded from FSD50K training |

These engines were added as "healthy", but nobody inspected them. Some may have faults.

## What changed
Rules in `v2.py` were fixed before training. Ordinary-engine sound is mixed under 60% of training clips of every class, so the background no longer gives
away the label. Random band limits imitate different microphones. Five variants were trained; the pre-set score picked `mix-band-ds`, a depthwise CNN with
67k parameters (0.3 MiB). The fault threshold was set on validation. Tests were opened once.

## Test results, classifier alone
Recordings shown as a fault:

| Ordinary engines | v1 | v2 |
|---|---:|---:|
| Garage petrol cars | 18/31 | **0/31** |
| Garage diesel cars | 44/49 | **0/49** |
| FSD50K (new uploaders) | 10/41 | 7/41 |
| ESC-50 | 22/40 | 12/40 |

| Known faults and benchmark | v1 | v2 |
|---|---:|---:|
| Knock found, benchmark test | 38/42 | 29/42 |
| Knock found, extra clips | 31/38 | 26/38 |
| Knock shown as healthy, both sets | 6/80 | 19/80 |
| Misfire found | 15/16 | 16/16 |
| Benchmark macro F1 (highest class) | **0.958** | 0.899 |

The benchmark test had already been opened for v1, so v2's figure is descriptive and earns no medal. The medal stays with v1.

## Limits
- **0/80 is probably flattering.** Training used the same garage and recorder. The independent sets improved less: 32/81 to 19/81.
- **Some of the gain is the model learning that recorder.** Knock clips mixed into garage cars at equal loudness were found 26 times out of 80
  (`v2_probe.json`). v1's 72/80 there is not comparable, since it called most garage cars knock anyway.
- Knock examples still come only from AudioSet, and misfire only from one Hugging Face collection.

## Best next data
1. **[Acoustic Fault Dataset of an Internal Combustion Engine](https://ieee-dataport.org/documents/acoustic-fault-dataset-internal-combustion-engine-under-controlled-conditions-ignition):**
   real misfires made by disconnecting spark plug leads on a Ford Fiesta 1.6. 2,148 one-second samples, CC BY 4.0, IEEE DataPort subscription needed. One car, so best as a test.
2. **[OtoMobile](https://zenodo.org/records/3382945):** 65 recordings with a mechanic-sourced diagnosis. Access must be requested.
3. **Our own recordings:** healthy and faulty cars on the same phones, each confirmed by a mechanic. Nothing found online replaces this.

Checked and not used: [DG-VAF](https://zenodo.org/records/25487279) diesel generators (5 kHz sampling is too low), a marine engine set (no audio),
procedural engine sounds (synthetic, no faults).
