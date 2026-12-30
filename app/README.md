# MotorNote app (experimental)
Records up to 30 s, compares the sound with the frozen EP006 classifier on the device, and keeps recordings locally with playback,
vehicle details, the mechanic's finding, sharing and deletion. Same code in the browser and in the Android APK. The APK has no INTERNET permission.

Model weights are **not in Git** (source audio rights are unclear), so a fresh clone needs them rebuilt from the repo root:
```sh
python gate.py ds            # engine-presence gate; needs ESC-50 and LibriSpeech dev-clean under external/
python build_model.py        # writes app/www/model from runs/ and export/
mkdir -p external/npm app/www/vendor && cd external/npm && npm pack onnxruntime-web@1.20.1 && tar xzf onnxruntime-web-1.20.1.tgz && cd ../..
cp external/npm/package/dist/{ort.wasm.min.mjs,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} app/www/vendor/
```
Run in a browser: `python app/serve.py`, then open http://localhost:8606. Build the APK: `python app/build_apk.py` (debug-signed, Android 10+).
Tests: `pip install playwright websocket-client`, then `python app/browser_test.py`; `python app/build_apk.py --test` and `python app/android_test.py emulator-5554 SHOT_DIR`.

## How a result is decided
Too short (<6 s), too quiet or overloaded -> no engine heard (gate) -> muffled audio -> no class above 0.6 -> otherwise the closest class.

| Check | Result |
|---|---|
| Gate on unseen sounds (ESC-50 fold 5, unseen speakers) | engines 8/8 accepted; other sounds 18/391 let through (mostly rain, helicopter); speech 0/160 |
| Fault-tagged validation clips shown as healthy | 0/59 |
| Healthy phone recordings (validation, n=12) | 5 healthy, **4 wrongly "misfire"**, 3 no result |
| Misfire phone recordings (validation, n=16) | 13 misfire, 3 no result |
| 40 outside engine clips (ESC-50, condition unknown; `external_engine_check.py`) | **21 "knock"**, 4 healthy, 11 unclear, 4 no engine |
| All 111 validation clips | 51 right, 7 wrong, 53 no result (36 of those are Revix street clips) |
| JavaScript vs Python probabilities, 24 vectors | max error 1.2e-6, labels identical |

Thresholds were set on validation data, so those rows are optimistic. Real phones and real mechanic-confirmed cars are untested.

## Status against the research spec
This is an experimental build made at the owner's request while the spec's data-rights gate is still open. Do not distribute the APK or host the
model publicly until rights are settled: HF source has no licence, YouTube audio belongs to uploaders, ESC-50 (gate) is non-commercial.
It is a web/WebView app, not the Kotlin Multiplatform app the spec describes, whose source was not supplied.
