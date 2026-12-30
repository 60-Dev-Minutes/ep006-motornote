# MotorNote app (experimental)
Records up to 30 s, compares the sound with the v2 classifier on the device, and keeps recordings locally with playback,
vehicle details, the mechanic's finding, sharing and deletion. Same code in the browser and in the Android APK. The APK has no INTERNET permission.

Model weights are **not in Git on their own**, only inside the released APK (source audio rights are unclear), so a fresh clone needs them rebuilt from the repo root:
```sh
python gate.py ds            # engine-presence gate; needs ESC-50 and LibriSpeech dev-clean under external/
python external_data.py; python v2.py train mix-band-ds   # needs Zenodo 18777405 under external/garage
python build_model.py        # writes app/www/model from runs/
mkdir -p external/npm app/www/vendor && cd external/npm && npm pack onnxruntime-web@1.20.1 && tar xzf onnxruntime-web-1.20.1.tgz && cd ../..
cp external/npm/package/dist/{ort.wasm.min.mjs,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} app/www/vendor/
```
Run in a browser: `python app/serve.py`, then open http://localhost:8606. Build the APK: `python app/build_apk.py` (debug-signed, Android 10+).
Tests: `pip install playwright websocket-client`, then `python app/browser_test.py`; `python app/build_apk.py --test` and `python app/android_test.py emulator-5554 SHOT_DIR`.

## How a result is decided
Too short (<6 s), too quiet or overloaded -> no engine heard (gate) -> muffled audio -> no class at 0.5 -> otherwise the closest class.
The classifier is now **v2** (`reports/V2-RELIABILITY.md`). Complete-app results on final test data (`app_check.py`, length rule ignored):

| Recordings | Fault shown | Healthy shown | No result |
|---|---:|---:|---:|
| 80 ordinary garage cars | 0 | 73 | 7 |
| 81 independent engine clips (FSD50K, ESC-50) | 17 (16 knock, 1 misfire) | 33 | 31 |
| 12 healthy phone recordings | 1 (misfire) | 11 | 0 |
| 80 knock recordings | 43 (right) | 8 (missed) | 29 |
| 16 misfire recordings | 16 (right) | 0 | 0 |

On validation phone recordings, 3 of 12 healthy were shown as misfire. The gate accepted 0/160 speech clips and 18/391 other non-engine sounds.
Real phones beside mechanic-confirmed cars are still untested.

## Status against the research spec
The owner chose on 30 December 2026 to share version 0.1 for non-commercial research and education: [download the APK](https://github.com/60-Dev-Minutes/ep006-motornote/releases/download/v0.1/MotorNote-0.1.apk) (Android 10+).
The spec's data-rights gate is still open: HF source has no licence, YouTube audio belongs to uploaders, ESC-50 (gate) is non-commercial. Credits are in
`www/NOTICE.txt`. Do not use the app or its models commercially.
It is a web/WebView app, not the Kotlin Multiplatform app the spec describes, whose source was not supplied.
