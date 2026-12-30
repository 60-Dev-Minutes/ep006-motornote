# MotorNote EP006 research pipeline
Reliability retrain (current app model): `reports/V2-RELIABILITY.md`. First model summary: `reports/MODEL-SUMMARY.md`. Recording app: `app/README.md`. Results: `reports/EP006-REPORT.md`. Rules frozen before training: `PROTOCOL-DECISIONS.md`. Spec: `MotorNote-Research-Spec.md`.

Setup (Python 3.11, Windows or Linux; on Linux use `.venv/bin/python`):
```sh
py -3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu126
```
Replay, from this folder:
```sh
python fetch.py manifest; python fetch.py trainval; python fetch.py sealed
mkdir cache; python audit_data.py          # ~5 min on GPU
python -m unittest                         # smoke tests
python metadata_control.py
python motornote.py train B0 C-res         # --seed 607; rerun the same command to resume after interruption
python stress_val.py B0-s606 C-res-s606
python motornote.py freeze C-res-s606; python motornote.py evaluate   # refuses to run twice
python benchmark.py data/manifest.csv results/baseline.csv results/candidate.csv > results/score.json
python extra_metrics.py; python motornote.py export C-res-s606; python parity.py
```
Audio (`data/`, `data_sealed/`), checkpoints (`runs/`) and ONNX weights stay local and are git-ignored. The demo APK, which contains the app's two models, is in [release v0.1](https://github.com/60-Dev-Minutes/ep006-motornote/releases/tag/v0.1) and `release/` for non-commercial use.
Demo videos: [full](demo/MotorNote-demo.mp4), [vertical](demo/MotorNote-short.mp4).
