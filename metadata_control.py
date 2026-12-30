"""How far do labels follow from recording metadata alone (no audio)? Train-only fit, scored on real validation."""
import json, numpy as np
from sklearn.tree import DecisionTreeClassifier
import motornote as m
def feats(R, cols): return np.array([[{"revix": 0, "audioset": 1, "huggingface": 2}[r["source_dataset"]] if c == "source" else float(r[c]) for c in cols] for r in R])
T, V = m.load("train")[0], [r for r in m.load("validation")[0] if r["clean"]]; y = [m.LABELS.index(r["label"]) for r in T]; out = {}
for name, cols in {"source only": ["source"], "duration+original rate": ["duration_s", "original_sample_rate", "original_channels"], "all": ["source", "duration_s", "original_sample_rate", "original_channels"]}.items():
    p = DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=606).fit(feats(T, cols), y).predict(feats(V, cols))
    s = m.score([m.LABELS.index(r["label"]) for r in V], p.tolist()); out[name] = s; print(name, round(s["macro_f1"], 4), s["actual_rows"])
json.dump(out, open("reports/metadata_control.json", "w"), indent=1)
