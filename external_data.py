"""Extra public audio. garage: Zenodo 18777405 (CC BY 4.0), ordinary cars idling at a garage entrance; condition NOT inspected.
fsd: FSD50K clips tagged as engine/idling, CC0 or CC BY only, minus any Freesound id also in ESC-50; condition unknown."""
import csv, json, re, subprocess, sys, collections
from pathlib import Path
import motornote as m
X = m.ROOT / "external"; URL = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips"
def garage():
    """Contiguous recording blocks so repeat recordings of one car stay together: 60% train, 15% validation, 25% test, 3 dropped at each border."""
    P = sorted(((int(re.search(r"(\d+)", p.stem).group(1)), p.parts[-3], p) for p in (X / "garage").rglob("*.wav")), key=lambda t: t[:2]); n = len(P); a, b = int(.6 * n), int(.75 * n)
    return dict(train=P[:a - 3], validation=P[a:b - 3], test=P[b:])
def fsd_rows():
    esc = {r["src_file"] for r in csv.DictReader(open(X / "esc50/ESC-50-master/meta/esc50.csv"))}; O = []
    for s in ("dev", "eval"):
        I = json.load(open(X / f"fsd/{s}_clips_info_FSD50K.json", encoding="utf-8"))
        for r in csv.DictReader(open(X / f"fsd/{s}.csv")):
            L = set(r["labels"].split(",")); lic = I[r["fname"]]["license"]
            if L & {"Engine", "Idling", "Engine_starting"} and not L & {"Aircraft", "Boat_and_Water_vehicle", "Rail_transport", "Train", "Fixed-wing_aircraft_and_airplane", "Speech", "Music", "Motorcycle", "Bus", "Truck", "Subway_and_metro_and_underground"} and ("publicdomain" in lic or re.search(r"licenses/by/", lic)) and r["fname"] not in esc:
                O.append(dict(id=r["fname"], part=s, labels=sorted(L), title=I[r["fname"]]["title"], user=I[r["fname"]]["uploader"], license=lic))
    return O
if __name__ == "__main__":
    G = garage(); print({k: (len(v), v[0][0], v[-1][0], dict(collections.Counter(t[1] for t in v))) for k, v in G.items()}); F = fsd_rows(); print("fsd", len(F), collections.Counter(l for r in F for l in r["labels"]).most_common(12)); D = X / "fsd/clips"; D.mkdir(exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor as T
    def get(r):
        o = D / f"{r['id']}.wav"
        if not o.exists(): subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(o), f"{URL}/{r['part']}/{r['id']}.wav"])
        return o.exists()
    print("downloaded", sum(T(6).map(get, F))); json.dump(F, open(m.ROOT / "reports/fsd50k_engine_clips.json", "w"), indent=0)
    for r in F[:40]: print(r["id"], r["title"][:70], r["labels"])
