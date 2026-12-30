"""Pinned dataset download. usage: fetch.py manifest | trainval | sealed"""
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from benchmark import audit
REPO, REV = "rayyyyy007/kwerimoto-engine-sounds", "0335c63789e2ceedfbf521983db59642420864c2"
PAT = {"manifest": ["manifest.csv", "README.md"],
       "trainval": ["prepared/train/**", "prepared/validation/**"],
       "sealed": ["prepared/test/**", "prepared/real_test/**"]}
root = Path(__file__).parent / ("data_sealed" if sys.argv[1] == "sealed" else "data")  # sealed audio kept apart from training code
snapshot_download(REPO, repo_type="dataset", revision=REV, allow_patterns=PAT[sys.argv[1]], local_dir=root)
print("revision", REV, audit(Path(__file__).parent / "data/manifest.csv")[1])
