# C-res-s606 (research only, do not distribute)
Input `log_mel` float32 [batch, 64, 198]: 2 s mono 16 kHz, mean removed over real samples, right-padded, un-normalised log-mel
(see frontend.py; arrays in frontend_constants.npz; per-band normalisation is inside the ONNX graph).
Output `probabilities` [batch, 3]: healthy, engine_knock, misfire. Average over windows (1 s hop, plus last full window).
Parity on 24 validation clips: see parity.json. Laptop latency only; no phone has been tested.
Labels are unverified audio tags. Not a diagnosis. Never display "safe to drive". No engine-presence or out-of-distribution gate exists yet.
