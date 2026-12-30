# Decisions frozen before any model was trained (28 December 2026)

1. Dataset revision `0335c63789e2ceedfbf521983db59642420864c2`; manifest SHA-256 matches the spec.
2. **The published grouping misses real relationships.** Every Hugging Face (HF) source clip is its own `group`, but
   waveform alignment shows exact copies and what looks like two phones recording the same engine simultaneously.
   Rule in `audit_data.py`: 0 hits on 1,394 candidate pairs that cannot be related (HF vs YouTube).
3. **Purge:** all 41 training clips (22 healthy, 19 misfire) connected to any validation/test/real_test clip are removed
   for every model, B0 included. Training is 480 real clips, not 521.
4. **Selection set:** 8 real validation clips are related to test clips. They are excluded from early stopping and model
   selection (103 clips used). The full 111-clip validation score is reported beside it. This is stricter than the spec.
5. The 111-clip primary test set is unchanged, so `benchmark.py` is used unmodified.
6. Contradictory labels exist (identical audio tagged both healthy and misfire). They are reported, not relabelled.
7. AudioSet-pretrained encoders (PANNs, BEATs) are ineligible: the knock and Revix clips, test included, ARE AudioSet clips.
   Arm D uses ImageNet-pretrained image backbones on log-mels, which have no audio overlap.
8. DC removal uses a window's real samples, before zero padding. Frames are 400 samples, zero-extended to a 512 FFT
   (198 frames per 2 s window).
9. Rights: the card permits research and education; upstream HF source states no licence; YouTube audio belongs to uploaders.
   Local private research only. No audio or weights are redistributed. This blocks shipping weights in a product for now.

Update, 30 December 2026: the owner chose to share the app, models included, for non-commercial use. The rights gaps in item 9 remain; see `app/www/NOTICE.txt`.
