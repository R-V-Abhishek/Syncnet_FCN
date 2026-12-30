# What went wrong in the current FCN model

Evidence from the code, Git history and the checkpoints on the project's Hugging Face Space (`syncnet_fcn_epoch1.pth`, `syncnet_fcn_epoch2.pth`). Benchmarked in [cycle 001](../experiments/001-baseline-benchmark.md): the shipped model recovers 1% of audio shifts.

The training scripts named here were removed on 2026-12-30; see commit `0c3d663`.

## 1. Training saw almost only "in sync" examples (confirmed from the numbers)

The loss was `BCEWithLogitsLoss` applied to a softmax probability, which lies between 0 and 1. That bounds it:

- label "in sync": the lowest possible loss is ln(1 + e⁻¹) = **0.31326169**
- label "out of sync": the lowest possible loss is ln 2 = 0.693

Epoch 2 stored an average loss of **0.31326182** and accuracy of 100.0%. That is only reachable if essentially every label was "in sync". The model learned to always say yes.

**Likely cause (inferred).** In `train_syncnet_fcn_complete.py`, any preprocessing error replaces the sample with random noise labelled "in sync". Commits `8cc7de0` and `23210c3` fixed preprocessing bugs of that kind, and the second also cut error printing to 1%. Every training script in the history that uses this loss labels about half of its samples "out of sync", so only the error fallback explains an all-positive run. The checkpoints do not record which commit or data produced them, so this stays an inference.

## 2. Input scaling does not match the frozen weights (confirmed in code)

The original SyncNet takes BGR frames with values 0-255. The FCN path feeds RGB scaled to 0-1 into convolution layers taken from SyncNet, and those layers stayed unchanged between the two epochs. Correcting this together with the face crop raises recovery only from 1% to 5% (cycle 001).

## 3. No face crop (confirmed in code)

`detect_offset_correlation` resizes the whole frame to 112x112. SyncNet expects a tracked face crop.

## 4. The calibration hides the failure (confirmed in code)

`3 + (-0.5) * (raw + 15)` maps the edge of the search range, -15, to exactly +3: the known answer for `example.avi`.

## Rules for the rebuild

- A failed sample raises or is skipped and counted. It is never replaced.
- Log the label balance, and compare the loss with its theoretical floor.
- Every checkpoint records its commit, config and data manifest hash.
- No calibration constant is fitted on a test clip.
- Always report a constant-output baseline beside the model.
