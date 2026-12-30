# Rebuild plan

Status: **proposed**, 2026-12-30. Stage 0 has been measured in [cycle 001](../experiments/001-baseline-benchmark.md); the targets and stages below were written before it and have not been revised. See [prior-art.md](prior-art.md) and [current-model-findings.md](current-model-findings.md).

## Goal

Given a video of someone speaking, report how many frames the sound leads or lags, or say "can't tell". Small enough to run faster than real time on a laptop CPU, and installable as one command-line tool.

**Research question:** how small can a two-tower sync model get before accuracy at about 1 second of context drops, and does it survive compression, noise and other languages?

## Targets (proposed; fix them after stage 0)

| Measure | Target |
|---|---|
| Size | 3M parameters or fewer (SyncNet: 13.6M) |
| Accuracy, ±1 frame, 25 frames of context, unseen speakers | Within 1 point of the original SyncNet on the same clips |
| Speed | Faster than real time on one M3 CPU core, face detection reported separately |
| Honesty | Beats the constant baseline; "can't tell" on silent, off-screen or dubbed clips |
| Export | PyTorch and ONNX agree on the offset for every test clip |

## Stages

Each stage ends with a gate: evidence is written down, and you decide whether to go on.

### 0. Benchmark first
- Build one test harness: shift audio by known whole-frame amounts at sample level, using only the clip interior so no edge silence gives the answer away.
- Compare the original SyncNet, MTD-VocaLiST (local evaluation only, as it has no licence), the current FCN and a constant baseline.
- Measure accuracy, mean error in frames, CPU latency and memory. Test the input-scaling fix on the FCN.
- **Gate:** if an existing model is already small, fast, robust and usable under its licence, drop the new model and build only the tool.

### 1. Data
- Start with GRID (16 GB) and one VividHead part (about 23 GB). Disk space on this Mac is limited (68 GB free on 2026-12-30), so process one part at a time and keep only mouth crops and audio.
- Split by speaker or source video, never by clip. Remove duplicates across splits. Store a manifest with hashes.
- Use existing datasets built from YouTube, starting with TalkingHead-1KH, instead of collecting our own. Check a sample for sync, voiceover and duplicates first; publication does not mean the sync was checked.
- Use AVbook as the known-offset set: its clapperboard videos give the recording setup's true offset.
- Use LRS2, if access is granted, only to compare with published results. A useful tool should not depend on it for training.
- Build a separate test set that SyncNet did not filter, with degraded copies: compression, noise, music, low resolution, frame-rate conversion.
- **Gate:** label balance, failure count and 50 hand-checked clips.

### 2. Prove the training loop
- Overfit 20 clips, then confirm that shuffled audio falls to chance. This would have caught the previous failure.
- Train a plain two-tower contrastive model. Negatives: the same clip at other offsets (hard) and other clips (easy).
- **Gate:** clearly beats the constant baseline on unseen speakers.

### 3. Shrink it
- Train at roughly 8M, 3M and 1M parameters, changing one thing at a time: visual backbone, then negatives, then distillation.
- Repeat the final comparison with 3 seeds. Plot accuracy against size and latency.
- **Gate:** pick the smallest model that meets the targets, or report honestly that none did.

### 4. Stress and calibrate
- Report results per condition and per language, and inspect the failures by eye.
- Tune the "can't tell" threshold on validation data only.

### 5. Ship
- Export to ONNX, check parity, then build the Rust tool: `avsync check video.mp4`. Rust is not installed on this Mac yet.
- Rewrite the README with the measured results, and credit the original authors and teammates.

## Compute

The M3 (16 GB) handles data preparation, debugging and CPU timing. Training goes to Kaggle's free GPUs, about 30 hours a week in 12-hour sessions according to third-party guides, so training must resume from checkpoints.

## How we work

We use our own experiment cycle, Research, Plan, Implement, Test, described in [lifecycle.md](lifecycle.md). The stages above are the roadmap, and each one takes as many cycles as it needs. Stage 0 is [cycle 001](../experiments/001-baseline-benchmark.md).

## Risks

| Risk | Response |
|---|---|
| VividHead's licence terms conflict | Non-commercial until clarified; keep a GRID-only model as fallback |
| Free GPU limits | Small models, cached crops, resumable training |
