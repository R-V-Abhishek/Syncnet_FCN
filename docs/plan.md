# Rebuild plan

Status: **proposed**, 2026-12-30. See [prior-art.md](prior-art.md) and [current-model-findings.md](current-model-findings.md).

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
- Start with GRID (16 GB) and one VividHead part (about 23 GB). This Mac has 48 GB free, so process one part at a time and keep only mouth crops and audio.
- Split by speaker or source video, never by clip. Remove duplicates across splits. Store a manifest with hashes.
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

## Learning AI-DLC here

[AI-DLC](https://github.com/awslabs/aidlc-workflows) is AWS's method for building software with AI: the AI plans, asks and implements, while a person approves each decision.

| Idea | Meaning | In this project |
|---|---|---|
| Inception | Turn intent into requirements and units of work | Agree the targets; stage 0 results feed the requirements |
| Construction | Design, build and test each unit | Harness, data, training, export and CLI are separate units |
| Operation | Deploy and observe | Mostly skipped; releasing the CLI is the nearest thing |
| Unit of work | A piece that can be built on its own | One per item above |
| Bolt | A short cycle of hours or days | One experiment or one unit |
| Approval gate | A person signs off before the next stage | The gates above |

**Where it does not fit:** AI-DLC assumes that the requirements can be known up front. Model training is uncertain, and it has no research profile. So use it for the software units, and give each experiment a one-page record: hypothesis, one change, result, decision.

**Setup, tested in a throwaway folder with v2.12.0:**
- Start with the `poc` scope for stage 0 (5 working stages), then `classic` for the real build.
- It adds about 400 files (15 MB) under `.claude/` and `aidlc/`, and a launcher in `~/.local/bin`.
- It registers hooks on 9 Claude Code events and pre-approves project file edits, subagents (`Task`) and web search. Remove `Task` from the allow list, because it conflicts with your rule on limiting subagents.
- Verify the installer first: `gh attestation verify` passed for v2.12.0.

## Risks

| Risk | Response |
|---|---|
| VividHead's licence terms conflict | Non-commercial until clarified; keep a GRID-only model as fallback |
| Free GPU limits | Small models, cached crops, resumable training |
