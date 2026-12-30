# 001: Do we need a new model at all?

Status: done
Verdict: rejected (agreed by R V Abhishek, 2026-12-30)

## 1. Research
- **Known:** published models exceed 99% on LRS2 with 15 frames of context. The current FCN was almost certainly trained only on "in sync" labels. See [prior art](../docs/prior-art.md) and [findings](../docs/current-model-findings.md).
- **Unknown:** how fast these models run on a laptop CPU, how they cope with degraded video, and how the current FCN responds to a real shift. The papers we read give no latency.
- **Question for this cycle:** is an existing model already good, fast and usable enough that we should build only the tool?

## 2. Plan (commit before running)
- **Hypothesis:** the original SyncNet is accurate on clean clips but loses accuracy on degraded ones, and the current FCN does no better than a constant answer.
- **The one change:** none. This cycle measures; it does not train.
- **Baselines:** constant answer, original SyncNet, MTD-VocaLiST (local evaluation only, no licence), current FCN as shipped, and the FCN with corrected input scaling and face crop.
- **Data and split:** at least 50 clips from different speakers: TalkingHead-1KH clips, one per source video, plus AVbook passages. AVbook's clapperboard videos give a known true offset, but it has only 2 speakers, so report it separately. The TalkingHead-1KH mirror has 22 source videos as loose files; take the rest from the start of its training archive or from HDTF.
- **Preprocessing to check:** those 32 loose clips mix 23.98, 25, 29.97 and 30 fps, so convert all to 25 fps. Their audio ends about 30-40 ms before the video; confirm that cutting did not shift it. Nothing is trained, so no split is needed; these speakers are kept out of all later training.
- **Method:** delay or advance the audio by -12 to +12 frames in steps of 3, at sample level, using only the clip interior. Repeat on degraded copies: strong compression, added noise, low resolution.
- **Metric:** share of non-zero shifts recovered within ±1 frame, relative to the same clip's unshifted prediction, using about 1 second of context. Also mean error in frames, and CPU time per second of video.
- **Limit of this metric:** it shows that a model follows a shift, not that the original clip was in sync. Report the unshifted predictions too.
- **Hypothesis passes if:** SyncNet scores at least 90% on clean clips and drops by at least 10 points on one degraded condition, and the FCN as shipped scores no more than 5 points above the constant baseline.
- **Reject if:** any of those three is false. Report each part separately.
- **Project decision:** if a model with a usable licence scores at least 90% on every condition and runs faster than real time on one CPU core, we skip training and build the tool.
- **Budget:** no GPU hours; this Mac only.
- **Approved by / date:** R V Abhishek, 2026-12-30. Covers downloading AVbook (about 8.4 GB) and up to 5 GB of extra talking-head clips, and running the third-party MTD-VocaLiST code and weights on this Mac.

### Note, 2026-12-30: settings the plan left open
Fixed after checking the harness on three development clips (`example.avi`, two parts of `videoplayback.mp4`) and before running any model on a benchmark clip.

- **Clips:** the 130 first-listed sources in the first 1 GB of the TalkingHead-1KH archive with a clip of at least 150 frames and 224 pixels; the longest clip of each. Every one that passes preparation is used. A clip is skipped, and counted, if it is too short, has no speech-level sound, or has no steady face. No model's sync score is used to choose clips.
- **Window:** one per clip, 25 frames, chosen from loudness alone.
- **About 1 second of context:** SyncNet and MTD-VocaLiST score 5-frame windows, so their scores are averaged over the 21 windows inside 25 frames. The FCN gets 55 frames of both streams, which favours it.
- **Search range:** -15 to +15 frames for all, as in the published results. A clip whose own offset is beyond about 3 frames therefore cannot be scored correctly at the 12-frame shifts.
- **FCN as shipped:** its calibration has a slope of -0.5, so it is scored with whichever sign suits it better.
- **Strong compression:** H.264 at CRF 40 and AAC at 24 kbit/s. **Noise:** six-voice babble at 0 dB. **Low resolution:** face scaled to 40 pixels high and back.
- **Face boxes** come from the clean video in every condition, so this tests the sync models and not the detector.
- **Speed:** one CPU thread, full 31-offset search, face detection timed separately.
- **AVbook:** 15 passages per speaker, reported separately.
- **Intervals:** 95% bootstrap over clips.

## 3. Implement
- **Clips:** 125 of 130 prepared; 5 skipped (unsteady or missing face). Audio and video streams start together in all 130 sources, so cutting did not shift the sound.
- **Labels:** 21 of the 125 clips show no speech movement, a hidden mouth or a cut (`001/clip-labels.json`). They were labelled by eye before any score was read. The planned result uses all 125 clips; the 104 others are a secondary view added after the plan.
- **AVbook rig:** the sound arrives 33 to 37 ms after the picture, about 0.9 frames (median per video; 122 LED flashes in 4 clapperboard videos, `benchmark/clapper.py`).
- **Code:** `benchmark/`. FCN and face detector weights come from the project's Hugging Face Space and match the hashes in commit `f4c60cc`. MTD-VocaLiST is at commit `5795416`.
- **Sanity checks (development clips, `benchmark/check.py`):** shifts are sample-exact; SyncNet and MTD-VocaLiST both give the known 3-frame answer for `example.avi`; the MTD adapter equals the authors' own forward pass; GPU and CPU agree for all four models; the shipped FCN loader does load its trained weights.
- **Runs:** all four models scored all 125 TalkingHead clips and 30 AVbook passages in 4 conditions, with no failed items. One MTD run was stopped by hand and restarted as three parts for speed; its finished rows were kept. MTD ran partly on GPU and partly on CPU, which agree to about 1e-6.
- **Departures from the plan:** only the first 1.4 GB of `AVbook.zip` was downloaded, which held the 30 passages needed, so that file's checksum was not verified. The clapperboard file's was.

## 4. Test

### Planned result
Share of shifts recovered within 1 frame, 125 TalkingHead clips, 95% interval in brackets. The constant answer scores 0% everywhere.

| Model | Clean | Compressed | Babble noise | Low resolution |
|---|---|---|---|---|
| SyncNet | 78.3 (72-84) | 72.6 (66-79) | 70.7 (65-76) | 79.5 (73-85) |
| MTD-VocaLiST | 78.3 (72-84) | 69.3 (63-76) | 74.6 (69-80) | 77.6 (71-84) |
| FCN as shipped | 1.1 (1-2) | 1.3 (1-2) | 2.1 (1-3) | 0.7 (0-1) |
| FCN, scaling and crop fixed | 4.8 (3-7) | 4.8 (3-7) | 6.2 (5-8) | 5.0 (3-7) |

| Part of the hypothesis | Threshold | Measured | Held? |
|---|---|---|---|
| SyncNet is accurate on clean clips | at least 90% | 78.3% | No |
| SyncNet loses accuracy on a degraded condition | at least 10 points | 7.6 points at most (noise, 1.5 to 13.5) | No |
| The shipped FCN is no better than a constant | at most 5 points above | 1.1 points above | Yes |

**Verdict: rejected**, because two of the three parts failed.

### AVbook (2 speakers, 30 passages, studio quality)
SyncNet and MTD both recover 100% of clean shifts, and 86% and 84% in babble. Both read an unshifted offset of +1 frame, which matches the clapperboard (+0.9). So the harness has no visible timing bias.

### Speed, one M3 CPU thread

| Step | Parameters | CPU seconds per second of video |
|---|---|---|
| SyncNet, 31 offsets | 13.6M | 0.39 |
| MTD-VocaLiST, 31 offsets | 13.3M | 2.04 |
| FCN | 14.8M | 0.14 |
| Face detection (S3FD), every frame | 22.5M | 1.99 |

### Why clean accuracy is low
- **Clips with nothing to match:** on the 21 clips labelled in advance, SyncNet scores 43%. On the other 104 it scores 85.5% clean and MTD 84.7%.
- **Clips that are out of sync to begin with:** among those 104, about 32 have an own offset beyond 3 frames and about 9 beyond the 15-frame search range. The plan's metric cannot score these fully.
- **Exploratory, added after seeing the results:** leaving out shifts that fall outside the search range, SyncNet scores 93% clean, 95% low resolution, 82% compressed and 64% in babble; MTD scores 89, 88, 74 and 70 (`001/exploratory-in-range.txt`). The offsets used come from the two models themselves, which favours them. This suggests the hypothesis about SyncNet may be right, but it does not change the verdict.
- **The FCN is broken, not just badly fed.** Correcting its input scaling and crop does not rescue it.

### Limits
One 25-frame window per clip. Labels were made by eye from still frames, by the AI, without listening. The noise, compression and resolution levels are single, arbitrary settings. Face boxes came from clean video.

### Proposed next steps
The verdict is agreed. The points below are proposals from the session that ran this cycle; cycle 002 is to be planned afresh and may disagree with them.

1. No existing model passes the project rule: none reaches 90% in every condition, and neither strong model has a clear licence for its weights. So a new model is still justified.
2. Retire the FCN.
3. Aim the new model at noise and compression. Low resolution at a 40-pixel face costs almost nothing.
4. Speed target: SyncNet already runs faster than real time. Face detection is five times slower than SyncNet, so the tool needs a lighter detector or fewer detections more than it needs a smaller sync model.
5. Next cycle (002): fix the benchmark before training. Screen clips for visible speech, estimate each clip's own offset with a wider search, then freeze it and re-run these baselines.

Raw scores are kept locally in `data/bench/out_th` and `data/bench/out_av`; tables and manifests are in `001/`.
