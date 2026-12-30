# 001: Do we need a new model at all?

Status: approved, not started
Verdict: -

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

## 3. Implement
Not started.

## 4. Test
Not started.
