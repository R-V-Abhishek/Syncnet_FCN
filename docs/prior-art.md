# Prior art and scope

Checked 2026-12-30. Accuracy figures are as published unless marked otherwise; nothing here was re-run by us yet.

## Verdict

**There is room for this project, but not on benchmark accuracy.** LRS2 is saturated: several models exceed 99% with 15 frames of context. The open space is a *small, permissively licensed, CPU-real-time* detector, tested on true shifts and degraded video, and shipped as an easy install.

## Existing models

LRS2 test accuracy (offset within ±1 frame, search range ±15 frames), by context length in frames at 25 fps:

| Model | Params | 5 | 15 | Code / weights terms |
|---|---|---|---|---|
| [SyncNet](https://github.com/joonson/syncnet_python) (2016) | 13.6M | 75.8 | 96.1 | MIT code; weights licence not stated |
| Perfect Match | 13.6M | 88.1 | 99.1 | not checked |
| AVST | 42.4M | 92.0 | 99.6 | not checked |
| [VocaLiST](https://arxiv.org/abs/2204.02090) (2022) | 80.1M | 92.8 | 99.8 | CC-BY-NC code |
| [MTD-VocaLiST](https://arxiv.org/abs/2210.15563) (ICASSP 2024) | 13.2M | 91.45 | 99.68 | public weights, **no licence** |
| ModEFormer | 59.0M | 94.5 | 99.8 | not checked |
| [IC-SyncNet](https://arxiv.org/abs/2409.00971) (2024) | 40.6M | 96.5 | 99.9 | no release found |

Others:

- [PVSync](https://arxiv.org/abs/2610.09223) (Oct 2026): 92.7% at 12 frames on in-the-wild clips, against 80.0% for SyncNet and 87.4% for MTD-VocaLiST in its own re-runs. Its two backbones alone are 143M parameters. Code is promised on acceptance.
- [Synchformer](https://github.com/v-iashin/Synchformer) (2024, MIT): general audio-visual sync, not only speech. About 237M parameters, on a 0.2 s offset grid, so too coarse for frame-level lip sync.
- [LatentSync's SyncNet](https://github.com/bytedance/LatentSync) (Apache-2.0 repo): reports 94% on VoxCeleb2 and HDTF. Built as a training loss for lip-sync generation.

## Gaps

1. **Small.** The smallest strong model found has 13.2M parameters. We found no offset detector under 5M. The search was not exhaustive.
2. **Speed is unreported.** None of the four papers read in detail (VocaLiST, MTD, IC-SyncNet, PVSync) gives FLOPs or latency.
3. **Cost of cross-attention.** VocaLiST and MTD-VocaLiST score every audio/video pair jointly: 31 passes per window for ±15 frames. A two-tower model embeds each stream once and compares by cosine similarity, which suits streaming.
4. **Licensing.** The strongest small model has no licence, and its teacher is non-commercial.
5. **Ground truth.** PVSync aligns its test clips with SyncNet first. Results against known, injected shifts on degraded or non-English video are scarce.
6. **Packaging.** GitHub searches for "syncnet onnx" and "syncnet rust" returned no repositories.

## What not to claim

- "First", "state of the art" or "3x faster" without our own like-for-like measurements.
- Better LRS2 accuracy. There is nothing left to win there.

## Data

| Dataset | Status | Use |
|---|---|---|
| LRS2 | Academic, non-commercial; needs a signed BBC agreement | Only if access is granted; needed for a direct comparison with the table above |
| LRS3, VoxCeleb2 | No longer distributed by their official sites | Not planned |
| [VividHead](https://huggingface.co/datasets/Soul-AILab/VividHead) | Ungated, 782 h, 262 GB in 10 tar files. Tagged CC BY 4.0, but the card also says "research and non-commercial purposes" | Optional extra; non-commercial wording |
| [GRID](https://zenodo.org/records/3625687) | CC BY 4.0, 16 GB, 33-34 speakers, fixed sentence grammar | Clean, licence-safe tests and debugging |
| [TalkingHead-1KH](https://github.com/tcwang0509/TalkingHead-1KH) | 500k YouTube clips; its authors say the source videos are CC BY 3.0. An unofficial [mirror with audio](https://huggingface.co/datasets/zhangjinyang/TalkingHead-1KH-audio) is 74 GB | First choice for training; separate source videos for testing |
| [HDTF](https://github.com/MRzzm/HDTF) | About 16 h from YouTube; README says CC BY 4.0 | Extra test or training data |
| [AVbook](https://zenodo.org/records/8298272) | CC BY 4.0, 10.4 GB, 3.6 h at 119.88 fps, 2 speakers, plus 4 electronic clapperboard videos | Known true offset |

YouTube footage is not new for training: VoxCeleb2, for example, was collected from it. What is scarce is *testing* on messy footage with known shifts.

Two cautions on VividHead:

- **Licence conflict.** Treat models trained on it as non-commercial until this is clarified. Do not redistribute clips.
- **Selection bias.** Its authors dropped clips that SyncNet scored badly. A test set drawn from it favours SyncNet, so we also need test clips from elsewhere.

## Tolerances that matter

[ITU-R BT.1359](https://www.itu.int/dms_pubrec/itu-r/rec/bt/R-REC-BT.1359-1-199811-I!!PDF-E.pdf) is usually quoted as detectable at about +45 ms (sound early) and −125 ms (sound late). At 25 fps that is roughly 1 frame early or 3 late, so ±1 frame accuracy is the right target. These figures came from a secondary source; confirm them in the PDF before publishing.
