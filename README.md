# Lip-sync offset detection

Work towards a small tool that reports how many frames the sound in a talking-head video leads or lags the picture, or says that it can't tell. It should run faster than real time on a laptop CPU.

**Status: research. There is no usable tool here yet.**

## Where things stand

An earlier model in this repo, FCN-SyncNet, was described as matching SyncNet while being three times faster. That was wrong. When [benchmarked](experiments/001-baseline-benchmark.md) on 125 clips with known audio shifts, it recovered about 1% of them, and its agreement on `example.avi` came from a calibration constant. [What went wrong](docs/current-model-findings.md) is written up.

| Model | Shifts recovered within 1 frame, clean clips | CPU seconds per second of video |
|---|---|---|
| SyncNet (2016) | 78% | 0.39 |
| MTD-VocaLiST | 78% | 2.04 |
| FCN-SyncNet, this repo's old model | 1% | 0.14 |

Some of the clips are out of sync or show no speech, which lowers every score. Read the write-up before quoting these numbers.

## Layout

| Path | Contents |
|---|---|
| [`docs/`](docs) | Plan, prior art, findings and how we work |
| [`experiments/`](experiments) | One file per experiment, with results |
| [`benchmark/`](benchmark) | The benchmark code and how to run it |
| `SyncNetModel.py`, `data/` | Original SyncNet model, weights and example clip |
| `SyncNetModel_FCN.py`, `detect_sync.py` | The old FCN model, kept only as a baseline |
| `detectors/` | S3FD face detector |

The old web app, training and demo scripts are in the Git history, up to commit `0c3d663`.

## Credits

Built on [SyncNet](https://github.com/joonson/syncnet_python) by Joon Son Chung and Andrew Zisserman, from "Out of Time: Automated Lip Sync in the Wild". The face detector is adapted from [face-detection-pytorch](https://github.com/cs-giung/face-detection-pytorch). The earlier FCN work has several contributors, listed in the Git history.

See [LICENSE.md](LICENSE.md).
