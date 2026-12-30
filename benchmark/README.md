# Sync benchmark

Used in [cycle 001](../experiments/001-baseline-benchmark.md). Its settings were frozen for that cycle; changing them is a cycle of its own.

| File | Does |
|---|---|
| `prep.py` | Turns source videos into items: one 25-frame window per clip, with clean, compressed, noisy and low-resolution copies |
| `bench.py` | `run` scores a model, `report` makes the tables, `latency` times one CPU thread |
| `check.py` | Sanity checks on the development clips. Run it after any change to `bench.py` |
| `run_all.sh` | Runs every model on a folder of items |
| `clapper.py` | Measures AVbook's true offset from its LED and beep videos |
| `explore.py` | Exploratory analysis added after the results were seen |
| `time_faces.py`, `convert_weights.py` | Face detection timing; safe re-save of old weight files |

```
cd benchmark
uv run python -I prep.py --list ABS/clips.txt --out ABS/items --babble ABS/babble.txt --shard 0/2
uv run python -I bench.py run --items ABS/items --model syncnet --out ABS/out/syncnet.jsonl
uv run python -I bench.py report ABS/out/*.jsonl --exclude ../experiments/001/clip-labels.json
```

Things that cost time in cycle 001:

- Give `prep.py` absolute paths; it changes folder.
- Runs resume from their output file. Shards of one model need separate output files.
- MTD-VocaLiST is the slow one, at about 2 to 9 seconds per clip and condition. Split it into shards.
- Zenodo often answers 429; a resuming download gets through. `AVbook.zip` holds the combined audio and video files first, so a partial download is enough.
- A positive offset means the sound is late. SyncNet's own tool uses the opposite sign.

Not in Git, only on this Mac: `data/bench/` (12 GB: source clips, items, raw scores, MTD-VocaLiST code and weights), `checkpoints/`, and `detectors/s3fd/weights/`. The clips used are listed with hashes in `experiments/001/`.
