#!/bin/bash
# Run every model on a directory of items, two at a time. Usage: run_all.sh ITEMS OUT [session-to-wait-for...]
cd "$(dirname "$0")"; I=$1; O=$2; shift 2; mkdir -p "$O"
for s in "$@"; do while tmux has-session -t "=$s" 2>/dev/null; do sleep 3; done; done
echo "items: $(ls "$I" | wc -l)"
r(){ for m in "$@"; do uv run python -I bench.py run --items "$I" --model $m --out "$O/$m.jsonl" && echo "done $m $(wc -l < "$O/$m.jsonl")" || echo "FAILED $m"; done; }
r mtd & r syncnet fcn_shipped fcn_fixed & wait; echo ALLDONE
