#!/bin/bash
# Safety net: if overnight_pipeline.py never armed, still produce a first-token
# attempt after the download finishes. Defers to the real pipeline if present.
PROJ="${K3_PROJECT_ROOT:-$HOME/dev/projects/kimi-k3-mac}"
cd "$PROJ" || exit 1
LOG="$PROJ/logs/overnight_fallback.log"
say () { echo "[$(date '+%H:%M:%S')] $*" >> "$LOG"; }

say "fallback armed; waiting 15 min to see if overnight_pipeline.py arms"
sleep 900

if pgrep -f overnight_pipeline.py > /dev/null 2>&1; then
  say "overnight_pipeline.py is running; fallback standing down"
  exit 0
fi
say "overnight_pipeline.py NOT running; fallback taking over"

# wait for the download to finish (cap at 7 hours)
waited=0
while pgrep -f download_shards.py > /dev/null 2>&1; do
  sleep 60
  waited=$((waited + 60))
  if [ $waited -ge 25200 ]; then
    say "WARNING: download still running after 7h; proceeding anyway"
    break
  fi
done
say "download finished (or timed out) after ${waited}s of waiting"

say "verifying shards"
.venv312/bin/python k3_probe/verify_shards.py \
  "$HOME/Library/Caches/kimi-k3-probe" \
  --json benchmark_results/shard_status_final.json >> "$LOG" 2>&1

COMPLETE=$(.venv312/bin/python -c "
import json
d=json.load(open('benchmark_results/shard_status_final.json'))
sh=d.get('shards',[])
ok=[s for s in sh if s.get('status')=='complete']
print(len(ok))
" 2>/dev/null)
say "complete shards: ${COMPLETE:-unknown} (need 94 for a full text-generation pass)"

if [ "${COMPLETE:-0}" -ge 94 ]; then
  say "attempting FULL-DEPTH first token (all 93 layers)"
  PYTHONPATH=k3_probe .venv312/bin/python k3_probe/generate_token.py \
    --token-id 163584 --last-layer 92 \
    --json benchmark_results/first_token_full_depth_fallback.json >> "$LOG" 2>&1
  say "full-depth attempt exited with code $?"
else
  say "NOT running full depth: only ${COMPLETE:-0} of 94 required shards complete"
  say "running deepest available instead (TRUNCATED - not a valid prediction)"
  PYTHONPATH=k3_probe .venv312/bin/python k3_probe/generate_token.py \
    --token-id 163584 \
    --json benchmark_results/first_token_truncated_fallback.json >> "$LOG" 2>&1
  say "truncated attempt exited with code $?"
fi

say "fallback complete; see benchmark_results/ for JSON output"
