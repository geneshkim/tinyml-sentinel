#!/usr/bin/env bash
# Push-the-button: run Sentinel's detection experiments and print the result tables.
# Run from the repository root.
#
#   bash run_all.sh            # everything below (hours on a laptop; see the README)
#   bash run_all.sh --smoke    # two scenarios per set, to check the setup (minutes)
#   bash run_all.sh --quant    # also reproduce the quantization table (needs an NVIDIA GPU)
#
# Results go to results/report/<set>/<config>.jsonl, scores beside them as
# <config>.score.json. A run that is interrupted resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
OUT="results/report"
LIMIT=()
QUANT=0
for arg in "$@"; do
  case "$arg" in
    --smoke) LIMIT=(--limit 2); OUT="results/smoke" ;;
    --quant) QUANT=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

# Reporting sets. Tuning sets (data/out/dev*) are never scored here.
MAIN_SETS=(test_own test_own_mix test_own_long test_own_long_mix test_real)   # Q2 and Q5: every case type
SHARED_SETS=(test_own_mix test_own_long_mix)  # Q3 and Q4: streams long enough to evict
SHORT_SETS=(test_own test_own_long)           # full-context baseline: runs that fit

run() {  # run CONFIG SET: one experiment, then its score
  local cfg="$1" set="$2"
  echo "== $cfg on $set"
  "$PY" -m runner.run "configs/$cfg.json" --dataset "data/out/$set" \
      --results-dir "$OUT/$set" "${LIMIT[@]}"
  "$PY" -m detection.score "$OUT/$set/$cfg.jsonl" "data/out/$set/labels.jsonl" \
      > "$OUT/$set/$cfg.score.json"
}

echo "== checking the frozen data and the unit tests"
(cd data && "$PY" split.py --verify out)
"$PY" -m unittest discover -s tests -t . 2>&1 | tail -1

for set in "${MAIN_SETS[@]}"; do
  run rule_based "$set"      # Q5 baseline: error keywords, no model
  run length_based "$set"    # control: reads no text
  run stop_awq "$set"        # Sentinel: 4-bit AWQ, 4 sinks + 2,044 recent
  run stop_fp16 "$set"       # Q2: the 16-bit model, same prompt and thresholds
done
for set in "${SHARED_SETS[@]}"; do
  run stop_awq_no_sinks "$set"   # Q3: 0 sinks + 2,048 recent
  run stop_awq_w1024 "$set"      # Q4: smaller window
  run stop_awq_w4096 "$set"      # Q4: larger window
done
for set in "${SHORT_SETS[@]}"; do
  run stop_awq_full "$set"       # baseline: ordinary full-context inference
done

if [[ "$QUANT" == 1 ]]; then
  bash quantization/run_quantization.sh
fi

echo "== summary (per agent)"
"$PY" - "$OUT" <<'PYEOF'
import glob, json, os, sys
out = sys.argv[1]
print(f"{'set':14} {'config':20} {'case':9} {'recall':>7} {'false alarms':>13}")
for path in sorted(glob.glob(f"{out}/*/*.score.json")):
    score = json.load(open(path))
    name, cfg = path.split(os.sep)[-2], os.path.basename(path)[: -len(".score.json")]
    for case, row in score.get("by_case", {}).items():
        recall, fpr = row.get("recall"), row.get("false_positive_rate_per_agent")
        if recall is None and fpr is None:
            continue
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{name:14} {cfg:20} {case:9} {fmt(recall):>7} {fmt(fpr):>13}")
PYEOF
echo "Done. Per-run results and scores are in $OUT/"
