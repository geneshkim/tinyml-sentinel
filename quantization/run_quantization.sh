#!/usr/bin/env bash
# Push-the-button: reproduce the quantization results of the Sentinel report.
# Run from the repository root on a machine with an NVIDIA GPU (a Colab T4 works).
#
#   bash quantization/run_quantization.sh           # measure the released AWQ model (~15 min)
#   bash quantization/run_quantization.sh --requant # also re-run AWQ calibration (~40 more min)
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -q "llmcompressor==0.15.0" "transformers==5.21.0" "compressed-tensors==0.20.1" datasets matplotlib

AWQ_MODEL="nalshareef/Qwen2.5-1.5B-Instruct-AWQ-W4A16"
if [[ "${1:-}" == "--requant" ]]; then
  python quantization/quantize_awq.py --data data/out/calibration --out Qwen2.5-1.5B-Instruct-AWQ-W4A16
  AWQ_MODEL="Qwen2.5-1.5B-Instruct-AWQ-W4A16"
fi

cd quantization
# Each model in its own process, so memory from one cannot leak into the other.
python measure.py Qwen/Qwen2.5-1.5B-Instruct fp16 --data ../data/out/dev --out-dir ../results/quantization
python measure.py "$AWQ_MODEL" awq --data ../data/out/dev --out-dir ../results/quantization
python make_figures.py ../results/quantization/fp16.json ../results/quantization/awq.json --out-dir ../results/quantization
echo "Done. Results, table.md and figures are in results/quantization/"
