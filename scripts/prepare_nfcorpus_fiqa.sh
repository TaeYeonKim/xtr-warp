#!/usr/bin/env bash
# Prepare datasets + model, build indexes, and run the nfcorpus/fiqa experiments.
#
# Requires network access to:
#   - huggingface.co (+ cdn-lfs.huggingface.co / cas-bridge.xethub.hf.co)   [model]
#   - public.ukp.informatik.tu-darmstadt.de                                 [BEIR data]
#
# Usage: bash scripts/prepare_nfcorpus_fiqa.sh
set -euo pipefail
cd "$(dirname "$0")/.."

set -o allexport; source .env; set +o allexport

# 1. Extract datasets (downloads the BEIR zips on first run)
for dataset in nfcorpus fiqa; do
    if [ ! -f "${BEIR_COLLECTION_PATH}/${dataset}/collection.tsv" ]; then
        python utility/extract_collection.py -d "${dataset}" -i "${BEIR_COLLECTION_PATH}" -s test
    fi
done

# 2. Pre-download the XTR checkpoint into the HF cache (encoder + 2_Dense head)
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("google/xtr-base-en",
                  allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors",
                                  "spiece.model", "2_Dense/*"])
print("#> google/xtr-base-en cached")
PY

# 3. Build indexes (nbits=4, test split) — CPU-safe runner (nranks=1)
for dataset in nfcorpus fiqa; do
    if [ ! -f "${INDEX_ROOT}/beir-${dataset}.split=test.nbits=4/residuals.repacked.compacted.pt" ]; then
        python scripts/build_index_cpu.py -c beir -d "${dataset}" -s test -n 4
    fi
done

# 4. Run the experiment (nfcorpus first, then both)
python executor.py -c experiments/configs/warp_nfcorpus_fiqa_test.json -o

echo "#> Done. Results: experiments/results/warp_nfcorpus_fiqa_test.json"
