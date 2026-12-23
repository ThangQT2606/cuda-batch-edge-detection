#!/usr/bin/env bash
# Build the project, fetch data if needed, process every image on the GPU and
# store proof of execution (console log, GPU info, montage) in proof/.
# Extra arguments are passed to the executable, e.g.  ./run.sh --threshold 80
set -eo pipefail
cd "$(dirname "$0")"

if [ -z "$(ls -A data/input 2>/dev/null)" ]; then
    bash scripts/download_data.sh
fi

make

mkdir -p proof data/output
nvidia-smi > proof/nvidia-smi.txt 2>&1 || echo "nvidia-smi not available" > proof/nvidia-smi.txt

./bin/batchEdgeDetector --input data/input --output data/output \
    --threshold 60 --streams 4 --verify "$@" 2>&1 | tee proof/run_log.txt

cp data/output/results.csv proof/results.csv
python3 -c "import PIL" 2>/dev/null || python3 -m pip install --user -q pillow || true
python3 scripts/make_montage.py --input data/input --output data/output \
    --out proof/montage.jpg || echo "(montage skipped: python3 + Pillow needed)"
echo "Proof of execution saved in proof/"
