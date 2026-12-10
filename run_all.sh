#!/usr/bin/env bash
# Run the whole analysis: rankings, flag credibility, and the method comparison.
#
# Usage:
#   ./run_all.sh [path/to/public_reviews_dataset_cleaned.csv]
#
# Set PYTHON to use a different interpreter, e.g. PYTHON=python ./run_all.sh
set -euo pipefail

cd "$(dirname "$0")"

DATA="${1:-public_reviews_dataset_cleaned.csv}"
PYTHON="${PYTHON:-python3}"

if [[ ! -f "$DATA" ]]; then
    echo "Dataset not found: $DATA" >&2
    echo "Download it into this folder or pass its path: ./run_all.sh path/to/file.csv" >&2
    exit 1
fi

echo "=== Part 1: Product rankings ==="
"$PYTHON" rank_products.py "$DATA"

echo
echo "=== Part 2: Flag credibility ==="
"$PYTHON" flag_credibility.py "$DATA" results

echo
echo "=== Part 3: Comparing ranking methods ==="
"$PYTHON" compare_rankers.py "$DATA" results/comparison

echo
echo "Done. Outputs: rankings.csv, results/, results/comparison/"