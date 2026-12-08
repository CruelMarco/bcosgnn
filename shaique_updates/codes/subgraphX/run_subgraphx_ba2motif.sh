#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Running SubGraphX_BA2Motif.py..."

exec python3 -u /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/subgraphX/SubGraphX_BA2Motif.py

echo "done"