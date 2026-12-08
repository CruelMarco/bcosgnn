#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Running SubGraphX_di_halo.py..."

exec python3 -u /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/subgraphX/SubGraphX_di_halo.py

echo "done"