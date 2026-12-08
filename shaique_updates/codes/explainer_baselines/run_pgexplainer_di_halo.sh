#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

exec python3 -u /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines/run_pgexplainer_di_halo.py
