#!/bin/bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:/home/moso00002/bcosgnn/bcosgnn"
export DGL_DISABLE_GRAPHBOLT=1
export PYTHONUNBUFFERED=1
echo "Python version: $(python3 --version)"
echo "Installing DGL and torchdata (submit-node safe)..."
python3 -m pip install --no-cache-dir --upgrade pip
python3 -m pip install --no-cache-dir "dgl==2.1.0" "torchdata>=0.7,<0.8"
echo "Running SUNNY-GNN Di-Halo Benzene..."
python3 -u /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/sunny_gnn/run_sunnygnn_dihalo.py
echo "Done!"
