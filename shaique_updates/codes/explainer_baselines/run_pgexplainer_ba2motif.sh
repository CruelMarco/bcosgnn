#!/bin/bash
export PYTHONPATH="${PYTHONPATH}:/home/moso00002/bcosgnn/bcosgnn"
echo "Running BA2Motif PGExplainer Baselines..."
python3 /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines/run_pgexplainer_ba2motif.py
echo "Done!"
