#!/bin/bash
export PYTHONPATH="${PYTHONPATH}:/home/moso00002/bcosgnn/bcosgnn"
echo "Running BA2Motif Explainer Baselines..."
python3 /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines/run_explainer_baselines_ba2motif.py
echo "Done!"
