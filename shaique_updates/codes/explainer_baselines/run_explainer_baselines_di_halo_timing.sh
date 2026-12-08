#!/bin/bash
export PYTHONPATH="${PYTHONPATH}:/home/moso00002/bcosgnn/bcosgnn"
echo "Running DI Halo Explainer Baselines Timing..."
python3 /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines/run_explainer_baselines_di_halo_timing.py
echo "Done!"
