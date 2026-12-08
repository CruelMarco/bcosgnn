#!/bin/bash
export PYTHONPATH="${PYTHONPATH}:/home/moso00002/bcosgnn/bcosgnn"
echo "Running Di-Halo-Benzene Explainer Baselines..."
python3 run_explainer_baselines_di_halo.py
echo "Done!"
