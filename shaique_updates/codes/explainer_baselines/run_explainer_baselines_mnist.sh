#!/bin/bash
export PYTHONPATH="${PYTHONPATH}:/home/moso00002/bcosgnn/bcosgnn"
echo "Running MNIST-75sp Explainer Baselines (InputXGradient)..."
python3 /home/moso00002/bcosgnn/bcosgnn/shaique_updates/codes/explainer_baselines/run_explainer_baselines_mnist.py
echo "Done!"
