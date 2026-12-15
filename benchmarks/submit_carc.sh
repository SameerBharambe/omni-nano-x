#!/bin/bash
#SBATCH --job-name=omni-nano-x-gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=omni_nano_gpu_%j.log

set -euo pipefail

nvidia-smi
uv venv --python 3.12
uv pip install -e ".[dev,gpu]"
uv run pytest -v
uv run python benchmarks/run_gpu_eval.py --device cuda --steps 80 --json-out gpu_results.json
