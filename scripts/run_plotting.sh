#!/bin/bash

# Script to plot combined training progress from all models for an environment

set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

uv run python -m src.utils.plot_combined --env car_racing --results-dir results/models

echo "================================================"

uv run python -m src.utils.plot_combined --env vizdoom --results-dir results/models
