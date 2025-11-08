#!/bin/bash

# Script to run Canonical Correlation Analysis for both environments, car_racing and vizdoom

set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

echo "================================================"
echo "Starting CCA analysis for car_racing environment..."
uv run python canonical_correlation_analysis.py --env car_racing --save-dir results_car_racing --trials 20 --generate-features

echo "================================================"
echo "Starting CCA analysis for vizdoom environment..."
uv run python canonical_correlation_analysis.py --env vizdoom --save-dir results_vizdoom --trials 100 --generate-features
