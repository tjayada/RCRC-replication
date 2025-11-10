#!/bin/bash

# Script to run Canonical Correlation Analysis for both environments, car_racing and vizdoom

set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

uv run python -m src.analysis.canonical_correlation_analysis --env car_racing --save-dir results/cca/car_racing --trials 20 --generate-features

echo "================================================"

uv run python -m src.analysis.canonical_correlation_analysis --env vizdoom --save-dir results/cca/vizdoom --trials 100 --generate-features
