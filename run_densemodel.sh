#!/bin/bash

# Script to run DenseModel for both environments, car_racing and vizdoom

set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

echo "================================================"
echo "Starting DenseModel for car_racing environment..."
uv run python main.py --model DenseModel --env car_racing --pool-size 16 --save-dir car_racing_densemodel

echo "================================================"
echo "Starting DenseModel for vizdoom environment..."
uv run python main.py --model DenseModel --env vizdoom --pool-size 16 --save-dir vizdoom_densemodel