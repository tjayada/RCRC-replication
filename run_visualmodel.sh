#!/bin/bash

# Script to run VisualModel for both environments, car_racing and vizdoom

set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

echo "================================================"
echo "Starting VisualModel for car_racing environment..."
uv run python main.py --model VisualModel --env car_racing --pool-size 16 --save-dir car_racing_visualmodel

echo "================================================"
echo "Starting VisualModel for vizdoom environment..."
uv run python main.py --model VisualModel --env vizdoom --pool-size 16 --save-dir vizdoom_visualmodel