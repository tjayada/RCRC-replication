#!/bin/bash

# Script to run DenseModel for both environments, car_racing and vizdoom

set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

uv run python -m src.training.train --model DenseModel --env car_racing --pool-size 16 --save-dir results/models/car_racing_densemodel

echo "================================================"

uv run python -m src.training.train --model DenseModel --env vizdoom --pool-size 16 --save-dir results/models/vizdoom_densemodel
