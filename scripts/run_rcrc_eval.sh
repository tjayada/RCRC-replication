#!/bin/bash

# Script to run RCRC evaluation for both environments, car_racing and vizdoom


set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used

uv run python -m src.evaluation.evaluate --model_type RCRC --env_type car_racing --model_dir results/models/car_racing_rcrc

uv run python -m src.evaluation.evaluate --model_type RCRC --env_type vizdoom --model_dir results/models/vizdoom_rcrc
