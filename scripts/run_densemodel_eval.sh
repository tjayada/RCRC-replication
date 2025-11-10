#!/bin/bash

# Script to run DenseModel evaluation for both environments, car_racing and vizdoom


set -e  # Exit immediately if a command exits with a non-zero status
set -u  # Exit if an undefined variable is used


uv run python -m src.evaluation.evaluate --model_type DenseModel --env_type car_racing --model_dir results/models/car_racing_densemodel


uv run python -m src.evaluation.evaluate --model_type DenseModel --env_type vizdoom --model_dir results/models/vizdoom_densemodel

