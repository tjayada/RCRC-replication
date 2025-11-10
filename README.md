# RCRC-replication

Implementation and replication of the paper "Reinforcement learning with convolutional reservoir computing" by Chang and Futagami (2019).

## Project Structure

```
rcrc-replication/
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   ├── convolutional_reservoir.py
│   │   ├── visual_model.py
│   │   └── dense_model.py
│   ├── environments/             # Environment configurations and wrappers
│   │   ├── env_wrappers.py
│   │   ├── action_controller.py
│   │   └── environment_config.py
│   ├── training/                 # Training scripts
│   │   └── train.py
│   ├── evaluation/               # Evaluation scripts
│   │   └── evaluate.py
│   ├── analysis/                 # Analysis scripts
│   │   └── canonical_correlation_analysis.py
│   └── utils/                    # Utility functions
│       ├── logging.py
│       ├── model_utils.py
│       ├── model_saver.py
│       └── plotting.py
├── scripts/                      # Executable scripts
│   ├── run_cca.sh
│   ├── run_densemodel.sh
│   ├── run_visualmodel.sh
│   └── plot_training.py
├── results/                      # All outputs (gitignored)
│   ├── models/                   # Trained models
│   └── cca/                      # CCA analysis results
├── pyproject.toml
└── README.md
```

## Installation

This project uses `uv` for dependency management. Install dependencies with:

```bash
uv sync
```

## Usage

### Training

Train a model using CMA-ES optimization:

```bash
# Train RCRC model on VizDoom
uv run python -m src.training.train --model RCRC --env vizdoom

# Train VisualModel on CarRacing
uv run python -m src.training.train --model VisualModel --env car_racing

# Train DenseModel with custom parameters
uv run python -m src.training.train --model DenseModel --env vizdoom --generations 1000 --pool-size 32
```

### Evaluation

Evaluate a trained model:

```bash
# Evaluate RCRC model
uv run python -m src.evaluation.evaluate --model_type RCRC --env_type vizdoom --checkpoint best_overall.pth

# Evaluate with custom episodes
uv run python -m src.evaluation.evaluate --model_type VisualModel --env_type car_racing --episodes 20
```

### Canonical Correlation Analysis

Run CCA analysis:

```bash
# Generate features and run CCA analysis
uv run python -m src.analysis.canonical_correlation_analysis --env car_racing --generate-features --trials 20

# Load pre-computed features and run CCA
uv run python -m src.analysis.canonical_correlation_analysis --env vizdoom --trials 100
```

### Plotting Training Progress

Plot training progress from a CSV file:

```bash
uv run python scripts/plot_training.py --csv results/models/vizdoom_rcrc/training_stats.csv --output training_plot.png
```

### Running Scripts

Use the provided shell scripts for common tasks:

```bash
# Run CCA analysis for both environments
./scripts/run_cca.sh

# Train DenseModel for both environments
./scripts/run_densemodel.sh

# Train VisualModel for both environments
./scripts/run_visualmodel.sh
```

## Command-Line Arguments

### Training (`src.training.train`)

- `--model`: Model type (`RCRC`, `VisualModel`, `DenseModel`)
- `--env`: Environment type (`vizdoom`, `car_racing`)
- `--seed`: Random seed for reproducibility (default: 42)
- `--generations`: Number of generations to train (default: 500)
- `--pool-size`: Number of worker processes (default: 16)
- `--save-dir`: Directory to save models (default: `./results/models/{env}_{model}`)

### Evaluation (`src.evaluation.evaluate`)

- `--model_type`: Model type to evaluate
- `--env_type`: Environment type
- `--checkpoint`: Checkpoint file name (default: `best_overall.pth`)
- `--model_dir`: Directory containing saved models (default: `saved_models`)
- `--mode`: Render mode (`rgb_array`, `human`)
- `--episodes`: Number of episodes to evaluate (default: 10)
- `--seed`: Random seed for evaluation

### CCA Analysis (`src.analysis.canonical_correlation_analysis`)

- `--env`: Environment type (`car_racing`, `vizdoom`)
- `--generate-features`: Generate new features instead of loading from disk
- `--trials`: Number of trials to run for feature extraction (default: 20)
- `--frames-per-trial`: Number of frames per trial (default: 1000)
- `--num-seeds`: Number of model seeds to use (default: 20)
- `--save-dir`: Directory to save/load features and results
- `--base-env-seed`: Base seed for environment randomization (default: 42)
- `--base-action-seed`: Base seed for action randomization (default: 1234)

## Results

All results are saved in the `results/` directory:
- `results/models/`: Trained models and checkpoints
- `results/cca/`: CCA analysis results and features

## Development

The codebase is organized into modules:
- **Models**: Neural network architectures (RCRC, VisualModel, DenseModel)
- **Environments**: Environment wrappers and configurations
- **Training**: CMA-ES training loop
- **Evaluation**: Model evaluation scripts
- **Analysis**: CCA analysis for feature extraction
- **Utils**: Shared utilities (logging, model creation, plotting, etc.)

## License

See LICENSE file for details.
