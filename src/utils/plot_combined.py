import argparse
import os
import pandas as pd
import logging
from pathlib import Path

from .plotting import plot_combined_training

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Model configuration mapping: (directory_suffix, display_name, color, linestyle)
MODEL_CONFIGS = {
    "densemodel": ("Dense model", "lightblue", "--"),  # dashed
    "visualmodel": ("Visual model", "green", "-"),  # solid
    "rcrc": ("Full RCRC model", "black", "marker"),  # solid with markers
}

# Expected model types (directory suffixes)
EXPECTED_MODELS = ["densemodel", "visualmodel", "rcrc"]


def compute_moving_average(scores: list, window_size: int = 10) -> list:
    """
    Compute moving average of scores with given window size.
    Returns the moving average values, starting at index window_size - 1.
    """
    if len(scores) < window_size:
        raise ValueError(
            f"Not enough data points for moving average: {len(scores)} < {window_size}"
        )
    
    moving_avg = []
    for i in range(window_size - 1, len(scores)):
        window_scores = scores[i - window_size + 1 : i + 1]
        avg = sum(window_scores) / window_size
        moving_avg.append(avg)
    
    return moving_avg


def load_training_stats(csv_path: str, apply_moving_average: bool = True, window_size: int = 10):
    """
    Load training statistics from a CSV file and optionally apply moving average.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Training stats file not found: {csv_path}")

    # logger.info(f"Loading training stats from {csv_path}")
    df = pd.read_csv(csv_path)

    # Validate columns
    required_columns = ["Generation", "BestAvgReward"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    generations = df["Generation"].tolist()
    best_avg_scores = df["BestAvgReward"].tolist()

    # logger.info(f"Loaded {len(generations)} generations of training data")
    # logger.info(
    #    f"Score range: [{min(best_avg_scores):.3f}, {max(best_avg_scores):.3f}]"
    # )
    # Apply moving average if requested
    
    if apply_moving_average:
        moving_avg_scores = compute_moving_average(best_avg_scores, window_size)
        # Start generations at window_size (e.g., 10)
        generations = generations[window_size - 1:]
        return generations, moving_avg_scores
    else:
        return generations, best_avg_scores


def find_model_directories(results_dir: str, env_name: str):
    """
    Find all model directories for a given environment.
    """
    results_path = Path(results_dir)
    if not results_path.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    model_dirs = {}
    for model_type in EXPECTED_MODELS:
        model_dir = results_path / f"{env_name}_{model_type}"
        if model_dir.exists():
            model_dirs[model_type] = model_dir
        else:
            logger.warning(f"Model directory not found: {model_dir}")

    return model_dirs


def format_env_title(env_name: str) -> str:
    """
    Format environment name for display in plot title.
    """
    if env_name == "car_racing":
        return "CarRacing"
    elif env_name == "vizdoom":
        return "VizDoom"
    else:
        # Fallback: capitalize and replace underscores
        return env_name.replace("_", " ").title().replace(" ", "")


def main():
    parser = argparse.ArgumentParser(
        description="Plot combined training progress from all models for an environment"
    )
    parser.add_argument(
        "--env",
        type=str,
        required=True,
        choices=["vizdoom", "car_racing"],
        help="Environment name (vizdoom or car_racing)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/models",
        help="Base directory containing model results (default: results/models)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for the plot (default: results/models/{env}_combined_training.png)",
    )

    args = parser.parse_args()

    try:
        # Find all model directories for this environment
        logger.info(
            f"Looking for model directories in {args.results_dir} for environment {args.env}"
        )
        model_dirs = find_model_directories(args.results_dir, args.env)

        # Check if all expected models are present
        missing_models = set(EXPECTED_MODELS) - set(model_dirs.keys())
        if missing_models:
            raise FileNotFoundError(
                f"Missing required model directories for {args.env}: {', '.join(missing_models)}. "
                f"Expected directories: {[f'{args.env}_{m}' for m in missing_models]}"
            )

        logger.info(f"Found {len(model_dirs)} model directories")

        # Load data from all models
        model_data = []
        for model_type in EXPECTED_MODELS:
            model_dir = model_dirs[model_type]
            csv_path = model_dir / "training_stats.csv"

            # logger.info(f"Loading data for {model_type} from {csv_path}")
            generations, scores = load_training_stats(str(csv_path))

            display_name, color, linestyle = MODEL_CONFIGS[model_type]
            model_data.append((generations, scores, display_name, color, linestyle))

        # Determine output path
        if args.output is None:
            results_path = Path(args.results_dir)
            output_path = results_path / f"{args.env}_combined_training.png"
        else:
            output_path = args.output

        # Format environment title
        env_title = format_env_title(args.env)

        # Set y-axis limits based on environment
        ylim = None  # Auto-scale by default
        if args.env == "vizdoom":
            ylim = (0, 1000)

        # Create combined plot
        # logger.info(f"Creating combined plot: {output_path}")
        plot_combined_training(
            model_data=model_data,
            env_title=env_title,
            output_path=str(output_path),
            ylim=ylim,
        )

        logger.info(f"Combined plot saved successfully to {output_path}")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to create combined plot: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
