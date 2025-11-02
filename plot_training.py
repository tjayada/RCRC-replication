import argparse
import os
import pandas as pd
import logging

from plotting import plot_training_progress

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_training_stats(csv_path: str):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Training stats file not found: {csv_path}")

    logger.info(f"Loading training stats from {csv_path}")
    df = pd.read_csv(csv_path)

    # Validate columns
    required_columns = ["Generation", "BestAvgReward", "MeanAvgReward"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    gen_indices = df["Generation"].tolist()
    best_avg_scores = df["BestAvgReward"].tolist()
    mean_avg_scores = df["MeanAvgReward"].tolist()

    logger.info(f"Loaded {len(gen_indices)} generations of training data")
    logger.info(
        f"Best score range: [{min(best_avg_scores):.3f}, {max(best_avg_scores):.3f}]"
    )
    logger.info(
        f"Mean score range: [{min(mean_avg_scores):.3f}, {max(mean_avg_scores):.3f}]"
    )

    return gen_indices, best_avg_scores, mean_avg_scores


def main():
    parser = argparse.ArgumentParser(
        description="Plot training progress from training_stats.csv"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="training_stats.csv",
        help="Path to training stats CSV file (default: training_stats.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="training_progress.png",
        help="Output path for the plot (default: training_progress.png)",
    )
    parser.add_argument(
        "--env_type",
        type=str,
        choices=["vizdoom", "car_racing"],
        default=None,
        help="Environment type for plot title (auto-detected from CSV if not specified)",
    )

    args = parser.parse_args()

    try:
        # Load training statistics
        gen_indices, best_avg_scores, mean_avg_scores = load_training_stats(args.csv)

        # Determine environment type
        if args.env_type:
            env_title = "VizDoom" if args.env_type == "vizdoom" else "CarRacing"
        else:
            # Auto-detect from filename or use default
            # Could also infer from reward ranges if needed
            env_title = "CarRacing"  # Default, user can override with --env_type

        # Create plot
        logger.info(f"Creating plot: {args.output}")
        plot_training_progress(
            gen_indices=gen_indices,
            best_avg_scores=best_avg_scores,
            mean_avg_scores=mean_avg_scores,
            env_title=env_title,
            output_path=args.output,
        )

        logger.info(f"Plot saved successfully to {args.output}")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to create plot: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
