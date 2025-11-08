import os
import numpy as np
import argparse
import torch
import logging
import random
from datetime import datetime
from typing import List, Dict, Tuple
from itertools import combinations
from tqdm import tqdm

from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler

from environment_config import get_config
from ConvolutionalReservoir import ConvolutionalReservoir

import warnings

warnings.filterwarnings("ignore")

# Global logger and log file handler
logger = logging.getLogger(__name__)
log_file_handler = None


def setup_logging(log_file_path: str = None):
    global log_file_handler

    # Remove existing handlers to avoid duplicates
    logger.handlers = []

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file_path = f"cca_analysis_{timestamp}.log"

    # Ensure directory exists
    log_dir = os.path.dirname(log_file_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    log_file_handler = logging.FileHandler(log_file_path, mode="w", encoding="utf-8")
    log_file_handler.setLevel(logging.INFO)
    log_file_handler.setFormatter(formatter)
    logger.addHandler(log_file_handler)

    logger.setLevel(logging.INFO)
    logger.info(f"Logging initialized. Log file: {log_file_path}")

    return log_file_path


def logged_write(message: str, level: int = logging.INFO):
    """
    Write message to both tqdm (for progress bars) and logger (for file logging).

    Args:
        message: Message to write
        level: Logging level (default: INFO)
    """
    # tqdm.write(message)
    if level == logging.INFO:
        logger.info(message)
    elif level == logging.WARNING:
        logger.warning(message)
    elif level == logging.ERROR:
        logger.error(message)
    elif level == logging.DEBUG:
        logger.debug(message)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def roll_out_random_features(
    env_type: str,
    model_seeds: List[int],
    trials: int = 20,
    frames_per_trial: int = 1000,
    base_env_seed: int = 42,
    base_action_seed: int = 1234,
    save_dir: str = None,
) -> Dict[int, np.ndarray]:
    """
    Run a single environment; at each frame play a random action and record features
    from multiple randomly initialized models (same observation per frame for all models).

    Returns a dict: seed -> features array of variable shape (n_frames, feature_dim),
    where n_frames may vary depending on early termination of trials.
    Optionally saves each array to disk if save_dir is provided.
    """
    logged_write("Running environment and collecting features...")

    logged_write(f"Environment: {env_type}")
    logged_write(f"Models: {len(model_seeds)} seeds")
    logged_write(f"Trials: {trials}")
    logged_write(f"Max frames per trial: {frames_per_trial}")

    env_config = get_config(env_type)

    # Prepare environment
    env = env_config.make_env()

    # Create models
    models = [ConvolutionalReservoir(seed=s, include_bias=False) for s in model_seeds]

    # Determine feature dimension from a dry run on zeros input
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
        feat_dim = models[0](dummy).shape[1]

    # Use lists to collect features dynamically since frame counts are variable
    features_by_seed: Dict[int, List[np.ndarray]] = {s: [] for s in model_seeds}

    # Optional save directory
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    # Ensure reproducible env RNG and action RNG per trial
    set_seed(base_env_seed)

    # Progress bar tracks trials, not frames (since frame counts are variable)
    pbar = tqdm(
        total=trials, desc="Collecting features", unit="trial", position=0, leave=True
    )

    total_frames_collected = 0

    for trial in range(trials):
        # Reset environment with fixed seed for reproducible observation stream
        obs, _ = env.reset(seed=base_env_seed + trial)

        # Seed the action space RNG to make random actions reproducible per trial
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(base_action_seed + trial)

        # Reset model states at the start of each trial
        for m in models:
            if hasattr(m, "reset_state"):
                m.reset_state()

        trial_frames = 0
        for frame in range(frames_per_trial):
            # Observation to torch tensor (expects (1, 3, 64, 64))
            if not isinstance(obs, torch.Tensor):
                obs_t = torch.tensor(obs, dtype=torch.float32)
            else:
                obs_t = obs.float()

            # Extract features for each model on the same observation
            with torch.no_grad():
                for s, m in zip(model_seeds, models):
                    feats = m(obs_t)
                    # Append feature as numpy array to the list for this seed
                    features_by_seed[s].append(feats.squeeze(0).cpu().numpy())

            # Take a random action (consistent RNG per trial)
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)

            trial_frames += 1
            total_frames_collected += 1

            # If env ends early, break out of frame loop for this trial
            if terminated or truncated:
                break

        # Update progress bar after each trial completes
        pbar.update(1)
        pbar.set_description(f"Trial {trial + 1}/{trials} (frames: {trial_frames})")
        pbar.set_postfix({"total_frames": total_frames_collected})

    pbar.close()

    # Concatenate all collected features for each seed into a single array
    logged_write(f"Total environment frames processed: {total_frames_collected}")
    features_by_seed_arrays: Dict[int, np.ndarray] = {}
    for s in model_seeds:
        if len(features_by_seed[s]) > 0:
            features_by_seed_arrays[s] = np.vstack(features_by_seed[s]).astype(
                np.float32
            )
        else:
            # Handle edge case where no features were collected
            features_by_seed_arrays[s] = np.zeros((0, feat_dim), dtype=np.float32)
            logged_write(
                f"Seed {s}: WARNING - No features collected", level=logging.WARNING
            )

    # Save to disk if requested
    if save_dir is not None:
        for s in model_seeds:
            out_path = os.path.join(save_dir, f"features_seed_{s}.npy")
            np.save(out_path, features_by_seed_arrays[s])
        logged_write(f"All features saved to {save_dir}")

    return features_by_seed_arrays


def perform_cca_for_paper_replication(
    X: np.ndarray,
    Y: np.ndarray,
) -> float:
    """
    Replicate paper's CCA approach: compute maximum canonical correlation (first component only).

    Args:
        X: First feature array of shape (n_samples, n_features)
        Y: Second feature array of shape (n_samples, n_features)
        verbose: Whether to print intermediate steps

    Returns:
        Maximum canonical correlation (scalar between -1 and 1)
    """
    assert X.shape[0] == Y.shape[0], "X and Y must have the same number of samples"

    # Standardize features (standard practice for CCA)
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X = scaler_X.fit_transform(X)
    Y = scaler_Y.fit_transform(Y)

    # Handle any NaN/Inf after standardization (shouldn't happen with good data)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

    # Single component CCA - just the maximum correlation
    try:
        cca = CCA(n_components=1, max_iter=1000, tol=1e-6)
        X_c, Y_c = cca.fit_transform(X, Y)

        # Compute canonical correlation for the first (and only) component
        max_corr = np.corrcoef(X_c[:, 0], Y_c[:, 0])[0, 1]

        return max_corr

    except np.linalg.LinAlgError as e:
        logger.error(f"CCA failed with LinAlgError: {e}")
        return np.nan
    except Exception as e:
        logger.error(f"CCA failed with unexpected error: {e}")
        return np.nan


def perform_cca_comparisons_paper_style(
    features_by_seed: Dict[int, np.ndarray],
) -> Tuple[Dict[Tuple[int, int], float], Dict[str, float]]:
    """
    Perform CCA between all pairs of seeds

    For each pair (i, j), compute the maximum canonical correlation ρ(i,j).
    Report summary statistics.

    Args:
        features_by_seed: Dictionary mapping seed -> features array (n_samples, n_features)

    Returns:
        Tuple of:
        - Dictionary mapping (seed1, seed2) -> maximum canonical correlation
        - Dictionary with summary statistics (mean, std, min, max, median, count)
    """
    seeds = sorted(features_by_seed.keys())
    results = {}
    all_correlations = []

    total_pairs = len(list(combinations(seeds, 2)))

    logged_write(f"Computing CCA for {total_pairs} pairs of seeds...")

    # Progress bar for CCA comparisons
    pairs_list = list(combinations(seeds, 2))
    pbar = tqdm(pairs_list, desc="CCA Comparisons", unit="pair", position=0, leave=True)

    for seed1, seed2 in pbar:
        X = features_by_seed[seed1]
        Y = features_by_seed[seed2]

        pbar.set_description(f"Comparing seed {seed1} vs {seed2}")

        try:
            max_corr = perform_cca_for_paper_replication(X, Y)

            if not np.isnan(max_corr):
                results[(seed1, seed2)] = max_corr
                all_correlations.append(max_corr)
                pbar.set_postfix({"corr": f"{max_corr:.6f}"})
            else:
                pbar.set_postfix({"status": "FAILED (NaN)"})

        except Exception as e:
            pbar.set_postfix({"status": f"ERROR: {str(e)[:20]}"})
            logger.error(f"  Failed with exception: {e}")
            continue

    pbar.close()

    summary_stats = {}

    if len(all_correlations) > 0:
        all_correlations = np.array(all_correlations)
        mean_corr = np.mean(all_correlations)
        std_corr = np.std(all_correlations, ddof=1)  # Use sample std
        min_corr = np.min(all_correlations)
        max_corr = np.max(all_correlations)
        median_corr = np.median(all_correlations)

        summary_stats = {
            "mean": float(mean_corr),
            "std": float(std_corr),
            "min": float(min_corr),
            "max": float(max_corr),
            "median": float(median_corr),
            "count": len(all_correlations),
        }

        logged_write(f"Summary statistics (across {len(all_correlations)} pairs):")
        logged_write(
            f"  Mean maximum canonical correlation: {mean_corr:.5f} ± {std_corr:.4f}"
        )
        logged_write(f"  Min: {min_corr:.5f}")
        logged_write(f"  Max: {max_corr:.5f}")
        logged_write(f"  Median: {median_corr:.5f}")

        logged_write(f"  Results:       {mean_corr:.5f} ± {std_corr:.4f}")

    return results, summary_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Canonical Correlation Analysis for feature extraction (paper replication)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--env",
        type=str,
        choices=["car_racing", "vizdoom"],
        default="car_racing",
        help="Environment type to use",
    )

    parser.add_argument(
        "--generate-features",
        action="store_true",
        help="Generate new features instead of loading from disk",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of trials to run for feature extraction",
    )

    parser.add_argument(
        "--frames-per-trial", type=int, default=1000, help="Number of frames per trial"
    )

    parser.add_argument(
        "--num-seeds", type=int, default=20, help="Number of model seeds to use"
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save/load features and results (default: ./results)",
    )

    parser.add_argument(
        "--base-env-seed",
        type=int,
        default=42,
        help="Base seed for environment randomization",
    )

    parser.add_argument(
        "--base-action-seed",
        type=int,
        default=1234,
        help="Base seed for action randomization",
    )

    args = parser.parse_args()

    # Set defaults
    ENV_TYPE = args.env
    MODEL_SEEDS = list(range(1, args.num_seeds + 1))
    TRIALS = args.trials
    FRAMES_PER_TRIAL = args.frames_per_trial
    SAVE_DIR = args.save_dir if args.save_dir else os.path.join(os.getcwd(), "results")

    # Set up logging to file
    log_file_path = os.path.join(SAVE_DIR, "cca_analysis.log")
    setup_logging(log_file_path)

    logged_write("Canonical correlation analysis")
    logged_write(f"Environment: {ENV_TYPE}")
    logged_write(
        f"Model seeds: {len(MODEL_SEEDS)} ({MODEL_SEEDS[0]}..{MODEL_SEEDS[-1]})"
    )
    logged_write(f"Save directory: {SAVE_DIR}")

    # Option 1: Generate new features
    if args.generate_features:
        logged_write("Mode: GENERATING NEW FEATURES")

        feats = roll_out_random_features(
            env_type=ENV_TYPE,
            model_seeds=MODEL_SEEDS,
            trials=TRIALS,
            frames_per_trial=FRAMES_PER_TRIAL,
            # include_bias=INCLUDE_BIAS,
            base_env_seed=args.base_env_seed,
            base_action_seed=args.base_action_seed,
            save_dir=SAVE_DIR,
        )
    else:
        # Option 2: Load pre-computed features
        logged_write("Mode: LOADING PRE-COMPUTED FEATURES")
        logged_write(f"Loading features from {SAVE_DIR}...")

        feats = {}
        missing_files = []

        for s in MODEL_SEEDS:
            feature_path = os.path.join(SAVE_DIR, f"features_seed_{s}.npy")
            if not os.path.exists(feature_path):
                missing_files.append(feature_path)
            else:
                feats[s] = np.load(feature_path)

        if missing_files:
            logged_write("")
            logged_write("ERROR: Missing feature files:", level=logging.ERROR)
            for f in missing_files:
                logged_write(f"  - {f}", level=logging.ERROR)
            logged_write("")
            logged_write(
                "Please generate features first using --generate-features flag",
                level=logging.ERROR,
            )
            exit(1)

    # validate data
    for s, arr in feats.items():
        has_nan = np.any(np.isnan(arr))
        has_inf = np.any(np.isinf(arr))
        mean_val = np.mean(arr)
        std_val = np.std(arr)

        if has_nan or has_inf:
            logged_write(
                f"  WARNING: Seed {s} contains NaN={has_nan}, Inf={has_inf}",
                level=logging.WARNING,
            )

    logged_write("Data validation complete")

    # Perform CCA comparisons (paper replication)
    results, summary_stats = perform_cca_comparisons_paper_style(feats)

    # Save results using numpy
    if len(results) > 0:
        results_path_npy = os.path.join(SAVE_DIR, "cca_results.npy")
        np.save(results_path_npy, results)
        logged_write(f"Saved CCA results to {results_path_npy}")

    else:
        logged_write("")
        logged_write("WARNING: No results to save!", level=logging.WARNING)
        logger.warning("No results to save!")

    logger.info("Analysis complete. All logs saved to file.")
