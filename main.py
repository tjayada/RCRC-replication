from cmaes import CMA
import numpy as np
import torch
import os
import multiprocessing as mp
import tqdm
import logging
import random
import argparse
from datetime import datetime

from ConvolutionalReservoir import ConvolutionalReservoir
from VisualModel import VisualModel
from DenseModel import DenseModel
from environment_config import get_config
from model_saver import save_base_model, save_training_stats, save_checkpoint
from plotting import plot_training_progress

# Global logger and log file handler
logger = logging.getLogger(__name__)
log_file_handler = None

# Random seed for reproducibility (set for scientific replication study)
RANDOM_SEED = 42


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
        log_file_path = f"training_{timestamp}.log"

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


def log_to_file_only(message: str, level: int = logging.INFO):
    """
    Log a message only to the file handler, not to the console.
    """
    # Temporarily remove console handlers, log, then restore them
    console_handlers = []
    for handler in logger.handlers[:]:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            console_handlers.append(handler)
            logger.removeHandler(handler)

    # Log the message (will only go to file handler now)
    logger.log(level, message)

    # Restore console handlers
    for handler in console_handlers:
        logger.addHandler(handler)


def create_model(model_type: str, seed: int, do_adjust: bool = True):
    """
    Factory function to create the appropriate model based on model type.
    """
    model_type_upper = model_type.upper()
    if model_type_upper == "RCRC":
        return ConvolutionalReservoir(do_adjust=do_adjust, seed=seed)
    elif model_type_upper in ("VISUALMODEL", "VISUAL_MODEL"):
        return VisualModel(do_adjust=do_adjust, seed=seed)
    elif model_type_upper in ("DENSEMODEL", "DENSE_MODEL"):
        return DenseModel(do_adjust=do_adjust, seed=seed)
    else:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: 'RCRC', 'VisualModel', 'DenseModel'"
        )


def has_reset_state(model):
    """
    Check if model has a reset_state method.
    """
    return hasattr(model, "reset_state") and callable(
        getattr(model, "reset_state", None)
    )


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Global variables for worker processes (multiprocessing)
GLOBAL_MODEL_PATH = None
GLOBAL_MODEL_STATE = None
GLOBAL_ENV_CONFIG = None
GLOBAL_RANDOM_SEED = None
GLOBAL_TRIAL_SEED_BASE = None
GLOBAL_TRIAL_COUNTER = None  # mp.Value("i", ...)
GLOBAL_TRIAL_LOCK = None  # mp.Lock()
GLOBAL_MODEL_TYPE = None


def _init_worker(
    model_path, config, seed, trial_seed_base, shared_counter, shared_lock, model_type
):
    """Initialize worker process with model path and environment config."""
    global GLOBAL_MODEL_PATH, GLOBAL_MODEL_STATE, GLOBAL_ENV_CONFIG, GLOBAL_RANDOM_SEED
    global \
        GLOBAL_TRIAL_SEED_BASE, \
        GLOBAL_TRIAL_COUNTER, \
        GLOBAL_TRIAL_LOCK, \
        GLOBAL_MODEL_TYPE

    # Set seed for this worker process
    set_seed(seed)

    # Initialize globals
    GLOBAL_MODEL_PATH = model_path
    GLOBAL_MODEL_STATE = None
    GLOBAL_ENV_CONFIG = config
    GLOBAL_RANDOM_SEED = seed
    GLOBAL_TRIAL_SEED_BASE = trial_seed_base
    GLOBAL_TRIAL_COUNTER = shared_counter
    GLOBAL_TRIAL_LOCK = shared_lock
    GLOBAL_MODEL_TYPE = model_type

    # Set signal handlers to prevent hanging on Ctrl+C in worker processes
    import signal

    signal.signal(signal.SIGINT, signal.SIG_DFL)

    # Set OpenCV to use single thread to avoid conflicts in multiprocessing
    import cv2

    cv2.setNumThreads(1)

    # Set PyTorch to use single thread per worker
    torch.set_num_threads(1)

    # Set environment variables for threading libraries
    # This helps prevent conflicts between multiprocessing and OpenMP
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    # logger.info("Worker process initialized")


def worker_with_path(cmaes_weights):
    """
    Evaluate a candidate solution in a worker process.

    Each worker creates its own environment and model instance to avoid
    pickling issues with multiprocessing.

    Args:
        cmaes_weights: Flat array of readout weights from CMA-ES

    Returns:
        tuple: (cmaes_weights, negative_mean_reward) for CMA-ES optimization
    """
    global GLOBAL_MODEL_STATE, GLOBAL_ENV_CONFIG, GLOBAL_RANDOM_SEED
    global \
        GLOBAL_TRIAL_SEED_BASE, \
        GLOBAL_TRIAL_COUNTER, \
        GLOBAL_TRIAL_LOCK, \
        GLOBAL_MODEL_TYPE

    config = GLOBAL_ENV_CONFIG
    base_seed = GLOBAL_RANDOM_SEED
    model_type = GLOBAL_MODEL_TYPE
    total_reward = []

    # Build model without heavy adjustment; weights will be loaded
    model = create_model(model_type, seed=base_seed, do_adjust=False)

    # Load model state once per worker (lazy loading)
    if GLOBAL_MODEL_STATE is None:
        GLOBAL_MODEL_STATE = torch.load(GLOBAL_MODEL_PATH, map_location="cpu")
    model.load_state_dict(GLOBAL_MODEL_STATE)
    model.eval()

    # Create action controller
    take_action = config.create_action_controller()

    # Reshape weights: (readout_num_actions, readout_dim)
    w_out = torch.tensor(
        cmaes_weights.reshape(config.readout_num_actions, config.readout_dim),
        dtype=torch.float32,
    )

    # Evaluate candidate over 8 trials (average score over 8 episodes)
    for trial in range(8):
        environment = None
        try:
            # Create a fresh environment for each trial with a unique, reproducible seed
            if (
                GLOBAL_TRIAL_COUNTER is not None
                and GLOBAL_TRIAL_LOCK is not None
                and GLOBAL_TRIAL_SEED_BASE is not None
            ):
                with GLOBAL_TRIAL_LOCK:
                    GLOBAL_TRIAL_COUNTER.value += 1
                    unique_offset = GLOBAL_TRIAL_COUNTER.value
                trial_seed = int(GLOBAL_TRIAL_SEED_BASE + unique_offset)
            else:
                trial_seed = base_seed
            environment = config.make_env()

            # Reset the environment with the per-trial seed for reproducibility
            obs, _ = (
                environment.reset(seed=trial_seed)
                if trial_seed is not None
                else environment.reset()
            )
            # Only reset state for models that have a reservoir (RCRC)
            if has_reset_state(model):
                model.reset_state()

            # Convert observation to torch tensor
            if isinstance(obs, dict):
                obs = obs.get("screen", obs)

            if not isinstance(obs, torch.Tensor):
                obs = torch.tensor(obs, dtype=torch.float32)
            else:
                obs = obs.float()

            # Run episode
            done = False
            episode_reward = 0
            max_frames = config.max_frames
            frame = 0

            with torch.no_grad():
                while (not done) and (frame < max_frames):
                    model_output = model(obs)
                    out = torch.matmul(model_output, w_out.T)
                    action = take_action(out)

                    # Convert to numpy if needed (CarRacing returns tensor)
                    if isinstance(action, torch.Tensor):
                        action = action.detach().numpy()

                    # Step environment
                    obs, reward, terminated, truncated, info = environment.step(action)
                    done = terminated or truncated
                    episode_reward += reward
                    frame += 1

                    # Convert next observation to torch tensor
                    if isinstance(obs, dict):
                        obs = obs.get("screen", obs)

                    if not isinstance(obs, torch.Tensor):
                        obs = torch.tensor(obs, dtype=torch.float32)
                    else:
                        obs = obs.float()

            total_reward.append(episode_reward)

        except (AssertionError, RuntimeError) as e:
            # Environment step failed - log and skip this trial
            logger.warning(f"Trial {trial} failed with {type(e).__name__}: {e}")
            total_reward.append(0.0)

        except Exception as e:
            # Unexpected error - log with full traceback
            logger.error(f"Unexpected error in trial {trial}: {e}", exc_info=True)
            total_reward.append(0.0)

        finally:
            # Clean up environment
            if environment is not None:
                try:
                    environment.close()
                except Exception as e:
                    logger.warning(f"Failed to close environment: {e}")

    # Return negative mean reward (CMA-ES minimizes)
    return (cmaes_weights, -np.mean(total_reward))


def main():
    """Main training loop."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train a model using CMA-ES optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
                    Examples:
                    python main.py --model RCRC --env vizdoom
                    python main.py --model VisualModel --env car_racing
                    python main.py --model DenseModel --env vizdoom
                """,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="RCRC",
        choices=["RCRC", "VisualModel", "DenseModel"],
        help="Model type to train (default: RCRC)",
    )
    parser.add_argument(
        "--env",
        type=str,
        default="vizdoom",
        choices=["vizdoom", "car_racing"],
        help="Environment type (default: vizdoom)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED})",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=500,
        help="Number of generations to train (default: 500)",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=16,
        help="Number of worker processes in the pool (default: 16)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save models and checkpoints (default: ./saved_models)",
    )

    args = parser.parse_args()
    model_type = args.model
    env_type = args.env
    random_seed = args.seed
    generations = args.generations
    pool_size = args.pool_size

    # Determine save directory and set up logging early
    save_dir = (
        args.save_dir if args.save_dir else os.path.join(os.getcwd(), "saved_models")
    )

    # Set up logging to file in save directory (construct log path before any path conversion)
    log_file_path = os.path.join(save_dir, "training.log")
    setup_logging(log_file_path)

    # Ensure save_dir is absolute path for file operations (if needed)
    if not os.path.isabs(save_dir):
        save_dir = os.path.abspath(save_dir)

    # Get environment configuration with model-specific readout dimension
    env_config = get_config(env_type, model_type=model_type)

    set_seed(random_seed)
    logger.info(f"Random seed set to {random_seed} for reproducibility")
    logger.info(f"Model type: {model_type}")
    logger.info(f"Number of generations: {generations}")
    logger.info(f"Number of worker processes: {pool_size}")
    logger.info(f"Parallel runs: {env_config.parallel_runs}")
    logger.info(f"Environment type: {env_type}")

    # Set multiprocessing start method
    mp.set_start_method("spawn", force=True)

    # Training parameters
    parallel_runs = env_config.parallel_runs

    logger.info(
        f"Environment config: readout_num_actions={env_config.readout_num_actions}, "
        f"readout_dim={env_config.readout_dim}, optimizer_size={env_config.optimizer_size}"
    )

    # Initialize CMA-ES optimizer
    optimizer = CMA(
        # mean=np.random.normal(loc=0.0, scale=0.1, size=env_config.optimizer_size),
        mean=np.zeros(env_config.optimizer_size),
        sigma=1.0,
        population_size=parallel_runs,
    )

    # Prepare and save base (frozen) model
    fixed_model = create_model(model_type, seed=random_seed, do_adjust=True)
    model_state_path = save_base_model(fixed_model, save_dir)
    logger.info(f"Saved base model to {os.path.relpath(model_state_path)}")

    # Track metrics
    gen_indices = []
    best_avg_scores = []
    mean_avg_scores = []

    # Track global best
    best_global_score = float("-inf")
    best_global_weights = None
    best_global_gen = None

    # Configure TRIAL_SEED base and shared mp counter/lock for diversified but reproducible env seeds
    trial_seed_base = int(random_seed)

    shared_counter = mp.Value("i", 0)
    shared_lock = mp.Lock()

    # Training loop
    pbar = tqdm.tqdm(range(generations), dynamic_ncols=True)
    for gen in pbar:
        # Ask for candidate solutions
        candidates = [optimizer.ask() for _ in range(parallel_runs)]

        # Evaluate candidates in parallel
        # Use map_async for better error handling and to detect hangs
        with mp.Pool(
            pool_size,
            initializer=_init_worker,
            initargs=(
                model_state_path,
                env_config,
                random_seed,
                trial_seed_base,
                shared_counter,
                shared_lock,
                model_type,
            ),
        ) as pool:
            async_result = pool.map_async(worker_with_path, candidates, chunksize=1)
            # Wait for results
            try:
                solutions = async_result.get()
            except KeyboardInterrupt:
                logger.warning("Received KeyboardInterrupt during generation")
                pool.terminate()
                pool.join()
                raise

        # Update optimizer
        optimizer.tell(solutions)

        # Process results
        avg_rewards = np.array([-s[1] for s in solutions], dtype=np.float64)
        best_avg = float(np.max(avg_rewards))
        mean_avg = float(np.mean(avg_rewards))

        best_solution = min(solutions, key=lambda s: s[1])
        best_weights = best_solution[0]

        # Update progress bar
        pbar.set_description(f"Gen {gen} | Best {best_avg:.1f} | Mean {mean_avg:.1f}")

        # Write detailed message to log file only (doesn't interrupt tqdm)
        log_to_file_only(
            f"Generation {gen}: Best Avg Reward over 8 trials "
            f"(among {parallel_runs} workers): {best_avg:.3f} | Mean: {mean_avg:.3f}"
        )

        # Write shorter message to terminal using tqdm.write (doesn't interrupt progress bar)
        tqdm.tqdm.write(f"Gen {gen}: Best {best_avg:.3f} | Mean {mean_avg:.3f}")

        # Track metrics
        gen_indices.append(gen)
        best_avg_scores.append(best_avg)
        mean_avg_scores.append(mean_avg)

        # Save training statistics
        out_csv = os.path.join(save_dir, "training_stats.csv")
        save_training_stats(gen_indices, best_avg_scores, mean_avg_scores, out_csv)

        # Save global best
        if best_avg > best_global_score:
            best_global_score = best_avg
            best_global_weights = best_weights
            best_global_gen = gen
            save_checkpoint(
                generation=best_global_gen,
                avg_reward=best_global_score,
                readout_weights=best_global_weights,
                model_state_path=model_state_path,
                output_path=os.path.join(save_dir, "best_overall.pth"),
            )

    # Final plot
    env_title = "VizDoom" if env_config.env_type.value == "vizdoom" else "CarRacing"
    plot_output = os.path.join(save_dir, "training_progress.png")
    try:
        plot_training_progress(
            gen_indices, best_avg_scores, mean_avg_scores, env_title, plot_output
        )
        logger.info(f"Saved training plot to {os.path.relpath(plot_output)}")
    except Exception as e:
        logger.warning(f"Failed to create plot: {e}")

    logger.info("Training completed")


if __name__ == "__main__":
    main()
