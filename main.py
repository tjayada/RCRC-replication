from cmaes import CMA
import numpy as np
import torch
import os
import collections
import multiprocessing as mp
import tqdm
import logging

from ConvolutionalReservoir import ConvolutionalReservoir
from environment_config import get_config
from model_saver import save_base_model, save_training_stats, save_checkpoint
from plotting import plot_training_progress

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Configuration: Choose environment type
# Options: "vizdoom" or "car_racing"
ENV_TYPE = "vizdoom"
# ENV_TYPE = "car_racing"

# Get environment configuration
env_config = get_config(ENV_TYPE)

# Global variables for worker processes (multiprocessing)
GLOBAL_MODEL_PATH = None
GLOBAL_MODEL_STATE = None
GLOBAL_ENV_CONFIG = None


def _init_worker(model_path, config):
    """Initialize worker process with model path and environment config."""
    global GLOBAL_MODEL_PATH, GLOBAL_MODEL_STATE, GLOBAL_ENV_CONFIG

    # Initialize globals
    GLOBAL_MODEL_PATH = model_path
    GLOBAL_MODEL_STATE = None
    GLOBAL_ENV_CONFIG = config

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
    global GLOBAL_MODEL_STATE, GLOBAL_ENV_CONFIG

    config = GLOBAL_ENV_CONFIG
    total_reward = []

    # Build model without heavy adjustment; weights will be loaded
    model = ConvolutionalReservoir(do_adjust=False)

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
    for trial in range(2):
        environment = None
        try:
            # Create a fresh environment for each trial to avoid multiprocessing issues
            environment = config.make_env()

            # Reset the environment
            obs, _ = environment.reset()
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
            max_frames = 1_000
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
    # Set multiprocessing start method
    mp.set_start_method("spawn", force=True)

    # Training parameters
    pool_size = 16
    parallel_runs = 16
    generations = 500

    # logger.info(f"Starting CMA-ES training on {env_config.env_name}")
    logger.info(
        f"Environment config: readout_num_actions={env_config.readout_num_actions}, "
        f"readout_dim={env_config.readout_dim}, optimizer_size={env_config.optimizer_size}"
    )

    # Initialize CMA-ES optimizer
    optimizer = CMA(
        mean=np.random.normal(loc=0.0, scale=0.1, size=env_config.optimizer_size),
        sigma=1.0,
        population_size=parallel_runs,
    )

    # Prepare and save base (frozen) model
    save_dir = os.path.join(os.getcwd(), "saved_models")
    fixed_model = ConvolutionalReservoir()
    model_state_path = save_base_model(fixed_model, save_dir)
    logger.info(f"Saved base model to {model_state_path}")

    # Track metrics
    gen_indices = []
    best_avg_scores = []
    mean_avg_scores = []
    recent_best = collections.deque(maxlen=50)  # (gen, best_avg, best_weights)

    # Track global best
    best_global_score = float("-inf")
    best_global_weights = None
    best_global_gen = None

    # Training loop
    pbar = tqdm.tqdm(range(generations), dynamic_ncols=True)
    for gen in pbar:
        # Ask for candidate solutions
        candidates = [optimizer.ask() for _ in range(parallel_runs)]

        # Evaluate candidates in parallel
        # Use map_async for better error handling and to detect hangs
        with mp.Pool(
            pool_size, initializer=_init_worker, initargs=(model_state_path, env_config)
        ) as pool:
            async_result = pool.map_async(worker_with_path, candidates, chunksize=1)
            # Wait for results with a reasonable timeout
            # 15 min per generation: 6 workers * 2 trials * ~750s max = 900s with buffer
            try:
                solutions = async_result.get(timeout=900)
            except mp.TimeoutError:
                logger.error(f"Generation {gen} timed out - likely hang detected")
                pool.terminate()
                pool.join()
                raise RuntimeError(f"Training stopped due to hang in generation {gen}")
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
        tqdm.tqdm.write(
            f"Generation {gen}: Best Avg Reward over 8 trials "
            f"(among {parallel_runs} workers): {best_avg:.3f} | Mean: {mean_avg:.3f}"
        )

        # Track metrics
        gen_indices.append(gen)
        best_avg_scores.append(best_avg)
        mean_avg_scores.append(mean_avg)
        recent_best.append((gen, best_avg, best_weights))

        # Save training statistics
        out_csv = os.path.join(os.getcwd(), "training_stats.csv")
        save_training_stats(gen_indices, best_avg_scores, mean_avg_scores, out_csv)

        # Save rolling best of last 50 generations
        best_recent_gen, best_recent_score, best_recent_weights = max(
            recent_best, key=lambda t: t[1]
        )
        save_checkpoint(
            generation=best_recent_gen,
            avg_reward=best_recent_score,
            readout_weights=best_recent_weights,
            model_state_path=model_state_path,
            output_path=os.path.join(save_dir, "best_last_50.pth"),
        )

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
    plot_output = os.path.join(os.getcwd(), "training_progress.png")
    try:
        plot_training_progress(
            gen_indices, best_avg_scores, mean_avg_scores, env_title, plot_output
        )
        logger.info(f"Saved training plot to {plot_output}")
    except Exception as e:
        logger.warning(f"Failed to create plot: {e}")

    logger.info("Training completed")


if __name__ == "__main__":
    main()
