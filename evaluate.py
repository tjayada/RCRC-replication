import argparse
import os
import torch
import numpy as np
import logging
import random

from ConvolutionalReservoir import ConvolutionalReservoir
from VisualModel import VisualModel
from DenseModel import DenseModel
from environment_config import get_config

# Global logger and log file handler
logger = logging.getLogger(__name__)
log_file_handler = None

# Random seed for reproducibility
RANDOM_SEED = 42


def setup_logging(log_file_path: str = None):
    """
    Set up logging to both console and file.
    """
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
    if log_file_path is not None:
        # Ensure directory exists
        log_dir = os.path.dirname(log_file_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        log_file_handler = logging.FileHandler(
            log_file_path, mode="w", encoding="utf-8"
        )
        log_file_handler.setLevel(logging.INFO)
        log_file_handler.setFormatter(formatter)
        logger.addHandler(log_file_handler)

    logger.setLevel(logging.INFO)

    if log_file_path is not None:
        logger.info(f"Logging initialized. Log file: {log_file_path}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    Check if model has a reset_state method (RCRC).
    """
    return hasattr(model, "reset_state") and callable(
        getattr(model, "reset_state", None)
    )


def load_checkpoint(checkpoint_path: str, model_dir: str = "saved_models"):
    """
    Load checkpoint from file.
    """
    if os.path.isabs(checkpoint_path):
        full_path = checkpoint_path
    else:
        full_path = os.path.join(model_dir, checkpoint_path)

    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Checkpoint not found: {full_path}")

    logger.info(f"Loading checkpoint from {full_path}")
    checkpoint = torch.load(full_path, map_location="cpu", weights_only=False)

    # Store checkpoint path for potential use in load_model
    checkpoint["_checkpoint_path"] = full_path

    avg_reward = checkpoint.get("avg_reward", None)
    avg_reward_str = f"{avg_reward:.3f}" if avg_reward is not None else "unknown"
    logger.info(
        f"Loaded checkpoint: Generation {checkpoint.get('generation', 'unknown')}, "
        f"Avg Reward: {avg_reward_str}"
    )

    return checkpoint


def load_model(checkpoint: dict, model_type: str, seed: int = None):
    """
    Load model from checkpoint.
    """
    # Load base model state
    base_model_path = checkpoint.get("model_state_path")
    if base_model_path is None:
        # Fallback: assume base model is in same directory as checkpoint
        # Try to infer directory from checkpoint path if available
        checkpoint_dir = os.path.dirname(
            checkpoint.get("_checkpoint_path", "saved_models")
        )
        base_model_path = os.path.join(checkpoint_dir, "base_model_state.pth")
    else:
        # If model_state_path is relative, try to resolve it relative to checkpoint directory
        if not os.path.isabs(base_model_path):
            checkpoint_dir = os.path.dirname(
                checkpoint.get("_checkpoint_path", "saved_models")
            )
            # Try relative to checkpoint directory first
            potential_path = os.path.join(checkpoint_dir, base_model_path)
            if os.path.exists(potential_path):
                base_model_path = potential_path
            # Otherwise, try as-is (might be relative to current working directory)

    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"Base model state not found: {base_model_path}")

    # Create model based on model type
    model = create_model(model_type, seed=seed, do_adjust=False)
    model.load_state_dict(torch.load(base_model_path, map_location="cpu"))
    model.eval()

    # Get readout weights from checkpoint
    readout_weights = checkpoint["readout_weights"]
    if isinstance(readout_weights, np.ndarray):
        readout_weights = torch.tensor(readout_weights, dtype=torch.float32)
    else:
        readout_weights = readout_weights.float()

    logger.info(
        f"Model loaded successfully (type: {model_type}). Readout weights shape: {readout_weights.shape}"
    )

    return model, readout_weights


def evaluate_episode(
    model,
    readout_weights,
    env_config,
    render_mode="rgb_array",
    max_frames=None,
    seed=None,
):
    # Use env_config.max_frames if max_frames not specified
    if max_frames is None:
        max_frames = env_config.max_frames
    # Create environment with specified render mode
    from env_wrappers import make_env

    env = make_env(env_type=env_config.env_type.value, render_mode=render_mode)

    # Create action controller
    take_action = env_config.create_action_controller()

    # Reshape weights: (readout_num_actions, readout_dim)
    w_out = readout_weights.reshape(
        env_config.readout_num_actions, env_config.readout_dim
    )

    # Reset environment and model
    reset_seed = seed  # Use the same seed for reset if provided
    obs, _ = env.reset(seed=reset_seed) if reset_seed is not None else env.reset()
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
    frame = 0

    with torch.no_grad():
        while (not done) and (frame < max_frames):
            # Forward pass
            model_output = model(obs)
            out = torch.matmul(model_output, w_out.T)
            action = take_action(out)

            # Convert to numpy if needed
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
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

    env.close()
    return episode_reward


def evaluate_model(
    checkpoint_path: str,
    env_type: str,
    model_type: str,
    mode: str = "rgb_array",
    episodes: int = 10,
    model_dir: str = "saved_models",
    seed: int = None,
):
    logger.info(f"Starting evaluation on {env_type} environment")
    logger.info(f"Model type: {model_type}")
    logger.info(f"Render mode: {mode}, Episodes: {episodes}")
    if seed is not None:
        logger.info(f"Using random seed: {seed} for reproducibility")
        set_seed(seed)

    # Load checkpoint and model
    checkpoint = load_checkpoint(checkpoint_path, model_dir)
    model, readout_weights = load_model(checkpoint, model_type=model_type, seed=seed)

    # Get environment configuration with model-specific readout dimension
    env_config = get_config(env_type, model_type=model_type)

    # Validate readout weights shape
    expected_size = env_config.readout_num_actions * env_config.readout_dim
    if readout_weights.numel() != expected_size:
        raise ValueError(
            f"Readout weights size mismatch: expected {expected_size} "
            f"(readout_num_actions={env_config.readout_num_actions} * "
            f"readout_dim={env_config.readout_dim}), got {readout_weights.numel()}"
        )

    # Run episodes
    rewards = []
    logger.info(f"Running {episodes} episode(s)...")

    for episode in range(episodes):
        try:
            # Use seed + episode number for deterministic but varied evaluation
            # This ensures reproducibility while testing on different episodes
            episode_seed = seed + episode if seed is not None else None
            reward = evaluate_episode(
                model,
                readout_weights,
                env_config,
                mode,
                max_frames=env_config.max_frames,
                seed=episode_seed,
            )
            rewards.append(reward)
            logger.info(f"Episode {episode + 1}/{episodes}: Reward = {reward:.3f}")
        except Exception as e:
            logger.error(f"Episode {episode + 1} failed: {e}", exc_info=True)
            rewards.append(0.0)

    # Print statistics
    if rewards:
        rewards_array = np.array(rewards)
        logger.info("=" * 50)
        logger.info("Evaluation Results:")
        logger.info(f"  Episodes: {len(rewards)}")
        logger.info(f"  Mean Reward: {np.mean(rewards_array):.3f}")
        logger.info(f"  Std Reward: {np.std(rewards_array):.3f}")
        logger.info(f"  Min Reward: {np.min(rewards_array):.3f}")
        logger.info(f"  Max Reward: {np.max(rewards_array):.3f}")
        logger.info(f"  Median Reward: {np.median(rewards_array):.3f}")
        logger.info("=" * 50)


def main():
    """Main entry point for evaluation script."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
                Examples:
                python evaluate.py --model_type RCRC --env_type vizdoom
                python evaluate.py --model_type VisualModel --env_type car_racing --checkpoint best_overall.pth
                python evaluate.py --model_type DenseModel --env_type vizdoom --model_dir ./saved_models
             """,
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="RCRC",
        choices=["RCRC", "VisualModel", "DenseModel"],
        help="Model type to evaluate (default: RCRC)",
    )
    parser.add_argument(
        "--env_type",
        type=str,
        choices=["vizdoom", "car_racing"],
        default="car_racing",
        help="Environment type (default: car_racing)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint file name (default: best_overall.pth). Can be a filename or full path. If filename, will look in --model_dir",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="saved_models",
        help="Directory containing saved models (default: saved_models). Used if --checkpoint is a filename",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["rgb_array", "human"],
        default="rgb_array",
        help="Render mode: rgb_array (batch testing) or human (visualization) (default: rgb_array)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to evaluate (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Random seed for evaluation (for reproducibility, default: {RANDOM_SEED} if not specified)",
    )

    args = parser.parse_args()

    # Determine checkpoint path
    if args.checkpoint is None:
        checkpoint_path = "best_overall.pth"
    else:
        checkpoint_path = args.checkpoint

    # Ensure model_dir is absolute for consistent log file location
    model_dir = args.model_dir
    if not os.path.isabs(model_dir):
        model_dir = os.path.abspath(model_dir)

    # Set up logging to file in model directory
    log_file_path = os.path.join(model_dir, "evaluation.log")
    setup_logging(log_file_path)

    # Use default seed if not provided
    seed = args.seed if args.seed is not None else RANDOM_SEED

    try:
        evaluate_model(
            checkpoint_path=checkpoint_path,
            env_type=args.env_type,
            model_type=args.model_type,
            mode=args.mode,
            episodes=args.episodes,
            model_dir=args.model_dir,  # Still pass original model_dir for checkpoint resolution
            seed=seed,
        )
    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
