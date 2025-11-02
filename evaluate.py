import argparse
import os
import torch
import numpy as np
import logging

from ConvolutionalReservoir import ConvolutionalReservoir
from environment_config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_checkpoint(checkpoint_path: str, model_dir: str = "saved_models"):
    if os.path.isabs(checkpoint_path):
        full_path = checkpoint_path
    else:
        full_path = os.path.join(model_dir, checkpoint_path)

    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Checkpoint not found: {full_path}")

    logger.info(f"Loading checkpoint from {full_path}")
    checkpoint = torch.load(full_path, map_location="cpu", weights_only=False)

    logger.info(
        f"Loaded checkpoint: Generation {checkpoint.get('generation', 'unknown')}, "
        f"Avg Reward: {checkpoint.get('avg_reward', 'unknown'):.3f}"
    )

    return checkpoint


def load_model(checkpoint: dict):
    # Load base model state
    base_model_path = checkpoint.get("model_state_path")
    if base_model_path is None:
        # Fallback: assume base model is in same directory
        base_model_path = os.path.join("saved_models", "base_model_state.pth")

    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"Base model state not found: {base_model_path}")

    # Create and load model
    model = ConvolutionalReservoir(do_adjust=False)
    model.load_state_dict(torch.load(base_model_path, map_location="cpu"))
    model.eval()

    # Get readout weights from checkpoint
    readout_weights = checkpoint["readout_weights"]
    if isinstance(readout_weights, np.ndarray):
        readout_weights = torch.tensor(readout_weights, dtype=torch.float32)
    else:
        readout_weights = readout_weights.float()

    logger.info(
        f"Model loaded successfully. Readout weights shape: {readout_weights.shape}"
    )

    return model, readout_weights


def evaluate_episode(
    model, readout_weights, env_config, render_mode="rgb_array", max_frames=1000
):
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
    obs, _ = env.reset()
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
    mode: str = "rgb_array",
    episodes: int = 10,
    model_dir: str = "saved_models",
):
    logger.info(f"Starting evaluation on {env_type} environment")
    logger.info(f"Render mode: {mode}, Episodes: {episodes}")

    # Load checkpoint and model
    checkpoint = load_checkpoint(checkpoint_path, model_dir)
    model, readout_weights = load_model(checkpoint)

    # Get environment configuration
    env_config = get_config(env_type)

    # Run episodes
    rewards = []
    logger.info(f"Running {episodes} episode(s)...")

    for episode in range(episodes):
        try:
            reward = evaluate_episode(model, readout_weights, env_config, mode)
            rewards.append(reward)
            logger.info(f"Episode {episode + 1}/{episodes}: Reward = {reward:.3f}")
        except Exception as e:
            logger.error(f"Episode {episode + 1} failed: {e}", exc_info=True)
            rewards.append(0.0)

    # Print statistics
    if rewards:
        rewards_array = np.array(rewards)
        logger.info("\n" + "=" * 50)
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
        description="Evaluate trained Convolutional Reservoir Computing models"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_overall.pth",
        help="Checkpoint file name (default: best_overall.pth). Options: best_overall.pth, best_last_50.pth, or custom path",
    )
    parser.add_argument(
        "--env_type",
        type=str,
        choices=["vizdoom", "car_racing"],
        default="car_racing",
        help="Environment type (default: car_racing)",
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
        "--model_dir",
        type=str,
        default="saved_models",
        help="Directory containing saved models (default: saved_models)",
    )

    args = parser.parse_args()

    try:
        evaluate_model(
            checkpoint_path=args.model,
            env_type=args.env_type,
            mode=args.mode,
            episodes=args.episodes,
            model_dir=args.model_dir,
        )
    except KeyboardInterrupt:
        logger.warning("Evaluation interrupted by user")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
