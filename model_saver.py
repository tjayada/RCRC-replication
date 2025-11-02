import os
import numpy as np
import torch
import pandas as pd


def save_base_model(model, save_dir: str) -> str:
    try:
        os.makedirs(save_dir, exist_ok=True)
    except OSError as e:
        raise OSError(f"Failed to create save directory '{save_dir}': {e}")

    model_state_path = os.path.join(save_dir, "base_model_state.pth")
    try:
        torch.save(model.state_dict(), model_state_path)
    except Exception as e:
        raise RuntimeError(f"Failed to save model state to '{model_state_path}': {e}")

    return model_state_path


def save_training_stats(
    gen_indices, best_avg_scores, mean_avg_scores, output_path: str
):
    if len(gen_indices) != len(best_avg_scores) or len(gen_indices) != len(
        mean_avg_scores
    ):
        raise ValueError(
            f"Length mismatch: gen_indices={len(gen_indices)}, "
            f"best_avg_scores={len(best_avg_scores)}, "
            f"mean_avg_scores={len(mean_avg_scores)}"
        )

    try:
        df = pd.DataFrame(
            {
                "Generation": gen_indices,
                "BestAvgReward": best_avg_scores,
                "MeanAvgReward": mean_avg_scores,
            }
        )
        df.to_csv(output_path, index=False)
    except Exception as e:
        raise OSError(f"Failed to save training stats to '{output_path}': {e}")


def save_checkpoint(
    generation: int,
    avg_reward: float,
    readout_weights: np.ndarray,
    model_state_path: str,
    output_path: str,
):
    checkpoint = {
        "generation": generation,
        "avg_reward": float(avg_reward),
        "readout_weights": np.asarray(readout_weights, dtype=np.float32),
        "model_state_path": model_state_path,
    }

    try:
        torch.save(checkpoint, output_path)
    except Exception as e:
        raise OSError(f"Failed to save checkpoint to '{output_path}': {e}")
