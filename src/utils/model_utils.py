import random
import numpy as np
import torch
from typing import Union

from ..models.convolutional_reservoir import ConvolutionalReservoir
from ..models.visual_model import VisualModel
from ..models.dense_model import DenseModel


def set_seed(seed: int):
    """
    Set random seed for reproducibility across all random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_model(model_type: str, seed: int, do_adjust: bool = True):
    """
    Function to create the appropriate model based on model type.
    """
    model_type_upper = model_type.upper()
    if model_type_upper == "RCRC":
        return ConvolutionalReservoir(do_adjust=do_adjust, seed=seed)
    elif model_type_upper in ("VISUALMODEL", "VISUAL_MODEL"):
        return VisualModel(do_adjust=do_adjust, seed=seed)
    elif model_type_upper in ("DENSEMODEL", "DENSE_MODEL"):
        return DenseModel(seed=seed)
    else:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: 'RCRC', 'VisualModel', 'DenseModel'"
        )


def has_reset_state(model):
    """
    Check if model has a reset_state method (used for reservoir models like RCRC).
    """
    return hasattr(model, "reset_state") and callable(
        getattr(model, "reset_state", None)
    )


def process_observation(obs: Union[torch.Tensor, np.ndarray, dict]) -> torch.Tensor:
    """
    Convert observation to torch tensor with proper format.
    Handles dict observations (e.g., from VizDoom) and various input types.
    """
    # Extract screen from dict if needed (e.g., VizDoom)
    if isinstance(obs, dict):
        obs = obs.get("screen", obs)

    # Convert to torch tensor if needed
    if not isinstance(obs, torch.Tensor):
        obs = torch.tensor(obs, dtype=torch.float32)
    else:
        obs = obs.float()

    return obs


def convert_action_to_numpy(
    action: Union[torch.Tensor, np.ndarray, int, float],
) -> Union[np.ndarray, int, float]:
    """
    Convert action from torch tensor to numpy array if needed.
    Preserves other types (numpy arrays, ints, floats) as-is.
    """
    if isinstance(action, torch.Tensor):
        return action.detach().cpu().numpy()
    return action
