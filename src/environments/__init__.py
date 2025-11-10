"""
Environment configurations and wrappers for RCRC replication.
"""

from .environment_config import (
    EnvironmentConfig,
    EnvironmentType,
    ModelType,
    get_config,
    get_readout_dim,
    VIZDOOM_CONFIG,
    CAR_RACING_CONFIG,
)
from .env_wrappers import make_env, make_car_racing_env, make_vizdoom_env
from .action_controller import ActionControllerCar, ActionControllerDoom

__all__ = [
    "EnvironmentConfig",
    "EnvironmentType",
    "ModelType",
    "get_config",
    "get_readout_dim",
    "VIZDOOM_CONFIG",
    "CAR_RACING_CONFIG",
    "make_env",
    "make_car_racing_env",
    "make_vizdoom_env",
    "ActionControllerCar",
    "ActionControllerDoom",
]
