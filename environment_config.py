from enum import Enum
from dataclasses import dataclass

from env_wrappers import make_env
from ActionController import ActionControllerCar, ActionControllerDoom


class EnvironmentType(Enum):
    VIZDOOM = "vizdoom"
    CAR_RACING = "car_racing"


@dataclass
class EnvironmentConfig:
    env_type: EnvironmentType
    # env_name: str
    readout_num_actions: int  # Number of outputs from readout layer
    discrete_action_space_size: int  # Number of discrete actions (for VizDoom)
    max_frames: int  # Maximum number of frames per episode
    parallel_runs: int  # Number of parallel runs for CMA-ES (population size)
    readout_dim: int = 512 + 512 + 1  # D_conv + D_esn + bias = 1025

    def make_env(self):

        if self.env_type == EnvironmentType.VIZDOOM:
            return make_env(env_type="vizdoom")
        elif self.env_type == EnvironmentType.CAR_RACING:
            return make_env(env_type="car_racing")
        else:
            raise ValueError(f"Unknown environment type: {self.env_type}")

    def create_action_controller(self):
        """Create the appropriate action controller for this environment."""
        if self.env_type == EnvironmentType.VIZDOOM:
            return ActionControllerDoom()
        elif self.env_type == EnvironmentType.CAR_RACING:
            return ActionControllerCar()
        else:
            raise ValueError(f"Unknown environment type: {self.env_type}")

    @property
    def optimizer_size(self) -> int:
        """Calculate the size of the CMA-ES optimizer (readout_num_actions * readout_dim)."""
        return self.readout_num_actions * self.readout_dim


# Predefined environment configurations
VIZDOOM_CONFIG = EnvironmentConfig(
    env_type=EnvironmentType.VIZDOOM,
    readout_num_actions=1,  # Readout outputs a single scalar
    discrete_action_space_size=2,  # MOVE_LEFT and MOVE_RIGHT
    max_frames=2100,  # Maximum frames per episode for VizDoom
    parallel_runs=32,  # Number of parallel runs for CMA-ES (population size)
)

CAR_RACING_CONFIG = EnvironmentConfig(
    env_type=EnvironmentType.CAR_RACING,
    readout_num_actions=3,  # Steering, gas, brake
    discrete_action_space_size=3,  # Not used for continuous actions
    max_frames=1000,  # Maximum frames per episode for Car Racing
    parallel_runs=16,  # Number of parallel runs for CMA-ES (population size)
)


def get_config(env_type: str) -> EnvironmentConfig:
    env_type_lower = env_type.lower()
    if env_type_lower in ("vizdoom", "doom"):
        return VIZDOOM_CONFIG
    elif env_type_lower in ("car_racing", "carracing", "car"):
        return CAR_RACING_CONFIG
    else:
        raise ValueError(
            f"Unknown environment type: {env_type}. "
            f"Supported types: 'vizdoom', 'car_racing'"
        )
