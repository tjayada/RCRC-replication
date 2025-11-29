import gymnasium as gym
import numpy as np
import cv2


class VizDoomObservationWrapper(gym.ObservationWrapper):
    """
    Observation wrapper for VizDoom environment, since it returns a dictionary with a "screen" key.
    Resizes the screen observation to the target shape and converts it to a float32 tensor.
    """

    def __init__(self, env, target_shape=(64, 64)):
        super().__init__(env)
        self.target_shape = target_shape
        # Reverse for cv2.resize (width, height)
        self.image_shape_reverse = target_shape[::-1]

        # Extract the screen observation space
        screen_space = env.observation_space["screen"]
        num_channels = screen_space.shape[-1] if len(screen_space.shape) == 3 else 3

        # Create new observation space: (1, 3, H, W) with float32 in [0, 1]
        new_shape = (1, num_channels, target_shape[0], target_shape[1])
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=new_shape, dtype=np.float32
        )

    def observation(self, observation):
        # Extract screen from dict
        screen = observation["screen"]

        # Resize image using cv2
        screen = cv2.resize(
            screen, self.image_shape_reverse, interpolation=cv2.INTER_AREA
        )

        # Convert to float32 and normalize to [0, 1]
        screen = screen.astype(np.float32)
        screen = screen / 255.0

        # Reshape from (H, W, C) to (1, C, H, W)
        screen = np.transpose(screen, (2, 0, 1))  # (H, W, C) -> (C, H, W)
        screen = np.expand_dims(screen, axis=0)  # (C, H, W) -> (1, C, H, W)

        return screen


def make_car_racing_env(render_mode="rgb_array"):
    """
    Make a CarRacing environment.
    Resizes the observation to 64x64, converts to float32, and normalizes to [0, 1].
    """
    import gymnasium as gym
    from gymnasium.wrappers import (
        ResizeObservation,
        RescaleObservation,
        ReshapeObservation,
        DtypeObservation,
    )

    env = gym.make("CarRacing-v3", render_mode=render_mode)
    # Resize to 64×64
    env = ResizeObservation(env, (64, 64))
    # Convert to float
    env = DtypeObservation(env, np.float64)
    # Normalize between [0,1]
    env = RescaleObservation(env, min_obs=0.0, max_obs=1.0)
    # Reshape (64, 64, 3) --> (1, 3, 64, 64)
    env = ReshapeObservation(env, (1, 3, 64, 64))

    return env


def make_vizdoom_env(render_mode="rgb_array"):
    """
    Make a VizDoom environment.
    Resizes the observation to 64x64, converts to float32, and normalizes to [0, 1].
    """
    import gymnasium as gym
    import warnings
    import vizdoom.gymnasium_wrapper  # noqa: F401

    env_name = "VizdoomTakeCover-v0"

    # Suppress screen format warnings from VizDoom
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*screen format.*")
        env = gym.make(env_name, render_mode=render_mode)

    env = VizDoomObservationWrapper(env, target_shape=(64, 64))

    return env


def make_env(env_type="vizdoom", render_mode="rgb_array"):
    if env_type == "car_racing":
        return make_car_racing_env(render_mode=render_mode)
    elif env_type == "vizdoom":
        return make_vizdoom_env(render_mode=render_mode)
    else:
        raise ValueError(
            f"Unknown environment type: {env_type}. Use 'car_racing' or 'vizdoom'"
        )
