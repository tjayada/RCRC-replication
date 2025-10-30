import gymnasium as gym
import numpy as np

# -------------------------------------------------
# 1. Base environment
env = gym.make("CarRacing-v3", render_mode="human")

# 2. Resize to 64×64
env = gym.wrappers.ResizeObservation(env, (64, 64))

# 3. Convert to float
env = gym.wrappers.DtypeObservation(env, np.float64)

# 4. Normalize between [0,1]
env = gym.wrappers.RescaleObservation(env, min_obs=0.0, max_obs=1.0)

# 5. Reshape (64, 64, 3) --> (1, 3, 64, 64)
env = gym.wrappers.ReshapeObservation(env, (1, 3, 64, 64))

# Test
obs, _ = env.reset()

max_frames = 1000
done = False
frame = 0

while (not done) and (frame < max_frames):
    # random action for testing
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    frame += 1

env.close()
