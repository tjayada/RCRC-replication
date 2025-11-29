import torch
import torch.nn as nn
import random
import numpy as np


class DenseModel(nn.Module):
    """
    Dense model.
    Uses a dense neural network to extract features from the observation.
    """

    def __init__(self, seed: int = None):
        super(DenseModel, self).__init__()

        # Save current random state
        torch_state = None
        np_state = None
        random_state = None

        # Set seed for weight initialization if provided
        if seed is not None:
            # Save current random state
            torch_state = torch.get_rng_state()
            np_state = np.random.get_state()
            random_state = random.getstate()

            # Set seeds
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        # Flatten layer
        self.flatten = nn.Flatten()

        # Dense layer to get X_conv (64 * 64 * 3 -> 512, fixed random from N(0, 0.06^2))
        self.dense = nn.Linear(64 * 64 * 3, 512)
        with torch.no_grad():
            nn.init.normal_(self.dense.weight, mean=0.0, std=0.06)

        # always use tanh in model
        self.activation = nn.Tanh()

        # Restore random state if seed was provided
        if seed is not None:
            torch.set_rng_state(torch_state)
            np.random.set_state(np_state)
            random.setstate(random_state)

            # Set seeds
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

    def forward(self, x):
        # x: (B, 3, 64, 64)
        x = self.flatten(x)
        x = self.dense(x)
        x = self.activation(x)

        return x
