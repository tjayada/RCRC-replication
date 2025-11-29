import torch
import torch.nn as nn
import random
import numpy as np


class VisualModel(nn.Module):
    """
    Visual model.
    Uses a convolutional neural network to extract features from the observation.
    """

    def __init__(self, seed: int = None):
        super(VisualModel, self).__init__()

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

        # CNN layers (fixed random weights from N(0, 0.06^2))
        self.conv1 = nn.Conv2d(3, 32, kernel_size=31, stride=2, padding=15)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=14, stride=2, padding=6)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=6, stride=2, padding=2)
        with torch.no_grad():
            nn.init.normal_(self.conv1.weight, mean=0.0, std=0.06)
            nn.init.normal_(self.conv2.weight, mean=0.0, std=0.06)
            nn.init.normal_(self.conv3.weight, mean=0.0, std=0.06)

        # Dense layer to get X_conv (8192 -> 512, fixed random from N(0, 0.06^2))
        self.visual_dense = nn.Linear(8192, 512)
        with torch.no_grad():
            nn.init.normal_(self.visual_dense.weight, mean=0.0, std=0.06)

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
        x = self.conv1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.activation(x)
        x = self.conv3(x)
        x = self.activation(x)
        x = x.view(x.size(0), -1)  # (B, 8192)

        # X_conv(t)
        x_conv = self.visual_dense(x)  # (B, 512)
        x_conv = self.activation(x_conv)

        return x_conv
