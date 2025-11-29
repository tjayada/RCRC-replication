import torch
import torch.nn as nn
import random
import numpy as np


class ConvolutionalReservoir(nn.Module):
    """
    Convolutional reservoir model.
    Uses a convolutional neural network to extract features from the observation,
    and a reservoir to process the features.
    """

    def __init__(
        self, do_adjust: bool = True, seed: int = None, include_bias: bool = True
    ):
        super(ConvolutionalReservoir, self).__init__()

        # Save current random state (will restore later if seed was provided)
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

        # Reservoir: Win (513 -> 512 for [X_conv; 1]) and W (512 -> 512), fixed from N(0, 0.1^2)
        self.win = nn.Linear(513, 512, bias=False)  # D_conv + 1 = 513
        self.w_res = nn.Linear(512, 512, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.win.weight, mean=0.0, std=0.1)
            nn.init.normal_(self.w_res.weight, mean=0.0, std=0.1)

        # Reservoir hyperparameters
        self.leak = 0.8
        self.spectral_radius = 0.95
        self.sparsity = 0.8
        self.activation = nn.Tanh()

        # Whether to append bias term to the output feature vector
        self.include_bias = include_bias

        # Adjust W: apply sparsity first, then scale to spectral radius
        if do_adjust:
            with torch.no_grad():
                # Sparsity: 80% zeros (keep 20% non-zero)
                mask = torch.rand_like(self.w_res.weight) < (1 - self.sparsity)
                self.w_res.weight.data *= mask.float()

                # Spectral radius scaling after sparsification
                eigenvalues = torch.linalg.eigvals(self.w_res.weight)
                current_spectral_radius = torch.max(torch.abs(eigenvalues))
                if current_spectral_radius > 0:
                    self.w_res.weight.data *= (
                        self.spectral_radius / current_spectral_radius
                    )

        # Restore random state if seed was provided
        if seed is not None:
            torch.set_rng_state(torch_state)
            np.random.set_state(np_state)
            random.setstate(random_state)

            # Set seeds
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        # Stateful reservoir state
        self.esn_t = None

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

        # Augment with bias for Win
        ones = torch.ones(x.size(0), 1, device=x.device)
        x_conv_aug = torch.cat((x_conv, ones), dim=1)  # (B, 513)

        # Initialize reservoir if needed
        if self.esn_t is None:
            self.esn_t = torch.zeros_like(x_conv)  # (B, 512)

        # Reservoir dynamics
        # X = (1-leak)*X + leak*f(np.dot(W_in, I) + np.dot(W, X))
        pre_act = self.win(x_conv_aug) + self.w_res(self.esn_t)  # (B, 512)
        x_tilde_esn = self.activation(pre_act)
        x_esn_new = (1 - self.leak) * self.esn_t + self.leak * x_tilde_esn

        # Update state
        self.esn_t = x_esn_new

        # Output features: [X_conv, X_esn] optionally with bias appended
        if self.include_bias:
            bias = torch.ones(x.size(0), 1, device=x.device)
            return torch.cat((x_conv, x_esn_new, bias), dim=1)
        else:
            return torch.cat((x_conv, x_esn_new), dim=1)

    def reset_state(self):
        self.esn_t = None
