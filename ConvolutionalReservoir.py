import torch


class ConvolutionalReservoir(torch.nn.Module):
    def __init__(self):
        super(ConvolutionalReservoir, self).__init__()
        # Based on paper :
        # "3 convolution layers and 1 dense layer. The filter sizes
        # in the convolutional layers are 31, 14, and 6, and we set the
        # number of the filters to 32, 64, and 128. All strides are set to 2."
        self.conv1 = torch.nn.Conv2d(
            in_channels=3, out_channels=32, kernel_size=31, stride=2, padding=15
        )
        self.conv2 = torch.nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=14, stride=2, padding=6
        )
        self.conv3 = torch.nn.Conv2d(
            in_channels=64, out_channels=128, kernel_size=6, stride=2, padding=2
        )

        # Based on paper :
        # "The weights in convolution layers are sampled from Gaussian distributions N( 0; 0.06^2 )"
        with torch.no_grad():
            torch.nn.init.normal_(self.conv1.weight, mean=0.0, std=0.06)
            torch.nn.init.normal_(self.conv2.weight, mean=0.0, std=0.06)
            torch.nn.init.normal_(self.conv3.weight, mean=0.0, std=0.06)

        # Based on paper :
        # "We set Dconv and Desn to 512."
        self.flatten = torch.nn.Flatten()
        self.linear = torch.nn.Linear(in_features=8192, out_features=512)
        self.reservoir = torch.nn.Linear(in_features=512, out_features=512)

        # Based on paper :
        # "the both weights in the reservoir computing layer Win and W
        # are sampled from Gaussian distributions N( 0; 0.1^2 )"
        with torch.no_grad():
            torch.nn.init.normal_(self.linear.weight, mean=0.0, std=0.1)
            torch.nn.init.normal_(self.reservoir.weight, mean=0.0, std=0.1)

        # Based on paper :
        # "sparsity does not significantly affect accuracy, so we set it to 0.8"
        # "and we set spectral radius to 0.95"
        # "Leakage ratio is set to 0.8"
        # "activation functions are set to tanh"
        self.leak = 0.8
        self.spectral_radius = 0.95
        self.sparsity = 0.8
        self.activation = torch.nn.Tanh()

        # adjust self.reservoir according to parameters

        # Scale to desired spectral radius
        eigenvalues = torch.linalg.eigvals(self.reservoir.weight)
        current_spectral_radius = torch.max(torch.abs(eigenvalues))

        if current_spectral_radius > 0:
            self.reservoir.weight = self.reservoir.weight * (
                self.spectral_radius / current_spectral_radius
            )

        # Apply sparsity
        with torch.no_grad():
            mask = torch.rand_like(self.reservoir.weight) > self.sparsity
            self.reservoir.weight = self.reservoir.weight * mask

        # Formula for reservoir dynamics
        # X = (1-leak)*X + leak*f(np.dot(W_in, I) + np.dot(W, X))

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.flatten(x)
        x = self.linear(x)
        x = (1 - self.leak) * x + self.leak * self.activation(
            torch.dot(self.reservoir(x), x) + torch.dot(self.reservoir.weight, x)
        )

        return x
