import torch


class ActionControllerCar(torch.nn.Module):
    """
    Action controller for CarRacing environment.
    Takes a vector of model outputs and maps it to a vector of 3 actions.
    """

    def __init__(self, activation=torch.tanh):
        super(ActionControllerCar, self).__init__()

        self.activation = activation

    def __call__(self, x):
        # Handle shape (1, 1) -> extract scalar
        x = x[0]
        x = torch.tanh(x)
        a_1 = x[0]
        a_2 = (x[1] + 1) / 2
        a_3 = torch.clip(x[2], 0, 1)

        return torch.tensor([a_1, a_2, a_3], dtype=torch.float32)


class ActionControllerDoom(torch.nn.Module):
    """
    Action controller for VizDoom environment.
    Takes a scalar of model output and maps it to a single binary action.
    """

    def __init__(self):
        super(ActionControllerDoom, self).__init__()

    def __call__(self, x):
        # Handle shape (1, 1) -> extract scalar
        x_flat = x.flatten()
        action_logit = float(x_flat[0].detach().item())

        # Map scalar to discrete action
        # For binary actions: negative -> left (2), positive -> right (1)
        action = 2 if action_logit <= 0 else 1

        return int(action)
