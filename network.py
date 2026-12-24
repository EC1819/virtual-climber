"""The neural network that predicts whether a move will work."""

import torch
from torch import nn

from features import FEATURE_COUNT

HIDDEN_SIZE = 64


class OutOfDateError(Exception):
    """Data or a network was made for another body or other settings."""


class MoveNetwork(nn.Module):
    """Two hidden layers. Takes 22 numbers per move and gives one score.

    A score above 0 means "works" and below 0 means "falls". The further from 0,
    the surer the network is. chance_works turns scores into chances.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_COUNT, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, 1),
        )

    def forward(self, features):
        # The last layer gives a table with one column. squeeze makes it a list.
        return self.layers(features).squeeze(1)


class LogisticRegression(nn.Module):
    """A baseline: one layer, so it can only add up the 22 numbers with weights."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(FEATURE_COUNT, 1)

    def forward(self, features):
        return self.layer(features).squeeze(1)


def chance_works(network, features):
    """The chance (0 to 1) that each move works, according to the network."""
    with torch.no_grad():  # we are only asking, not learning
        return torch.sigmoid(network(features))


def check_up_to_date(name, saved, current):
    """Stop if something was made with other measurements or settings."""
    if saved != current:
        raise OutOfDateError(
            f"{name} was made with other measurements or settings. Make it again."
        )


def save_network(path, network, measurements, config):
    """Save the weights, and what the network was trained for.

    config is a dictionary with the settings of config.json.
    """
    torch.save(
        {
            "weights": network.state_dict(),
            "measurements": measurements,
            "config": config,
        },
        path,
    )


def load_network(path, measurements, config):
    """Load a saved MoveNetwork. It must be for this body and these settings."""
    # weights_only means the file can hold numbers and text, but no code to run.
    saved = torch.load(path, weights_only=True)
    check_up_to_date(
        "The network", (saved["measurements"], saved["config"]), (measurements, config)
    )
    network = MoveNetwork()
    network.load_state_dict(saved["weights"])
    return network
