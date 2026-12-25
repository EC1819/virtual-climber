"""The neural networks: does a move work, and how much energy does it waste?"""

import torch
from torch import nn

from body import lengths_only
from features import FEATURE_COUNT, WASTE_FEATURE_COUNT

HIDDEN_SIZE = 64
WASTE_SCALE = 10  # the waste network predicts wasted energy divided by this


class OutOfDateError(Exception):
    """Data or a network was made for another body or other settings."""


class MoveNetwork(nn.Module):
    """Two hidden layers. Takes 23 numbers per move and gives one score.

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
    """A baseline: one layer, so it can only add up the 23 numbers with weights."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(FEATURE_COUNT, 1)

    def forward(self, features):
        return self.layer(features).squeeze(1)


class WasteNetwork(nn.Module):
    """Two hidden layers. Takes 28 numbers per move and predicts wasted energy.

    The answer is divided by WASTE_SCALE, because networks learn most easily when
    their answers are around 1. predict_waste turns it back into energy.
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(WASTE_FEATURE_COUNT, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, 1),
        )

    def forward(self, features):
        return self.layers(features).squeeze(1)


def chance_works(network, features):
    """The chance (0 to 1) that each move works, according to the network."""
    with torch.no_grad():  # we are only asking, not learning
        return torch.sigmoid(network(features))


def predict_waste(network, features):
    """The energy each move wastes, according to a WasteNetwork."""
    with torch.no_grad():
        return network(features) * WASTE_SCALE


def check_up_to_date(name, saved, current):
    """Stop if something was made with other measurements or settings."""
    if saved != current:
        raise OutOfDateError(
            f"{name} was made with other measurements or settings. Make it again."
        )


def save_network(path, network, measurements, config):
    """Save the weights, and what the network was trained for.

    config is a dictionary with the settings of config.json. My own weight and hand
    strength are left out: the network practiced with many others.
    """
    torch.save(
        {
            "weights": network.state_dict(),
            "measurements": lengths_only(measurements),
            "config": config,
        },
        path,
    )


def load_network(path, measurements, config, kind=MoveNetwork):
    """Load a saved network. It must be for these body lengths and settings.

    kind is the class of the network that was saved.
    """
    # weights_only means the file can hold numbers and text, but no code to run.
    saved = torch.load(path, weights_only=True)
    check_up_to_date(
        "The network",
        (saved["measurements"], saved["config"]),
        (lengths_only(measurements), config),
    )
    network = kind()
    network.load_state_dict(saved["weights"])
    return network
