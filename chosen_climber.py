"""Load the frozen settings and networks, and build the two network climbers.

The final comparison and the replay both use this, so they show the same climber.
"""

import json
from dataclasses import dataclass
from typing import Callable

from compare_climbers import CLIMBING_CONFIG, PROJECT_FOLDER
from compare_rules import SEED_TO_KEEP
from network import MoveNetwork, WasteNetwork, load_network
from network_climber import lowest_waste_chooser, network_chooser
from train_waste_network import waste_network_path

MOVE_NETWORK_PATH = PROJECT_FOLDER / "models" / "move_network.pt"
WASTE_NETWORK_PATH = waste_network_path(SEED_TO_KEEP)


@dataclass(frozen=True)
class NetworkClimbers:
    network: MoveNetwork
    waste_network: WasteNetwork
    height_rule: Callable  # a chooser: the highest move the network is sure about
    energy_rule: Callable  # a chooser: the one with the lowest predicted waste
    use_waste_network: bool  # the decision of step 5

    @property
    def chosen(self):
        return self.energy_rule if self.use_waste_network else self.height_rule


def load_climbing_settings():
    with open(CLIMBING_CONFIG, encoding="utf-8") as file:
        return json.load(file)


def build_climbers(network, waste_network, climbing, scale=1.0):
    """climbing is a dictionary with the settings of climbing.json.

    scale is explained in features.py. Both climbers get the same one.
    """
    return NetworkClimbers(
        network=network,
        waste_network=waste_network,
        height_rule=network_chooser(network, climbing["confidence_level"], scale),
        energy_rule=lowest_waste_chooser(
            network, waste_network, climbing["waste_confidence_level"], scale
        ),
        use_waste_network=climbing["use_waste_network"],
    )


def load_climbers(measurements, settings, height=None):
    """Both climbers, for these settings of config.json.

    measurements are always the ones the networks were trained with. For a climber
    of another height, give that height too, and distances are scaled to fit.
    """
    network = load_network(MOVE_NETWORK_PATH, measurements, settings)
    waste_network = load_network(
        WASTE_NETWORK_PATH, measurements, settings, WasteNetwork
    )
    scale = 1.0 if height is None else measurements["height"] / height
    return build_climbers(network, waste_network, load_climbing_settings(), scale)
