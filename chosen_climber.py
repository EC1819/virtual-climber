"""Load the frozen settings and networks, and build the two network climbers.

The final comparison and the replay both use this, so they show the same climber.
"""

import json
from dataclasses import dataclass
from typing import Callable

from compare_climbers import CLIMBING_CONFIG, PROJECT_FOLDER
from compare_rules import SEED_TO_KEEP
from features import OwnBody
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
    own_body: OwnBody  # what both climbers know about themselves

    @property
    def chosen(self):
        return self.energy_rule if self.use_waste_network else self.height_rule


def load_climbing_settings():
    with open(CLIMBING_CONFIG, encoding="utf-8") as file:
        return json.load(file)


def build_climbers(network, waste_network, climbing, own_body):
    """climbing is a dictionary with the settings of climbing.json.

    own_body is explained in features.py. Both climbers get the same one.
    """
    return NetworkClimbers(
        network=network,
        waste_network=waste_network,
        height_rule=network_chooser(network, climbing["confidence_level"], own_body),
        energy_rule=lowest_waste_chooser(
            network, waste_network, climbing["waste_confidence_level"], own_body
        ),
        use_waste_network=climbing["use_waste_network"],
        own_body=own_body,
    )


def load_climbers(measurements, settings, own_body):
    """Both climbers, for these settings of config.json.

    measurements are always my own, because the networks practiced with my lengths.
    own_body is about the climber that climbs now, who may have another height.
    """
    network = load_network(MOVE_NETWORK_PATH, measurements, settings)
    waste_network = load_network(
        WASTE_NETWORK_PATH, measurements, settings, WasteNetwork
    )
    return build_climbers(network, waste_network, load_climbing_settings(), own_body)
