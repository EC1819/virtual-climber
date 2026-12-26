"""Load the frozen settings and networks, and build the two network climbers.

The final comparison and the replay both use this, so they show the same climber.
"""

import json
from dataclasses import dataclass
from typing import Callable

from compare_climbers import CLIMBING_CONFIG
from compare_rules import SEED_TO_KEEP
from features import OwnBody
from network import MoveNetwork, WasteNetwork, load_network
from network_climber import lowest_waste_chooser, network_chooser
from train_network import move_network_path
from train_waste_network import waste_network_path


class UnknownRoundError(Exception):
    """climbing.json has no level for this round of practice."""


@dataclass(frozen=True)
class NetworkClimbers:
    network: MoveNetwork
    waste_network: WasteNetwork
    height_rule: Callable  # a chooser: the highest move the network is sure about
    energy_rule: Callable  # a chooser: the one with the lowest predicted waste
    use_waste_network: bool  # the decision of step 5
    own_body: OwnBody  # what both climbers know about themselves
    round_number: int  # the round of practice; 0 is before any practice in rounds

    @property
    def chosen(self):
        return self.energy_rule if self.use_waste_network else self.height_rule


def load_climbing_settings():
    with open(CLIMBING_CONFIG, encoding="utf-8") as file:
        return json.load(file)


def network_paths(round_number=None):
    """The files of the first network and the energy network of a round.

    Without a number, it is the round in climbing.json.
    """
    if round_number is None:
        round_number = load_climbing_settings()["round"]
    return move_network_path(round_number), waste_network_path(
        SEED_TO_KEEP, round_number
    )


def waste_confidence_level(climbing):
    """The level of the round in these settings."""
    round_number = climbing["round"]
    levels = climbing["waste_confidence_levels"]
    # Without this check, round -1 would quietly get the last level of the list.
    if not 0 <= round_number < len(levels):
        raise UnknownRoundError(
            f"There is no round {round_number}. The last round in "
            f"{CLIMBING_CONFIG.name} is round {len(levels) - 1}."
        )
    return levels[round_number]


def build_climbers(network, waste_network, climbing, own_body):
    """climbing is a dictionary with the settings of climbing.json.

    Its round decides the confidence level, and must be the round of the networks.
    own_body is explained in features.py. Both climbers get the same one.
    """
    return NetworkClimbers(
        network=network,
        waste_network=waste_network,
        height_rule=network_chooser(network, climbing["confidence_level"], own_body),
        energy_rule=lowest_waste_chooser(
            network, waste_network, waste_confidence_level(climbing), own_body
        ),
        use_waste_network=climbing["use_waste_network"],
        own_body=own_body,
        round_number=climbing["round"],
    )


def load_climbers(measurements, settings, own_body, round_number=None):
    """Both climbers, for these settings of config.json.

    measurements are always my own, because the networks practiced with my lengths.
    own_body is about the climber that climbs now, who may have another height.
    Without a round_number, it is the round in climbing.json.
    """
    climbing = load_climbing_settings()
    if round_number is not None:
        climbing["round"] = round_number
    waste_confidence_level(climbing)  # an unknown round stops here, not at a file
    move_path, waste_path = network_paths(climbing["round"])
    network = load_network(move_path, measurements, settings)
    waste_network = load_network(waste_path, measurements, settings, WasteNetwork)
    return build_climbers(network, waste_network, climbing, own_body)
