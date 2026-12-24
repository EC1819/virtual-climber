"""Load a climbing wall from a JSON file. Distances are in cm, y = 0 is the floor."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Wall:
    width: float
    height: float
    holds: dict  # hold id -> (x, y)
    start: dict  # limb name -> hold id
    finish: dict  # limb name -> hold id


def load_wall(path):
    with open(path, encoding="utf-8") as file:
        return build_wall(json.load(file))


def build_wall(data):
    """Make a wall from the contents of a wall file or a saved run."""
    # JSON only allows text as keys, so turn the hold ids back into numbers.
    holds = {int(hold_id): (x, y) for hold_id, (x, y) in data["holds"].items()}

    return Wall(
        width=data["width"],
        height=data["height"],
        holds=holds,
        start=data["start"],
        finish=data["finish"],
    )
