"""Choose the confidence level, and compare the climber with simple baselines.

Only uses the validation walls that can be climbed. One attempt per wall.
"""

import json
import random
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from attempt import FINISHED
from body import build_body, load_climber_measurements
from features import describe_body
from network import OutOfDateError, check_up_to_date, load_network
from network_climber import (
    NO_NEW_MOVES,
    choose_highest,
    climb,
    network_chooser,
    peeking_chooser,
    random_chooser,
)
from random_wall import make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH, load_config

PROJECT_FOLDER = Path(__file__).parent
CONFIDENCE_LEVELS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99)
CLIMBING_CONFIG = PROJECT_FOLDER / "climbing.json"

HEADER = f"{'':34}{'finished':>9}{'fell':>6}{'no energy':>11}{'no new moves':>14}"


def climbable_walls(measurements, settings):
    """The validation walls that the solver could climb, by seed."""
    path = PROJECT_FOLDER / "results" / "random_walls.json"
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    check_up_to_date(
        "random_walls.json",
        (data["measurements"], data["config"]),
        (measurements, settings),
    )
    seeds = [answer["seed"] for answer in data["validation"] if answer["climbable"]]
    return {seed: make_random_wall(seed) for seed in seeds}


def count_endings(attempts):
    """How many attempts finished, fell, ran out of energy, and got stuck."""
    endings = Counter(attempt.ending for attempt in attempts)
    return {
        "finished": endings[FINISHED],
        "fell": endings[REACH] + endings[BALANCE] + endings[STRENGTH],
        "no energy": endings[ENERGY],
        "no new moves": endings[NO_NEW_MOVES],
    }


def print_row(name, counts):
    print(
        f"{name:34}{counts['finished']:9}{counts['fell']:6}"
        f"{counts['no energy']:11}{counts['no new moves']:14}"
    )


def best_level(counts_by_level):
    """The level with the most finishes. If equal, the one with fewer falls."""
    return max(
        counts_by_level,
        key=lambda level: (
            counts_by_level[level]["finished"],
            -counts_by_level[level]["fell"],
        ),
    )


def main():
    torch.set_num_threads(1)
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    settings = asdict(config)
    try:
        walls = climbable_walls(measurements, settings)
        network = load_network(
            PROJECT_FOLDER / "models" / "move_network.pt", measurements, settings
        )
    except FileNotFoundError as error:
        sys.exit(
            f"{error.filename} is missing. Run solve_walls.py, practice_data.py "
            "and train_network.py first."
        )
    except OutOfDateError as error:
        sys.exit(str(error))

    own_body = describe_body(body, measurements["height"])
    print(f"\n{len(walls)} climbable validation walls, one attempt each")
    print(f"\n{HEADER}")
    counts_by_level = {}
    for level in CONFIDENCE_LEVELS:
        choose = network_chooser(network, level, own_body)
        counts = count_endings(
            climb(wall, body, config, choose) for wall in walls.values()
        )
        counts_by_level[level] = counts
        print_row(f"network, confidence level {level}", counts)

    level = best_level(counts_by_level)
    with open(CLIMBING_CONFIG, "w", encoding="utf-8") as file:
        json.dump({"confidence_level": level}, file, indent=2)
        file.write("\n")
    print(f"\nBest confidence level: {level}, saved in {CLIMBING_CONFIG.name}")

    baselines = {
        "random moves": lambda seed, wall: random_chooser(random.Random(seed)),
        "highest move, no network": lambda seed, wall: choose_highest,
        "highest SAFE move (peeks at rules)": lambda seed, wall: peeking_chooser(
            wall, body, config
        ),
    }
    print(f"\n{HEADER}")
    print_row(f"network, confidence level {level}", counts_by_level[level])
    for name, make_chooser in baselines.items():
        counts = count_endings(
            climb(wall, body, config, make_chooser(seed, wall))
            for seed, wall in walls.items()
        )
        print_row(name, counts)


if __name__ == "__main__":
    main()
