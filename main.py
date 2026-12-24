"""Climb a wall by hand: python main.py, or python main.py --seed 20000"""

import argparse
import sys
from pathlib import Path

from body import build_body, load_climber_measurements, standing_reach_difference
from drawing import run
from game import Game
from random_wall import is_usable, make_random_wall
from rules import load_config
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description="Climb a wall by hand.")
    parser.add_argument("--seed", type=int, help="climb the random wall of this seed")
    seed = parser.parse_args().seed

    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    if seed is None:
        wall = load_wall(PROJECT_FOLDER / "walls" / "wall_1.json")
    else:
        wall = make_random_wall(seed)
        if not is_usable(wall, body, config):
            sys.exit(f"The climber cannot hold the start of wall {seed}. Try another.")

    difference = standing_reach_difference(measurements, body)
    if difference is not None:
        print(f"Measured standing reach minus model reach: {difference:+.1f} cm")

    run(Game(body, wall, config))


if __name__ == "__main__":
    main()
