"""Climb a wall by hand: python main.py, or python main.py --seed 20000

With --weight and --strength, both in kg, you can try another climber.
"""

import argparse
import sys
from pathlib import Path

from body import build_body, standing_reach_difference
from body_options import read_options
from drawing import run
from game import Game
from random_wall import is_usable, make_random_wall
from rules import load_config
from secret_walls import SecretWallError, check_not_secret
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Climb a wall by hand.")
    parser.add_argument("--seed", type=int, help="climb the random wall of this seed")
    options, measurements = read_options(parser, arguments)
    seed = options.seed

    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    if seed is None:
        wall = load_wall(PROJECT_FOLDER / "walls" / "wall_1.json")
    else:
        try:
            check_not_secret(seed)
        except SecretWallError as error:
            sys.exit(str(error))
        wall = make_random_wall(seed)

    part = body.hand_strength / body.weight
    print(f"One hand can hold {part:.0%} of the climber's weight")
    if not is_usable(wall, body, config):
        sys.exit(
            "The climber cannot hold the start of this wall. "
            "Try another wall or a stronger climber."
        )

    difference = standing_reach_difference(measurements, body)
    if difference is not None:
        print(f"Measured standing reach minus model reach: {difference:+.1f} cm")

    run(Game(body, wall, config))


if __name__ == "__main__":
    main()
