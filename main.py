"""Climb a wall by hand: python main.py, or python main.py --seed 20000

With --weight and --strength, both in kg, you can try another climber.
"""

import argparse
import math
import sys
from pathlib import Path

from body import build_body, load_climber_measurements, standing_reach_difference
from drawing import run
from game import Game
from random_wall import is_usable, make_random_wall
from rules import load_config
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent


def kilograms(text):
    """Read a weight from the command line. argparse shows the error."""
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not (number > 0 and math.isfinite(number)):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return number


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Climb a wall by hand.")
    parser.add_argument("--seed", type=int, help="climb the random wall of this seed")
    parser.add_argument("--weight", type=kilograms, help="in kg, only for this run")
    parser.add_argument(
        "--strength",
        type=kilograms,
        help="the most that one hand can hold in kg, only for this run",
    )
    options = parser.parse_args(arguments)
    seed = options.seed

    measurements = load_climber_measurements(PROJECT_FOLDER)
    # This only changes the copy in memory, never the file.
    if options.weight is not None:
        measurements["weight"] = options.weight
    if options.strength is not None:
        measurements["hand_strength"] = options.strength
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    if seed is None:
        wall = load_wall(PROJECT_FOLDER / "walls" / "wall_1.json")
    else:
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
