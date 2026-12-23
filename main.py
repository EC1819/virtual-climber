"""Climb the wall by hand."""

from pathlib import Path

from body import build_body, load_measurements, standing_reach_difference
from drawing import run
from game import Game
from rules import load_config
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent


def main():
    measurements = load_measurements(PROJECT_FOLDER / "climber.json")
    body = build_body(measurements)
    wall = load_wall(PROJECT_FOLDER / "walls" / "wall_1.json")
    config = load_config(PROJECT_FOLDER / "config.json")

    difference = standing_reach_difference(measurements, body)
    if difference is not None:
        print(f"Measured standing reach minus model reach: {difference:+.1f} cm")

    run(Game(body, wall, config))


if __name__ == "__main__":
    main()
