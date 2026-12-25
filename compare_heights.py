"""Do rescaled distances help the chosen climber when its height changes?

The solver first finds which validation walls each height can climb. That is saved
after every height, so running this again only solves what is missing. Then the
chosen climber gets one attempt on each of those walls, with and without rescaled
distances (see features.py).

Compare the two rows of one height with each other, not one height with another:
every height has its own list of climbable walls.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from body import build_body, load_climber_measurements, scale_measurements
from chosen_climber import load_climbers
from compare_climbers import count_endings
from network import OutOfDateError, check_up_to_date
from network_climber import climb
from random_wall import VALIDATION_SEEDS, make_random_wall
from rules import load_config
from solve_walls import solve_all

PROJECT_FOLDER = Path(__file__).parent
HEIGHT_WALLS = PROJECT_FOLDER / "results" / "height_walls.json"
HEIGHTS = (140, 150, 160, 170, 180, 190, 200)


def load_solved_heights(path, measurements, settings):
    """The answers saved so far, by height. Empty if there is no file yet."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    check_up_to_date(
        path.name, (data["measurements"], data["config"]), (measurements, settings)
    )
    # JSON only allows text as keys, so turn the heights back into numbers.
    return {int(height): answers for height, answers in data["heights"].items()}


def solve_heights(path, measurements, config):
    """What the solver says about every validation wall, for each height.

    measurements are my own. They are saved with the answers, to notice later if
    the answers are out of date.
    """
    settings = asdict(config)
    solved = load_solved_heights(path, measurements, settings)
    for height in HEIGHTS:
        if height in solved:
            continue
        print(f"\nSolving the walls for {height} cm", flush=True)
        body = build_body(scale_measurements(measurements, height))
        solved[height] = solve_all(VALIDATION_SEEDS, body, config)

        data = {"measurements": measurements, "config": settings, "heights": solved}
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=1)
    return solved


def climbable_walls(answers):
    return [make_random_wall(answer["seed"]) for answer in answers if answer["climbable"]]


def print_table(rows):
    """rows are (height, number of walls, name, counts from count_endings)."""
    print(
        f"\n{'height':>6}{'walls':>7}  {'distances':12}{'finished':>9}{'fell':>6}"
        f"{'no energy':>11}{'no new moves':>14}"
    )
    for height, wall_count, name, counts in rows:
        print(
            f"{height:6}{wall_count:7}  {name:12}{counts['finished']:9}{counts['fell']:6}"
            f"{counts['no energy']:11}{counts['no new moves']:14}"
        )


def main():
    torch.set_num_threads(1)
    measurements = load_climber_measurements(PROJECT_FOLDER)
    config = load_config(PROJECT_FOLDER / "config.json")
    settings = asdict(config)
    try:
        # Both use the same networks. They only differ in the scale of distances.
        not_rescaled = load_climbers(measurements, settings).chosen
        rescaled = {
            height: load_climbers(measurements, settings, height).chosen
            for height in HEIGHTS
        }
        solved = solve_heights(HEIGHT_WALLS, measurements, config)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except OutOfDateError as error:
        sys.exit(str(error))

    rows = []
    for height in HEIGHTS:
        body = build_body(scale_measurements(measurements, height))
        walls = climbable_walls(solved[height])
        for name, choose in (
            ("not rescaled", not_rescaled),
            ("rescaled", rescaled[height]),
        ):
            counts = count_endings(climb(wall, body, config, choose) for wall in walls)
            rows.append((height, len(walls), name, counts))
    print_table(rows)


if __name__ == "__main__":
    main()
