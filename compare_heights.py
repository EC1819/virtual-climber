"""Do rescaled distances help the chosen climber when its height changes?

    python compare_heights.py           on the validation walls
    python compare_heights.py --test    the fair test, which runs only once

The solver first finds which walls each height can climb. Then the chosen climber
gets one attempt on each of those walls, with and without rescaled distances (see
features.py).

Compare the two rows of one height with each other, not one height with another:
every height has its own list of climbable walls.

The test uses walls that nothing has used before. This was fixed before it ran:
- The question: over all seven heights together, does the chosen climber finish
  more walls with rescaled distances than without?
- Every height is shown, and no height, wall or setting changes afterwards.
"""

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import torch

from attempt import FINISHED
from body import build_body, load_climber_measurements, scale_measurements
from chosen_climber import (
    MOVE_NETWORK_PATH,
    WASTE_NETWORK_PATH,
    load_climbers,
    load_climbing_settings,
)
from features import describe_body
from final_comparison import describe_attempt, fingerprint, save
from network import OutOfDateError, check_up_to_date
from network_climber import NO_NEW_MOVES, climb
from random_wall import HEIGHT_TEST_SEEDS, VALIDATION_SEEDS, make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH, load_config
from solve_walls import solve_all

PROJECT_FOLDER = Path(__file__).parent
HEIGHT_WALLS = PROJECT_FOLDER / "results" / "height_walls.json"
HEIGHT_TEST = PROJECT_FOLDER / "results" / "height_test.json"
HEIGHTS = (140, 150, 160, 170, 180, 190, 200)

NOT_RESCALED = "not rescaled"
RESCALED = "rescaled"


def solve_height(height, seeds, measurements, config):
    """What the solver says about these walls, for a climber of this height."""
    print(f"\nSolving the walls for {height} cm", flush=True)
    body = build_body(scale_measurements(measurements, height))
    return solve_all(seeds, body, config)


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

    It saves after every height, so running this again only solves what is missing.
    measurements are my own. They are saved with the answers, to notice later if
    the answers are out of date.
    """
    settings = asdict(config)
    solved = load_solved_heights(path, measurements, settings)
    for height in HEIGHTS:
        if height in solved:
            continue
        solved[height] = solve_height(height, VALIDATION_SEEDS, measurements, config)

        data = {"measurements": measurements, "config": settings, "heights": solved}
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=1)
    return solved


def load_choosers(measurements, settings):
    """The chosen climber with and without rescaled distances, for each height."""
    choosers = {}
    for height in HEIGHTS:
        body = build_body(scale_measurements(measurements, height))
        rescaled = describe_body(body, measurements["height"])
        # Both use the same networks. They only differ in the scale of distances.
        not_rescaled = replace(rescaled, scale=1.0)
        choosers[height] = {
            NOT_RESCALED: load_climbers(measurements, settings, not_rescaled).chosen,
            RESCALED: load_climbers(measurements, settings, rescaled).chosen,
        }
    return choosers


def climb_walls(solved, choosers, measurements, config):
    """One attempt on every wall a height can climb, with and without rescaling.

    Returns, for each height, the attempts by name, as describe_attempt gives them.
    """
    climbs = {}
    for height in HEIGHTS:
        body = build_body(scale_measurements(measurements, height))
        walls = {
            answer["seed"]: make_random_wall(answer["seed"])
            for answer in solved[height]
            if answer["climbable"]
        }
        climbs[height] = {
            name: [
                describe_attempt(seed, climb(wall, body, config, choose))
                for seed, wall in walls.items()
            ]
            for name, choose in choosers[height].items()
        }
    return climbs


def finished_by_one(climbs):
    """How many climbs only finished without rescaling, and how many only with it."""
    pairs = [
        (without["ending"] == FINISHED, rescaled["ending"] == FINISHED)
        for by_name in climbs.values()
        for without, rescaled in zip(by_name[NOT_RESCALED], by_name[RESCALED])
    ]
    return pairs.count((True, False)), pairs.count((False, True))


def show(climbs):
    """Print the climbs of climb_walls: each height, and all heights together."""
    print(
        f"\n{'height':>6}{'walls':>7}  {'distances':12}{'finished':>9}{'fell':>6}"
        f"{'no energy':>11}{'no new moves':>14}"
    )

    def print_row(label, name, attempts):
        endings = Counter(attempt["ending"] for attempt in attempts)
        fell = endings[REACH] + endings[BALANCE] + endings[STRENGTH]
        print(
            f"{label:>6}{len(attempts):7}  {name:12}{endings[FINISHED]:9}"
            f"{fell:6}{endings[ENERGY]:11}"
            f"{endings[NO_NEW_MOVES]:14}"
        )

    for height, by_name in climbs.items():
        for name, attempts in by_name.items():
            print_row(height, name, attempts)
    for name in (NOT_RESCALED, RESCALED):
        every_height = [
            attempt for by_name in climbs.values() for attempt in by_name[name]
        ]
        print_row("all", name, every_height)

    only_without, only_rescaled = finished_by_one(climbs)
    print(f"\nFinished only without rescaling: {only_without}")
    print(f"Finished only with rescaling: {only_rescaled}")


def run_validation(measurements, config):
    choosers = load_choosers(measurements, asdict(config))
    solved = solve_heights(HEIGHT_WALLS, measurements, config)
    return climb_walls(solved, choosers, measurements, config)


def run_test(measurements, config):
    """Run the fair test, and return everything we save about it."""
    settings = asdict(config)
    choosers = load_choosers(measurements, settings)
    solved = {
        height: solve_height(height, HEIGHT_TEST_SEEDS, measurements, config)
        for height in HEIGHTS
    }
    return {
        "solver": solved,
        "climbs": climb_walls(solved, choosers, measurements, config),
        # Everything that was frozen, to show later that nothing was changed.
        "measurements": measurements,
        "config": settings,
        "climbing": load_climbing_settings(),
        "networks": {
            path.name: fingerprint(path)
            for path in (MOVE_NETWORK_PATH, WASTE_NETWORK_PATH)
        },
    }


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Compare climbers of seven heights.")
    parser.add_argument(
        "--test", action="store_true", help="the fair test, which runs only once"
    )
    test = parser.parse_args(arguments).test

    if test and HEIGHT_TEST.exists():
        print(f"The test was already run. This is {HEIGHT_TEST.name}:")
        with open(HEIGHT_TEST, encoding="utf-8") as file:
            show(json.load(file)["climbs"])
        return

    torch.set_num_threads(1)
    try:
        measurements = load_climber_measurements(PROJECT_FOLDER)
        config = load_config(PROJECT_FOLDER / "config.json")
        if test:
            data = run_test(measurements, config)
        else:
            climbs = run_validation(measurements, config)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except OutOfDateError as error:
        sys.exit(str(error))

    if test:
        # Save first, so that nobody sees a result that is not kept.
        save(HEIGHT_TEST, data, may_replace=False)
        climbs = data["climbs"]
    show(climbs)
    if test:
        print(f"\nSaved in {HEIGHT_TEST}")


if __name__ == "__main__":
    main()
