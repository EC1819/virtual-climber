"""Compare two versions of the climber, for several bodies.

compare_heights.py, compare_strengths.py and compare_practice.py only say what they
compare. This file does the work for all of them: the solver finds which walls each
body can climb, and both versions get one attempt on each of those walls.

Without options, a comparison uses the validation walls. With --test it uses its own
group of test walls. That runs only once: the result is saved and never replaced.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from attempt import FINISHED
from body import lengths_only, load_climber_measurements
from chosen_climber import (
    load_climbers,
    load_climbing_settings,
    network_paths,
    waste_confidence_level,
)
from final_comparison import describe_attempt, fingerprint, save
from network import OutOfDateError, check_up_to_date
from network_climber import NO_NEW_MOVES, climb
from random_wall import VALIDATION_SEEDS, make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH, load_config
from solve_walls import solve_all

PROJECT_FOLDER = Path(__file__).parent


@dataclass(frozen=True)
class Comparison:
    """Everything that is different between the scripts."""

    description: str  # for --help
    values: tuple  # the heights or strengths, as whole numbers
    make_body: Callable  # gets my measurements and a value, and returns a Body

    # Gets that body and the practiced height. Returns what each of the two versions
    # knows about itself: a dictionary from the version's name to an OwnBody.
    own_bodies: Callable
    own_weight: bool  # False if my own weight and strength are not used at all

    validation_file: Path  # what the solver said about the validation walls
    test_seeds: range
    test_file: Path

    # For what it prints. {} is the place of a value.
    solving: str
    value_title: str
    value_label: str
    version_title: str
    only_finished: dict  # from each version's name to "Finished only ..."

    # Gives a dictionary from each version's name to its round of practice. Without
    # it, both versions are the climber of the chosen round.
    rounds: Callable | None = None


def solve_value(comparison, value, seeds, measurements, config):
    """What the solver says about these walls, for the body with this value."""
    print(f"\nSolving the walls for {comparison.solving.format(value)}", flush=True)
    return solve_all(seeds, comparison.make_body(measurements, value), config)


def load_solved(path, measurements, settings):
    """The answers saved so far, by value. Empty if there is no file yet."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    check_up_to_date(
        path.name, (data["measurements"], data["config"]), (measurements, settings)
    )
    # JSON only allows text as keys, so turn the values back into numbers.
    return {int(value): answers for value, answers in data["answers"].items()}


def solve_validation_walls(comparison, measurements, config):
    """What the solver says about every validation wall, for each value.

    It saves after every value, so running this again only solves what is missing.
    The measurements are saved with the answers, to notice later if the answers are
    out of date.
    """
    path = comparison.validation_file
    settings = asdict(config)
    solved = load_solved(path, measurements, settings)
    for value in comparison.values:
        if value in solved:
            continue
        solved[value] = solve_value(
            comparison, value, VALIDATION_SEEDS, measurements, config
        )
        data = {"measurements": measurements, "config": settings, "answers": solved}
        path.parent.mkdir(exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=1)
    return solved


def load_choosers(comparison, measurements, settings):
    """The climber in both versions, for each value."""
    rounds = comparison.rounds() if comparison.rounds else {}
    choosers = {}
    for value in comparison.values:
        body = comparison.make_body(measurements, value)
        # The versions differ in their OwnBody or in their round.
        own_bodies = comparison.own_bodies(body, measurements["height"])
        choosers[value] = {
            version: load_climbers(
                measurements, settings, own_body, rounds.get(version)
            ).chosen
            for version, own_body in own_bodies.items()
        }
    return choosers


def climb_walls(comparison, solved, choosers, measurements, config):
    """One attempt of both versions on every wall that a body can climb.

    Returns, for each value, the attempts by version, as describe_attempt gives them.
    """
    climbs = {}
    for value in comparison.values:
        body = comparison.make_body(measurements, value)
        walls = {
            answer["seed"]: make_random_wall(answer["seed"])
            for answer in solved[value]
            if answer["climbable"]
        }
        climbs[value] = {
            version: [
                describe_attempt(seed, climb(wall, body, config, choose))
                for seed, wall in walls.items()
            ]
            for version, choose in choosers[value].items()
        }
    return climbs


def finished_by_one(comparison, climbs):
    """How many climbs only this version finished, for each of the two versions."""
    first, second = comparison.only_finished
    pairs = [
        (one["ending"] == FINISHED, other["ending"] == FINISHED)
        for by_version in climbs.values()
        for one, other in zip(by_version[first], by_version[second])
    ]
    return {first: pairs.count((True, False)), second: pairs.count((False, True))}


def show(comparison, climbs):
    """Print the climbs of climb_walls: each value, and all values together."""
    value_width = max(6, len(comparison.value_title))
    version_width = max(12, *(len(version) for version in comparison.only_finished))
    print(
        f"\n{comparison.value_title:>{value_width}}{'walls':>7}  "
        f"{comparison.version_title:{version_width}}"
        f"{'finished':>9}{'fell':>6}{'no energy':>11}{'no new moves':>14}"
    )

    def print_row(label, version, attempts):
        endings = Counter(attempt["ending"] for attempt in attempts)
        fell = endings[REACH] + endings[BALANCE] + endings[STRENGTH]
        print(
            f"{label:>{value_width}}{len(attempts):7}  {version:{version_width}}"
            f"{endings[FINISHED]:9}{fell:6}{endings[ENERGY]:11}"
            f"{endings[NO_NEW_MOVES]:14}"
        )

    for value, by_version in climbs.items():
        for version, attempts in by_version.items():
            print_row(comparison.value_label.format(value), version, attempts)
    for version in comparison.only_finished:
        every_value = [
            attempt for by_version in climbs.values() for attempt in by_version[version]
        ]
        print_row("all", version, every_value)

    print()
    for version, count in finished_by_one(comparison, climbs).items():
        print(f"Finished only {comparison.only_finished[version]}: {count}")


def run_validation(comparison, measurements, config):
    choosers = load_choosers(comparison, measurements, asdict(config))
    solved = solve_validation_walls(comparison, measurements, config)
    return climb_walls(comparison, solved, choosers, measurements, config)


def describe_networks(comparison):
    """The fingerprints of the networks that climb.

    If the versions have their own rounds, each one also gets its round and level.
    """

    def fingerprints(round_number=None):
        return {path.name: fingerprint(path) for path in network_paths(round_number)}

    if comparison.rounds is None:
        return fingerprints()
    climbing = load_climbing_settings()
    return {
        version: {
            "round": round_number,
            "waste_confidence_level": waste_confidence_level(
                {**climbing, "round": round_number}
            ),
            "files": fingerprints(round_number),
        }
        for version, round_number in comparison.rounds().items()
    }


def run_test(comparison, measurements, config):
    """Run the fair test, and return everything we save about it."""
    settings = asdict(config)
    choosers = load_choosers(comparison, measurements, settings)
    solved = {
        value: solve_value(
            comparison, value, comparison.test_seeds, measurements, config
        )
        for value in comparison.values
    }
    return {
        "solver": solved,
        "climbs": climb_walls(comparison, solved, choosers, measurements, config),
        # Everything that was frozen, to show later that nothing was changed.
        "measurements": measurements,
        "config": settings,
        "climbing": load_climbing_settings(),
        "networks": describe_networks(comparison),
    }


def run_script(comparison, arguments=None):
    """What each of these scripts does when it is started."""
    parser = argparse.ArgumentParser(description=comparison.description)
    parser.add_argument(
        "--test", action="store_true", help="the fair test, which runs only once"
    )
    test = parser.parse_args(arguments).test

    if test and comparison.test_file.exists():
        print(f"The test was already run. This is {comparison.test_file.name}:")
        with open(comparison.test_file, encoding="utf-8") as file:
            show(comparison, json.load(file)["climbs"])
        return

    torch.set_num_threads(1)
    try:
        measurements = load_climber_measurements(PROJECT_FOLDER)
        if not comparison.own_weight:
            measurements = lengths_only(measurements)
        config = load_config(PROJECT_FOLDER / "config.json")
        if test:
            data = run_test(comparison, measurements, config)
        else:
            climbs = run_validation(comparison, measurements, config)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except OutOfDateError as error:
        sys.exit(str(error))

    if test:
        # Save first, so that nobody sees a result that is not kept.
        save(comparison.test_file, data, may_replace=False)
        climbs = data["climbs"]
    show(comparison, climbs)
    if test:
        print(f"\nSaved in {comparison.test_file}")
