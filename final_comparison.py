"""The fair test: every climber on the test walls, which nothing has used before.

    python final_comparison.py --trial    try the script on 5 validation walls
    python final_comparison.py            the real test, which runs only once

We only get one honest look at the test walls. So if the result is already saved,
this shows it and does not run anything.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from attempt import FINISHED, OUT_OF_MOVES
from body import build_body, load_climber_measurements
from chosen_climber import (
    MOVE_NETWORK_PATH,
    WASTE_NETWORK_PATH,
    load_climbers,
    load_climbing_settings,
)
from evolution import evolve, load_evolution_config
from features import describe_body
from network import OutOfDateError, check_up_to_date
from network_climber import (
    NO_NEW_MOVES,
    choose_highest,
    climb,
    peeking_chooser,
    random_chooser,
)
from random_wall import TEST_SEEDS, make_random_wall
from rules import BALANCE, ENERGY, REACH, STRENGTH, load_config
from solve_walls import WORKERS

PROJECT_FOLDER = Path(__file__).parent
SOLVED_WALLS = PROJECT_FOLDER / "results" / "random_walls.json"
RESULT_FILE = PROJECT_FOLDER / "results" / "final_comparison.json"
TRIAL_FILE = PROJECT_FOLDER / "results" / "final_comparison_trial.json"
TRIAL_WALLS = 5
EVOLUTION_SEED = 0

HEIGHT_RULE = "network + height rule"
ENERGY_RULE = "network + energy network"


class WrongSeedsError(Exception):
    """The solved walls are not the test walls."""


def load_solved_walls(measurements, settings):
    """The answers of solve_walls.py. Stops if its test walls are the wrong ones."""
    with open(SOLVED_WALLS, encoding="utf-8") as file:
        solved = json.load(file)
    check_up_to_date(
        SOLVED_WALLS.name,
        (solved["measurements"], solved["config"]),
        (measurements, settings),
    )
    if [answer["seed"] for answer in solved["test"]] != list(TEST_SEEDS):
        raise WrongSeedsError(
            f"The test walls in {SOLVED_WALLS.name} are not seeds {TEST_SEEDS[0]} "
            f"to {TEST_SEEDS[-1]}. Run solve_walls.py first."
        )
    return solved


def fingerprint(path):
    """A short text that changes if anything in the file changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_attempt(seed, attempt):
    """What we save about one attempt."""
    return {
        "seed": seed,
        "ending": attempt.ending,
        "energy_left": attempt.state.energy,
        "moves": [[move.limb, move.hold] for move in attempt.moves],
    }


def evolve_on_wall(seed, evolution, body, config):
    """The best attempt that evolution finds on the random wall of this seed."""
    wall = make_random_wall(seed)
    history = evolve(EVOLUTION_SEED, evolution, body, wall, config)
    return history[-1].best_attempt


def evolve_on_all(seeds, evolution, body, config):
    """Evolve on several walls at a time, and show progress but no results."""
    evolve_one = partial(evolve_on_wall, evolution=evolution, body=body, config=config)
    attempts = []
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        for attempt in executor.map(evolve_one, seeds):
            attempts.append(attempt)
            if len(attempts) % 10 == 0 or len(attempts) == len(seeds):
                print(f"evolution: {len(attempts)} of {len(seeds)} walls", flush=True)
    return attempts


def run_climbers(seeds, climbers, evolution, body, config):
    """Let every climber try the same walls. Returns one dictionary per climber."""
    walls = {seed: make_random_wall(seed) for seed in seeds}
    # Each entry makes the chooser for one wall.
    choosers = {
        "random moves": lambda seed, wall: random_chooser(random.Random(seed)),
        "highest move, no network": lambda seed, wall: choose_highest,
        HEIGHT_RULE: lambda seed, wall: climbers.height_rule,
        ENERGY_RULE: lambda seed, wall: climbers.energy_rule,
        "height rule, peeks at the rules": lambda seed, wall: peeking_chooser(
            wall, body, config
        ),
    }
    chosen = ENERGY_RULE if climbers.use_waste_network else HEIGHT_RULE

    results = []

    def add(name, attempts_per_wall, attempts, fair=True):
        results.append(
            {
                "name": name,
                "attempts_per_wall": attempts_per_wall,
                "chosen": name == chosen,
                "fair": fair,
                "attempts": [
                    describe_attempt(seed, attempt)
                    for seed, attempt in zip(walls, attempts)
                ],
            }
        )

    for name, make_chooser in choosers.items():
        attempts = [
            climb(wall, body, config, make_chooser(seed, wall))
            for seed, wall in walls.items()
        ]
        add(name, 1, attempts, fair="peeks" not in name)
        print(f"{name}: done", flush=True)

    attempts = evolve_on_all(list(walls), evolution, body, config)
    add("evolution", evolution.generations * evolution.population, attempts)
    return results


def save(path, data, may_replace):
    """Save the result. Mode "x" is an error if the file already exists."""
    text = json.dumps(data, indent=1)
    path.parent.mkdir(exist_ok=True)
    with open(path, "w" if may_replace else "x", encoding="utf-8") as file:
        file.write(text)


def average(numbers):
    return sum(numbers) / len(numbers)


def finished_seeds(climber):
    return {
        attempt["seed"]
        for attempt in climber["attempts"]
        if attempt["ending"] == FINISHED
    }


def energy_and_best(climber, best_energy):
    """On the walls it finished: its average energy left, and the best possible.

    best_energy maps the seed of each wall to the most energy anyone could keep.
    """
    finished = [a for a in climber["attempts"] if a["ending"] == FINISHED]
    if not finished:
        return None, None
    return (
        average([attempt["energy_left"] for attempt in finished]),
        average([best_energy[attempt["seed"]] for attempt in finished]),
    )


def finished_by_one(climbers):
    """How many walls only the height rule and only the energy network finished."""
    by_name = {climber["name"]: finished_seeds(climber) for climber in climbers}
    height, energy = by_name[HEIGHT_RULE], by_name[ENERGY_RULE]
    return len(height - energy), len(energy - height)


def show(data):
    """Print a saved result."""
    best_energy = {wall["seed"]: wall["best_energy_left"] for wall in data["walls"]}
    print(f"\n{len(best_energy)} climbable {data['group']} walls")
    print(
        f"\n{'':42}{'attempts':>9}{'':>9}{'':>6}{'no':>8}{'no new':>8}{'out of':>8}"
        f"{'energy':>8}{'best':>10}"
    )
    print(
        f"{'':42}{'per wall':>9}{'finished':>9}{'fell':>6}{'energy':>8}{'moves':>8}"
        f"{'moves':>8}{'left':>8}{'possible':>10}"
    )
    for climber in data["climbers"]:
        name = climber["name"]
        if climber["chosen"]:
            name += " (CHOSEN)"
        if not climber["fair"]:
            name += " (NOT FAIR)"
        endings = Counter(attempt["ending"] for attempt in climber["attempts"])
        fell = endings[REACH] + endings[BALANCE] + endings[STRENGTH]
        energy, best = energy_and_best(climber, best_energy)
        text = (
            f"{name:42}{climber['attempts_per_wall']:9,}{endings[FINISHED]:9}"
            f"{fell:6}{endings[ENERGY]:8}"
            f"{endings[NO_NEW_MOVES]:8}{endings[OUT_OF_MOVES]:8}"
        )
        text += "       -         -" if energy is None else f"{energy:8.2f}{best:10.2f}"
        print(text)

    print("\nEnergy left and best possible are averages over the walls it finished.")
    print("Evolution's ending is that of its best attempt.")
    only_height, only_energy = finished_by_one(data["climbers"])
    print(f"\nWalls that only '{HEIGHT_RULE}' finished: {only_height}")
    print(f"Walls that only '{ENERGY_RULE}' finished: {only_energy}")


def run(trial):
    """Run the comparison and return everything we save about it."""
    torch.set_num_threads(1)
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    evolution = load_evolution_config(PROJECT_FOLDER / "evolution.json")
    settings = asdict(config)

    solved = load_solved_walls(measurements, settings)
    own_body = describe_body(body, measurements["height"])
    climbers = load_climbers(measurements, settings, own_body)
    group = "validation" if trial else "test"
    walls = [answer for answer in solved[group] if answer["climbable"]]
    if trial:
        walls = walls[:TRIAL_WALLS]

    seeds = [wall["seed"] for wall in walls]
    print(f"Running on {len(seeds)} climbable {group} walls")
    results = run_climbers(seeds, climbers, evolution, body, config)
    return {
        "group": group,
        "walls": [
            {"seed": wall["seed"], "best_energy_left": wall["best_energy_left"]}
            for wall in walls
        ],
        "climbers": results,
        # Everything that was frozen, to show later that nothing was changed.
        "measurements": measurements,
        "config": settings,
        "evolution": {**asdict(evolution), "seed": EVOLUTION_SEED},
        "climbing": load_climbing_settings(),
        "networks": {
            path.name: fingerprint(path)
            for path in (MOVE_NETWORK_PATH, WASTE_NETWORK_PATH)
        },
    }


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Compare all climbers once.")
    parser.add_argument(
        "--trial", action="store_true", help="use 5 validation walls instead"
    )
    trial = parser.parse_args(arguments).trial

    if RESULT_FILE.exists() and not trial:
        print(f"The test was already run. This is {RESULT_FILE.name}:")
        with open(RESULT_FILE, encoding="utf-8") as file:
            show(json.load(file))
        return

    try:
        data = run(trial)
    except (OutOfDateError, WrongSeedsError) as error:
        sys.exit(str(error))
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")

    path = TRIAL_FILE if trial else RESULT_FILE
    save(path, data, may_replace=trial)
    show(data)
    print(f"\nSaved in {path}")


if __name__ == "__main__":
    main()
