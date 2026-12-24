"""Find the best possible climb on every validation and test wall, and save it."""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

from body import build_body, load_climber_measurements
from random_wall import TEST_SEEDS, VALIDATION_SEEDS, is_usable, make_random_wall
from rules import load_config
from solver import cheapest_finish

PROJECT_FOLDER = Path(__file__).parent
RESULTS_FOLDER = PROJECT_FOLDER / "results"
WORKERS = 4  # walls solved at the same time, each on its own processor core


def solve_seed(seed, body, config):
    """Solve one random wall. Returns what we save about it."""
    wall = make_random_wall(seed)
    usable = is_usable(wall, body, config)
    solution = cheapest_finish(body, wall, config) if usable else None
    climbable = solution is not None and solution.fits_budget
    return {
        "seed": seed,
        "usable": usable,
        "climbable": climbable,
        "best_energy_left": (
            config.starting_energy - solution.cost if climbable else None
        ),
    }


def solve_all(seeds, body, config):
    """Solve many walls, a few at a time, and show progress."""
    solve = partial(solve_seed, body=body, config=config)
    answers = []
    # Walls don't depend on each other, so separate processes can share the work.
    # map gives the answers in the order of the seeds, whichever finishes first.
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        for answer in executor.map(solve, seeds):
            answers.append(answer)
            if len(answers) % 10 == 0 or len(answers) == len(seeds):
                print(f"{len(answers)} of {len(seeds)} walls", flush=True)
    return answers


def print_summary(name, answers):
    usable = sum(answer["usable"] for answer in answers)
    climbable = sum(answer["climbable"] for answer in answers)
    print(f"{name}: {len(answers)} walls, {usable} usable, {climbable} climbable")


def main():
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")

    answers = solve_all([*VALIDATION_SEEDS, *TEST_SEEDS], body, config)
    validation = answers[: len(VALIDATION_SEEDS)]
    test = answers[len(VALIDATION_SEEDS) :]

    # The answers are only right for this body and these settings, so save both.
    data = {
        "measurements": measurements,
        "config": asdict(config),
        "validation": validation,
        "test": test,
    }
    RESULTS_FOLDER.mkdir(exist_ok=True)
    path = RESULTS_FOLDER / "random_walls.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=1)

    print_summary("validation", validation)
    print_summary("test", test)
    print(f"Saved in {path}")


if __name__ == "__main__":
    main()
