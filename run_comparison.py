"""Compare random climbers, evolution and the best possible climb on every wall.

Prints a Markdown table, which is the one in the README.
"""

from pathlib import Path
from statistics import median

from attempt import FINISHED
from body import build_body, load_measurements
from evolution import evolve, load_evolution_config
from rules import PositionCache, load_config
from run_evolution import first_finish
from run_random import SEEDS, run_seed
from solver import cheapest_finish
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent
WALL_NAMES = ("wall_1", "wall_2", "wall_3", "wall_impossible")

HEADER = """\
| Wall | Method | Seeds finished | Median first finish | Energy left | Best possible |
|---|---|---|---|---|---|"""


def describe_solution(solution, config):
    if solution is None:
        return "no finish exists"
    if not solution.fits_budget:
        return f"needs {solution.cost:.2f} energy, over the budget"
    left = config.starting_energy - solution.cost
    return f"{left:.2f} ({len(solution.moves)} moves)"


def make_row(wall_name, method, best_attempts, finish_generations, best_possible):
    """One table row. best_attempts has the best attempt of each seed."""
    energies = [
        attempt.state.energy for attempt in best_attempts if attempt.ending == FINISHED
    ]
    generation = "-"
    if finish_generations:
        generation = f"generation {median(finish_generations):g}"
    energy = f"{min(energies):.2f} to {max(energies):.2f}" if energies else "-"
    finished = f"{len(energies)} of {len(best_attempts)}"
    cells = (wall_name, method, finished, generation, energy, best_possible)
    return "| " + " | ".join(cells) + " |"


def compare(wall_name, body, config, settings):
    """The two table rows of one wall."""
    wall = load_wall(PROJECT_FOLDER / "walls" / f"{wall_name}.json")
    cache = PositionCache(body, wall, config)
    best_possible = describe_solution(
        cheapest_finish(body, wall, config, cache), config
    )

    # Random climbers get exactly as many attempts as evolution.
    attempts = settings.generations * settings.population
    random_best = []
    evolved_best = []
    finish_generations = []
    for seed in SEEDS:
        best, _ = run_seed(seed, attempts, body, wall, config, cache)
        random_best.append(best)

        history = evolve(seed, settings, body, wall, config, cache)
        evolved_best.append(history[-1].best_attempt)
        generation = first_finish(history)
        if generation is not None:
            finish_generations.append(generation)

    return [
        make_row(wall_name, "random", random_best, [], best_possible),
        make_row(
            wall_name, "evolution", evolved_best, finish_generations, best_possible
        ),
    ]


def main():
    body = build_body(load_measurements(PROJECT_FOLDER / "climber.json"))
    config = load_config(PROJECT_FOLDER / "config.json")
    settings = load_evolution_config(PROJECT_FOLDER / "evolution.json")

    print(HEADER)
    for wall_name in WALL_NAMES:
        for row in compare(wall_name, body, config, settings):
            print(row, flush=True)


if __name__ == "__main__":
    main()
