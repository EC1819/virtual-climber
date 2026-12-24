"""Evolve climbers for several seeds, and save the results and charts."""

import json
from dataclasses import asdict
from pathlib import Path

from attempt import FINISHED
from body import build_body, load_measurements
from chart import save_chart
from evolution import evolve, load_evolution_config
from rules import PositionCache, load_config
from run_random import CANDIDATES_PER_SEED, SEEDS, run_seed
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent
RESULTS_FOLDER = PROJECT_FOLDER / "results"
WALL_FILE = "walls/wall_1.json"


def first_finish(history):
    """The first generation with a finish (counting from 1), or None."""
    for number, generation in enumerate(history, start=1):
        if generation.best_attempt.ending == FINISHED:
            return number
    return None


def save_results(path, seed, history, measurements, wall, config, settings):
    """Save every generation's best candidate, and what is needed to replay it."""
    data = {
        "seed": seed,
        "wall": asdict(wall),
        "measurements": measurements,
        "config": asdict(config),
        "evolution": asdict(settings),
        "generations": [
            {
                "generation": number,
                "best_score": generation.best_attempt.score,
                "best_candidate": [
                    [move.limb, move.hold] for move in generation.best_candidate
                ],
            }
            for number, generation in enumerate(history, start=1)
        ],
    }
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file)


def main():
    measurements = load_measurements(PROJECT_FOLDER / "climber.json")
    body = build_body(measurements)
    wall = load_wall(PROJECT_FOLDER / WALL_FILE)
    config = load_config(PROJECT_FOLDER / "config.json")
    settings = load_evolution_config(PROJECT_FOLDER / "evolution.json")
    cache = PositionCache(body, wall, config)
    RESULTS_FOLDER.mkdir(exist_ok=True)

    finished = 0
    for seed in SEEDS:
        history = evolve(seed, settings, body, wall, config, cache)
        random_best, _ = run_seed(
            seed, CANDIDATES_PER_SEED, body, wall, config, cache
        )
        finish = first_finish(history)

        save_results(
            RESULTS_FOLDER / f"seed_{seed}.json",
            seed, history, measurements, wall, config, settings,
        )
        save_chart(
            RESULTS_FOLDER / f"seed_{seed}.png",
            seed,
            [generation.best_attempt.best_height for generation in history],
            [generation.best_attempt.state.energy for generation in history],
            finish,
            random_best.best_height,
            config.starting_energy,
        )

        if finish is None:
            outcome = "did not finish"
        else:
            finished += 1
            outcome = f"first finished in generation {finish}"
        score = history[-1].best_attempt.score
        print(
            f"seed {seed}: {outcome}, final score {score:.2f} "
            f"(best random {random_best.score:.2f})"
        )

    print(f"{finished} of {len(SEEDS)} seeds finished. Files are in {RESULTS_FOLDER}")


if __name__ == "__main__":
    main()
