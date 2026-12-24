"""Measure how well random climbers do. Evolution has to beat this baseline."""

import random
from pathlib import Path

from attempt import FINISHED, random_candidate, run_attempt
from body import build_body, load_measurements
from rules import PositionCache, load_config
from wall import load_wall

PROJECT_FOLDER = Path(__file__).parent
SEEDS = range(8)
CANDIDATES_PER_SEED = 10_000


def run_seed(seed, count, body, wall, config, cache):
    """Run random candidates. Returns the best attempt and the number of finishes."""
    rng = random.Random(seed)
    best = None
    finishes = 0
    for _ in range(count):
        attempt = run_attempt(random_candidate(rng, wall), body, wall, config, cache)
        if attempt.ending == FINISHED:
            finishes += 1
        if best is None or attempt.score > best.score:
            best = attempt
    return best, finishes


def main():
    body = build_body(load_measurements(PROJECT_FOLDER / "climber.json"))
    wall = load_wall(PROJECT_FOLDER / "walls" / "wall_1.json")
    config = load_config(PROJECT_FOLDER / "config.json")
    # Every seed asks about the same wall, so they can all share one cache.
    cache = PositionCache(body, wall, config)

    print(f"{CANDIDATES_PER_SEED} random candidates per seed")
    for seed in SEEDS:
        best, finishes = run_seed(
            seed, CANDIDATES_PER_SEED, body, wall, config, cache
        )
        print(f"seed {seed}: best score {best.score:7.2f}, finishes {finishes}")


if __name__ == "__main__":
    main()
