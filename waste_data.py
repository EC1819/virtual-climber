"""Make examples of how much energy moves waste, worked out by the solver."""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial

import numpy as np

from body import build_body, lengths_only, load_climber_measurements
from features import WASTE_FEATURE_COUNT, describe_body, waste_features
from practice_data import DATA_FOLDER, PROJECT_FOLDER, practice_climbers
from random_wall import TRAINING_SEEDS, VALIDATION_SEEDS, is_usable, make_random_wall
from rules import PositionCache, is_finished, load_config
from solve_walls import WORKERS
from solver import energy_needed, reachable_moves, wasted_energy

# (name, seeds, positions for each climber on a wall)
GROUPS = (
    ("training", TRAINING_SEEDS, 60),
    ("validation", VALIDATION_SEEDS, 30),
)


def waste_examples(seed, position_count, body, config):
    """The features and wasted energy of moves on the random wall of this seed.

    The climbers are the ones of practice_data.py. Gives two empty lists if none of
    them can finish.
    """
    wall = make_random_wall(seed)
    rng = random.Random(seed)
    features = []
    wastes = []
    for climber in practice_climbers(seed, body):
        if is_usable(wall, climber, config):
            more = climber_examples(wall, climber, position_count, config, rng)
            features += more[0]
            wastes += more[1]
    return features, wastes


def climber_examples(wall, climber, position_count, config, rng):
    """The examples of one climber.

    Picks random positions that can still finish, and uses every move that works
    from them.
    """
    own_body = describe_body(climber, climber.height)  # it practices at its own height
    cache = PositionCache(climber, wall, config)
    moves_from = reachable_moves(climber, wall, config, cache)
    needed = energy_needed(moves_from, wall)
    # Every state here can be reached from the start. So if the start cannot
    # finish, none of them can, and this list is empty.
    can_finish = [
        state for state in moves_from if state in needed and not is_finished(state, wall)
    ]

    picked = rng.sample(can_finish, min(position_count, len(can_finish)))
    features = []
    wastes = []
    for state in picked:
        position, _ = cache.find_position(state)
        more = position_examples(
            state, moves_from[state], needed, wall, position.hip_center, own_body
        )
        features += more[0]
        wastes += more[1]
    return features, wastes


def position_examples(state, working, needed, wall, hip_center, own_body):
    """The examples of one position: every move that works from it.

    working is what reachable_moves says about this state, and needed comes from
    energy_needed. The state must be able to finish. own_climbs.py uses this too.
    """
    features = []
    wastes = []
    for move, new_state, cost in working:
        features.append(waste_features(state, move, wall, hip_center, own_body))
        wastes.append(wasted_energy(state, new_state, cost, needed))
    return features, wastes


def make_waste_data(seeds, position_count, body, config):
    """The examples of many walls, and the seed of the wall each came from."""
    make_examples = partial(
        waste_examples, position_count=position_count, body=body, config=config
    )
    all_features = []
    all_wastes = []
    all_seeds = []
    # As in solve_walls.py: several walls at a time, answers in order of the seeds.
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        answers = executor.map(make_examples, seeds)
        for number, (seed, answer) in enumerate(zip(seeds, answers), start=1):
            features, wastes = answer
            all_features += features
            all_wastes += wastes
            all_seeds += [seed] * len(wastes)
            if number % 50 == 0 or number == len(seeds):
                print(f"{number} of {len(seeds)} walls", flush=True)
    return {
        # reshape keeps 28 columns even if there are no examples at all.
        "features": np.array(all_features, dtype=np.float32).reshape(
            -1, WASTE_FEATURE_COUNT
        ),
        "labels": np.array(all_wastes, dtype=np.float32),  # in units of energy
        "seeds": np.array(all_seeds, dtype=np.int32),
    }


def main():
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    DATA_FOLDER.mkdir(exist_ok=True)

    for name, seeds, position_count in GROUPS:
        print(f"Making the {name} data")
        data = make_waste_data(seeds, position_count, body, config)
        path = DATA_FOLDER / f"waste_{name}.npz"
        # As in practice_data.py, so that we notice if the data is out of date.
        np.savez(
            path,
            measurements=json.dumps(lengths_only(measurements)),
            config=json.dumps(asdict(config)),
            **data,
        )
        wastes = data["labels"]
        walls = len(np.unique(data["seeds"]))
        print(
            f"{name}: {len(wastes):,} examples from {walls} walls, "
            f"average waste {wastes.mean():.2f}, in {path}"
        )


if __name__ == "__main__":
    main()
