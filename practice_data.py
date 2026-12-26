"""Make practice moves for the neural network, labeled by our rules."""

import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from body import Body, build_body, lengths_only, load_climber_measurements
from features import describe_body, move_features
from random_wall import TRAINING_SEEDS, VALIDATION_SEEDS, is_usable, make_random_wall
from rules import (
    Move,
    PositionCache,
    State,
    legal_moves,
    load_config,
    start_state,
    try_move,
)

PROJECT_FOLDER = Path(__file__).parent
DATA_FOLDER = PROJECT_FOLDER / "data"

CLIMBERS_PER_WALL = 2
MOVES_PER_CLIMBER = 1000
MOVES_PER_ROUND = 10
ROUNDS_BEFORE_RESTART = 30

# In kg
WEIGHTS = (40, 100)
HAND_STRENGTHS = (10, 50)


@dataclass(frozen=True)
class PracticeMove:
    climber: Body  # who tried it, because not everyone is equally strong
    state: State
    move: Move
    hip_center: tuple  # the hip midpoint before the move
    worked: bool


def practice_climbers(seed, body):
    """The climbers that practice on the wall of this seed."""
    # The wall is made with random.Random(seed). Using that again would give the
    # same random numbers, and the weight would depend on where the holds are.
    return random_climbers(f"practice climbers {seed}", body)


def random_climbers(text, body):
    """The climbers for one wall. The same text always gives the same climbers.

    They all have the lengths of this body, but their own weight and hand strength.
    """
    rng = random.Random(text)
    return [
        replace(
            body,
            weight=rng.uniform(*WEIGHTS),
            hand_strength=rng.uniform(*HAND_STRENGTHS),
        )
        for _ in range(CLIMBERS_PER_WALL)
    ]


def practice_moves(seed, body, config):
    """Let every practice climber try random moves on the wall of this seed.

    A climber that can't hold the start is skipped.
    """
    wall = make_random_wall(seed)
    rng = random.Random(seed)
    practiced = []
    for climber in practice_climbers(seed, body):
        if is_usable(wall, climber, config):
            practiced += climber_moves(wall, climber, config, rng)
    return practiced


def climber_moves(wall, climber, config, rng):
    """The random moves of one climber."""
    cache = PositionCache(climber, wall, config)
    # With endless energy, a move only fails because of reach, balance or strength.
    start = replace(start_state(wall, config), energy=math.inf)
    state = start
    rounds = 0  # since the climber was last at the start
    practiced = []

    while len(practiced) < MOVES_PER_CLIMBER:
        position, _ = cache.find_position(state)
        next_states = []
        for move in rng.sample(legal_moves(state, wall), MOVES_PER_ROUND):
            new_state = try_move(state, move, climber, wall, config, cache).state
            worked = new_state is not None
            practiced.append(
                PracticeMove(climber, state, move, position.hip_center, worked)
            )
            if worked:
                next_states.append(new_state)

        rounds += 1
        if next_states and rounds < ROUNDS_BEFORE_RESTART:
            state = rng.choice(next_states)
        else:
            state = start
            rounds = 0
    return practiced


def wall_examples(seed, body, config):
    """The features and labels of one wall's practice moves."""
    wall = make_random_wall(seed)
    practiced = practice_moves(seed, body, config)
    features = [
        move_features(
            example.state,
            example.move,
            wall,
            example.hip_center,
            describe_body(example.climber, body.height),
        )
        for example in practiced
    ]
    labels = [int(example.worked) for example in practiced]
    return features, labels


def make_data(seeds, body, config):
    """The examples of many walls, and the seed of the wall each came from."""
    all_features = []
    all_labels = []
    all_seeds = []
    for number, seed in enumerate(seeds, start=1):
        features, labels = wall_examples(seed, body, config)
        all_features += features
        all_labels += labels
        all_seeds += [seed] * len(labels)
        if number % 50 == 0 or number == len(seeds):
            print(f"{number} of {len(seeds)} walls", flush=True)
    return {
        "features": np.array(all_features, dtype=np.float32),
        "labels": np.array(all_labels, dtype=np.uint8),
        "seeds": np.array(all_seeds, dtype=np.int32),
    }


def main():
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    DATA_FOLDER.mkdir(exist_ok=True)

    for name, seeds in (("training", TRAINING_SEEDS), ("validation", VALIDATION_SEEDS)):
        print(f"Making the {name} data")
        data = make_data(seeds, body, config)
        path = DATA_FOLDER / f"{name}.npz"
        # The labels are only right for these body lengths and settings. Saving both
        # lets us notice later if the data is out of date.
        np.savez(
            path,
            measurements=json.dumps(lengths_only(measurements)),
            config=json.dumps(asdict(config)),
            **data,
        )
        labels = data["labels"]
        print(f"{name}: {len(labels)} examples, {labels.mean():.1%} worked, in {path}")


if __name__ == "__main__":
    main()
