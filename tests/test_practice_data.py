from dataclasses import replace

import numpy as np
import pytest

from features import FEATURE_COUNT, move_features
from practice_data import make_data, practice_moves, wall_examples
from random_wall import make_random_wall
from rules import (
    Move,
    State,
    find_position,
    is_legal_move,
    legal_moves,
    start_state,
    try_move,
)
from test_rules import BODY, CONFIG, make_wall

SEED = 1  # not in any of the three groups


def test_features_worked_out_by_hand():
    wall = make_wall({0: (90, 40), 1: (110, 40), 2: (80, 150), 3: (120, 150), 4: (100, 200)})
    state = State(left_hand=2, right_hand=3, left_foot=0, right_foot=1, energy=100)

    features = move_features(state, Move("left_hand", 4), wall, hip_center=(100, 100))

    # After the move the limbs are at (100, 200), (120, 150), (90, 40) and
    # (110, 40). Their average is (105, 107.5).
    after = [-0.05, 0.925, 0.15, 0.425, -0.15, -0.675, 0.05, -0.675]
    current = [-0.2, 0.5, 0.2, 0.5, -0.1, -0.6, 0.1, -0.6]  # from (100, 100)
    target = [0, 1]
    limb = [1, 0, 0, 0]
    assert features == pytest.approx(after + current + target + limb)
    assert len(features) == FEATURE_COUNT


def test_wall_shifted_sideways_gives_the_same_numbers():
    # 20 cm fits the 5 cm grid of body positions, and all holds stay far enough
    # from the edges for the body to have the same room.
    holds = {0: (70, 30), 1: (100, 30), 2: (70, 140), 3: (100, 140), 4: (85, 200), 5: (60, 90)}
    wall = make_wall(holds)
    shifted = make_wall({hold: (x + 20, y) for hold, (x, y) in holds.items()})
    state = State(2, 3, 0, 1, energy=100)

    def all_features(on_wall):
        position, _ = find_position(state, BODY, on_wall, CONFIG)
        return [
            move_features(state, move, on_wall, position.hip_center)
            for move in legal_moves(state, on_wall)
        ]

    np.testing.assert_allclose(all_features(wall), all_features(shifted), atol=1e-12)


def test_labels_match_try_move():
    wall = make_random_wall(SEED)
    practiced = practice_moves(SEED, BODY, CONFIG)
    features, labels = wall_examples(SEED, BODY, CONFIG)
    assert len(practiced) == len(features) == len(labels) == 1000
    assert set(labels) == {0, 1}

    for example, numbers, label in zip(practiced[:200], features, labels):
        assert is_legal_move(example.state, example.move)
        result = try_move(example.state, example.move, BODY, wall, CONFIG)
        assert label == (result.state is not None)

        position, _ = find_position(example.state, BODY, wall, CONFIG)
        assert numbers == move_features(
            example.state, example.move, wall, position.hip_center
        )


def test_rounds_follow_the_recipe():
    wall = make_random_wall(SEED)
    practiced = practice_moves(SEED, BODY, CONFIG)
    rounds = [practiced[i : i + 10] for i in range(0, 1000, 10)]

    def holds(state):
        return replace(state, energy=0)

    start = holds(start_state(wall, CONFIG))
    assert holds(rounds[0][0].state) == start
    since_start = 0
    for this_round, next_round in zip(rounds, rounds[1:]):
        assert len({example.move for example in this_round}) == 10
        assert len({example.state for example in this_round}) == 1

        since_start += 1
        reachable = {
            holds(replace(example.state, **{example.move.limb: example.move.hold}))
            for example in this_round
            if example.worked
        }
        next_state = holds(next_round[0].state)
        if not reachable or since_start == 30:
            assert next_state == start
            since_start = 0
        else:
            assert next_state in reachable


def test_same_seed_gives_the_same_data():
    first = make_data([SEED, 2], BODY, CONFIG)
    second = make_data([SEED, 2], BODY, CONFIG)

    for name in ("features", "labels", "seeds"):
        np.testing.assert_array_equal(first[name], second[name])
    assert first["features"].shape == (2000, FEATURE_COUNT)
    assert list(first["seeds"]) == [SEED] * 1000 + [2] * 1000
    assert not np.array_equal(first["features"][:1000], first["features"][1000:])
