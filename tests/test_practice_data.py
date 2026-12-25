from dataclasses import replace

import numpy as np
import pytest

import practice_data
from features import FEATURE_COUNT, OwnBody, describe_body, move_features
from practice_data import (
    make_data,
    practice_climbers,
    practice_moves,
    wall_examples,
)
from random_wall import TRAINING_SEEDS, make_random_wall
from rules import (
    Move,
    State,
    find_position,
    is_legal_move,
    legal_moves,
    start_state,
    try_move,
)
from test_rules import BODY, CONFIG, OWN_BODY, make_wall

SEED = 1  # not in any of the three groups. Both its climbers can hold the start.


def test_forgetting_a_part_of_own_body_is_an_error():
    with pytest.raises(TypeError):
        OwnBody(strength_ratio=0.5)
    with pytest.raises(TypeError):
        OwnBody(scale=1.0)


def test_23_numbers_worked_out_by_hand():
    wall = make_wall({0: (90, 40), 1: (110, 40), 2: (80, 150), 3: (120, 150), 4: (100, 200)})
    state = State(left_hand=2, right_hand=3, left_foot=0, right_foot=1, energy=100)

    # A climber of 60 kg that can hold 45 kg with one hand: 45 / 60 = 0.75.
    climber = replace(BODY, weight=60, hand_strength=45)
    own_body = describe_body(climber, practiced_height=160.7)

    features = move_features(state, Move("left_hand", 4), wall, (100, 100), own_body)

    # After the move the limbs are at (100, 200), (120, 150), (90, 40) and
    # (110, 40). Their average is (105, 107.5).
    after = [-0.05, 0.925, 0.15, 0.425, -0.15, -0.675, 0.05, -0.675]
    current = [-0.2, 0.5, 0.2, 0.5, -0.1, -0.6, 0.1, -0.6]  # from (100, 100)
    target = [0, 1]
    limb = [1, 0, 0, 0]
    strength = [0.75]
    assert features == pytest.approx(after + current + target + limb + strength)
    assert len(features) == FEATURE_COUNT == 23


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
            move_features(state, move, on_wall, position.hip_center, OWN_BODY)
            for move in legal_moves(state, on_wall)
        ]

    np.testing.assert_allclose(all_features(wall), all_features(shifted), atol=1e-12)


def test_same_seed_gives_the_same_two_climbers():
    climbers = practice_climbers(SEED, BODY)
    assert climbers == practice_climbers(SEED, BODY)
    assert len(climbers) == 2
    assert climbers[0] != climbers[1]
    assert climbers != practice_climbers(SEED + 1, BODY)

    for seed in TRAINING_SEEDS:
        for climber in practice_climbers(seed, BODY):
            assert 40 <= climber.weight <= 100
            assert 10 <= climber.hand_strength <= 50
            # Everything else is the same as my own body.
            own = {"weight": BODY.weight, "hand_strength": BODY.hand_strength}
            assert replace(climber, **own) == BODY


def test_weight_does_not_depend_on_where_the_holds_are():
    # Hold 0 is made with the wall's first random numbers.
    places = [make_random_wall(seed).holds[0][0] for seed in TRAINING_SEEDS]
    weights = [practice_climbers(seed, BODY)[0].weight for seed in TRAINING_SEEDS]
    # 1 or -1 would be a perfect link, and 0 is none. With 500 walls, luck alone
    # stays below 0.15.
    assert abs(np.corrcoef(places, weights)[0, 1]) < 0.15


def test_labels_match_try_move():
    wall = make_random_wall(SEED)
    practiced = practice_moves(SEED, BODY, CONFIG)
    features, labels = wall_examples(SEED, BODY, CONFIG)
    assert len(practiced) == len(features) == len(labels) == 2000
    assert set(labels) == {0, 1}
    # First all moves of one climber, then all moves of the other.
    first, second = practice_climbers(SEED, BODY)
    assert [example.climber for example in practiced] == [first] * 1000 + [second] * 1000

    checked = [*range(100), *range(1000, 1100)]  # 200 moves, 100 of each climber
    for index in checked:
        example, climber = practiced[index], practiced[index].climber
        assert is_legal_move(example.state, example.move)
        result = try_move(example.state, example.move, climber, wall, CONFIG)
        assert labels[index] == (result.state is not None)

        position, _ = find_position(example.state, climber, wall, CONFIG)
        own_body = OwnBody(climber.hand_strength / climber.weight, scale=1.0)
        assert features[index] == move_features(
            example.state, example.move, wall, position.hip_center, own_body
        )


def test_strength_changes_what_works():
    """The same moves, tried by the other climber, don't all end the same way."""
    wall = make_random_wall(SEED)
    first, second = practice_climbers(SEED, BODY)
    strong, weak = sorted(
        (first, second), key=lambda body: body.hand_strength / body.weight, reverse=True
    )
    different = 0
    for example in practice_moves(SEED, BODY, CONFIG):
        if example.climber == strong and example.worked:
            result = try_move(example.state, example.move, weak, wall, CONFIG)
            different += result.state is None
    assert different > 0


def test_a_climber_who_cannot_hold_the_start_is_skipped(monkeypatch):
    # Hands of 10 to 50 kg are nearly always enough for the start, so this climber
    # is weaker than any real one.
    able, _ = practice_climbers(SEED, BODY)
    too_weak = replace(able, hand_strength=1)
    monkeypatch.setattr(
        practice_data, "practice_climbers", lambda seed, body: [too_weak, able]
    )

    practiced = practice_moves(SEED, BODY, CONFIG)
    assert {example.climber for example in practiced} == {able}
    assert len(practiced) == 1000


def test_rounds_follow_the_recipe():
    wall = make_random_wall(SEED)
    practiced = practice_moves(SEED, BODY, CONFIG)[1000:]  # the second climber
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
    assert first["features"].shape == (4000, FEATURE_COUNT)
    assert list(first["seeds"]) == [SEED] * 2000 + [2] * 2000
    assert not np.array_equal(first["features"][:2000], first["features"][2000:])
