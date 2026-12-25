"""The force on the hands, worked out by hand.

The climber is 160 cm tall, weighs 60 kg and can hold 30 kg with one hand. So the
body hangs 0.15 x 160 = 24 cm from the wall.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_rules
from body import build_body
from compare_climbers import count_endings
from game import fall_message
from rules import (
    BALANCE,
    ENERGY,
    REACH,
    STRENGTH,
    Move,
    Position,
    State,
    find_position,
    hand_effort,
    hand_force,
    holds_in_use,
    move_cost,
    try_move,
)
from test_rules import make_wall

BODY = build_body({"height": 160, "weight": 60, "hand_strength": 30})
CONFIG = replace(test_rules.CONFIG, effort_cost=5, crossing_cost=3)

# Holds 0 and 1 are for the feet, 2 and 3 for the hands.
HIGH_HANDS = make_wall({0: (90, 40), 1: (110, 40), 2: (85, 160), 3: (115, 160)})
LOW_HANDS = make_wall(
    {0: (90, 60), 1: (110, 60), 2: (85, 100), 3: (115, 100), 4: (85, 150)}
)
ALL_FOUR = State(left_hand=2, right_hand=3, left_foot=0, right_foot=1, energy=100)
ONE_HAND = replace(ALL_FOUR, left_hand=None)

# One foot, and the hands 80 cm above it on average. The right hand is 100 cm to
# the right of the foot.
ONE_FOOT_WALL = make_wall({0: (50, 60), 2: (110, 130), 3: (150, 150)})
ONE_FOOT = replace(ALL_FOUR, right_foot=None)


def force(state, hip_x, wall):
    return hand_force(holds_in_use(state), hip_x, BODY, wall, CONFIG)


def effort(state, hip_x, wall, body=BODY):
    return hand_effort(holds_in_use(state), hip_x, body, wall, CONFIG)


def test_hips_between_the_feet():
    # The hands are 120 cm above the feet: 24 / 120 = 0.2, and 0.2 x 60 = 12 kg.
    assert force(ALL_FOUR, 100, HIGH_HANDS) == pytest.approx(0.2)
    # Each hand holds 6 kg, and 6 / 30 = 0.2.
    assert effort(ALL_FOUR, 100, HIGH_HANDS) == pytest.approx(0.2)

    position, _ = find_position(ALL_FOUR, BODY, HIGH_HANDS, CONFIG)
    assert position.effort == pytest.approx(0.2)


def test_low_hands_are_too_much_for_one_hand():
    # The hands are 40 cm above the feet: 24 / 40 = 0.6, and 0.6 x 60 = 36 kg.
    assert force(ALL_FOUR, 100, LOW_HANDS) == pytest.approx(0.6)
    # Two hands hold 18 kg each: 18 / 30 = 0.6. One hand holds it all: 36 / 30.
    assert effort(ALL_FOUR, 100, LOW_HANDS) == pytest.approx(0.6)
    assert effort(ONE_HAND, 100, LOW_HANDS) == pytest.approx(1.2)

    assert find_position(ALL_FOUR, BODY, LOW_HANDS, CONFIG)[1] is None
    assert find_position(ONE_HAND, BODY, LOW_HANDS, CONFIG) == (None, STRENGTH)


def test_strength_counts_while_the_moving_limb_is_off_the_wall():
    higher = Move("left_hand", 4)
    result = try_move(ALL_FOUR, higher, BODY, LOW_HANDS, CONFIG)
    assert (result.state, result.fall_reason) == (None, STRENGTH)

    # The new position itself is fine. Only the other hand was too weak: 36 kg.
    moved = replace(ALL_FOUR, left_hand=4)
    assert find_position(moved, BODY, LOW_HANDS, CONFIG)[1] is None
    stronger = replace(BODY, hand_strength=37)
    assert try_move(ALL_FOUR, higher, stronger, LOW_HANDS, CONFIG).state is not None


def test_pull_and_lift_together():
    # pull = 24 / 80 = 0.3. The hips are 50 cm to the right of the foot, 10 of them
    # are free, and the furthest hand is at 100 cm: lift = (50 - 10) / 100 = 0.4.
    # Together: sqrt(0.09 + 0.16) = 0.5.
    assert force(ONE_FOOT, 100, ONE_FOOT_WALL) == pytest.approx(0.5)

    # The mirror image: every x becomes 200 - x, and left and right trade places.
    mirrored_wall = make_wall({0: (150, 60), 2: (50, 150), 3: (90, 130)})
    mirrored = replace(ALL_FOUR, left_foot=None, right_foot=0)
    assert force(mirrored, 100, mirrored_wall) == pytest.approx(0.5)


def test_lift_starts_past_the_margin_and_ends_at_1():
    # The foot is at 50 and the furthest hand at 150, both plus 10 cm of margin.
    only_pull = pytest.approx(0.3)
    assert force(ONE_FOOT, 40, ONE_FOOT_WALL) == only_pull
    assert force(ONE_FOOT, 60, ONE_FOOT_WALL) == only_pull
    assert force(ONE_FOOT, 61, ONE_FOOT_WALL) > 0.3
    # sqrt(0.3 x 0.3 + 1 x 1) = 1.044
    assert force(ONE_FOOT, 160, ONE_FOOT_WALL) == pytest.approx(1.044, abs=0.001)


def test_no_lift_if_no_hand_is_further_out_than_the_feet():
    # HIGH_HANDS, but with the feet outside the hands.
    wall = make_wall({0: (70, 40), 1: (130, 40), 2: (85, 160), 3: (115, 160)})
    for hip_x in (55, 100, 145):
        assert force(ALL_FOUR, hip_x, wall) == pytest.approx(0.2)


def test_the_most_pull_is_the_whole_weight():
    # 24 / 20 would be 1.2.
    close = make_wall({0: (90, 60), 1: (110, 60), 2: (85, 80), 3: (115, 80)})
    assert force(ALL_FOUR, 100, close) == 1

    for hand_y in (60, 30):  # as high as the feet, and below them
        wall = make_wall({0: (90, 60), 1: (110, 60), 2: (85, hand_y), 3: (115, hand_y)})
        assert force(ALL_FOUR, 100, wall) == 1


def test_without_feet_the_hands_carry_everything():
    hanging = replace(ALL_FOUR, left_foot=None, right_foot=None)
    assert force(hanging, 100, HIGH_HANDS) == 1
    # 30 kg in each hand is exactly what they can hold.
    assert find_position(hanging, BODY, HIGH_HANDS, CONFIG)[0].effort == 1

    weaker = replace(BODY, hand_strength=29.9)
    assert find_position(hanging, weaker, HIGH_HANDS, CONFIG) == (None, STRENGTH)


def test_too_weak_for_the_best_position_but_not_for_every_position():
    # The middle of the holds is at (80 + 120 + 140) / 3 = 113. Strong centering
    # puts the hips at 115, the closest grid point. There the lift is
    # (115 - 80 - 10) / 60 = 0.417 and the pull 24 / 140 = 0.171: together 0.451.
    # That is 27 kg, or 13.5 kg in each hand.
    wall = make_wall({0: (80, 40), 2: (120, 180), 3: (140, 180)})
    centered = replace(CONFIG, centering_distance=1)
    position, _ = find_position(ONE_FOOT, BODY, wall, centered)
    assert position.hip_center[0] == 115
    assert position.effort == pytest.approx(13.5 / 30, abs=0.001)

    # Hands that can hold 10 kg allow a force of 20 / 60 = 0.333. So the lift can
    # be sqrt(0.333^2 - 0.171^2) = 0.286, which is 90 + 0.286 x 60 = 107.
    weak = replace(BODY, hand_strength=10)
    position, _ = find_position(ONE_FOOT, weak, wall, centered)
    assert position.hip_center[0] == 105
    assert position.effort <= 1


def test_effort_weight_looks_for_light_hands():
    wall = make_wall({0: (80, 40), 2: (120, 180), 3: (140, 180)})
    careless = replace(CONFIG, effort_weight=0)
    careful = replace(CONFIG, effort_weight=5)

    heavy, _ = find_position(ONE_FOOT, BODY, wall, careless)
    light, _ = find_position(ONE_FOOT, BODY, wall, careful)
    assert light.effort < heavy.effort


def test_strength_is_checked_after_reach_and_balance():
    too_weak = replace(BODY, hand_strength=0.001)
    assert find_position(ALL_FOUR, too_weak, HIGH_HANDS, CONFIG) == (None, STRENGTH)

    far = make_wall({**HIGH_HANDS.holds, 3: (115, 330)})
    assert find_position(ALL_FOUR, too_weak, far, CONFIG) == (None, REACH)

    # The one-column wall of test_unbalanced_position in test_rules.py.
    column = make_wall({0: (98, 20), 2: (98, 215)})
    state = State(2, None, 0, None, energy=100)
    too_weak = replace(test_rules.BODY, hand_strength=0.001)
    assert find_position(state, too_weak, column, CONFIG) == (None, BALANCE)


def test_twice_the_weight_with_twice_the_strength_changes_nothing():
    twice = replace(BODY, weight=120, hand_strength=60)
    for wall in (HIGH_HANDS, LOW_HANDS):
        for state in (ALL_FOUR, ONE_HAND, replace(ALL_FOUR, right_foot=None)):
            expected = find_position(state, BODY, wall, CONFIG)
            assert find_position(state, twice, wall, CONFIG) == expected


def test_crossed_pairs():
    def crossed(state):
        return find_position(state, BODY, HIGH_HANDS, CONFIG)[0].crossed_pairs

    assert crossed(ALL_FOUR) == 0
    assert crossed(State(3, 2, 0, 1, 100)) == 1  # hands
    assert crossed(State(2, 3, 1, 0, 100)) == 1  # feet
    assert crossed(State(3, 2, 1, 0, 100)) == 2
    assert crossed(State(3, 3, 0, 1, 100)) == 0  # both hands on one hold
    assert crossed(State(3, None, 0, 1, 100)) == 0  # there is no pair of hands


def test_cost_of_a_move():
    # 5 for the move, 10 x 0.4 for the bend, 5 x 0.2 for the effort.
    straight = Position((100, 100), bend=0.4, effort=0.2, crossed_pairs=0)
    assert move_cost(straight, CONFIG) == pytest.approx(10)
    # And 3 for each crossed pair.
    assert move_cost(replace(straight, crossed_pairs=1), CONFIG) == pytest.approx(13)
    assert move_cost(replace(straight, crossed_pairs=2), CONFIG) == pytest.approx(16)


def test_a_crossing_move_costs_3_more_energy():
    wall = make_wall({**HIGH_HANDS.holds, 4: (125, 160)})
    free = replace(CONFIG, crossing_cost=0)
    crossing = Move("left_hand", 4)  # the right hand is at 115

    paid = try_move(ALL_FOUR, crossing, BODY, wall, CONFIG).state.energy
    unpaid = try_move(ALL_FOUR, crossing, BODY, wall, free).state.energy
    assert unpaid - paid == pytest.approx(3)


def test_all_three_falls_are_counted():
    endings = (REACH, BALANCE, STRENGTH, ENERGY)
    counts = count_endings(SimpleNamespace(ending=ending) for ending in endings)
    assert (counts["fell"], counts["no energy"]) == (3, 1)


def test_message_after_the_fall():
    assert fall_message(Move("left_hand", 4), STRENGTH) == (
        "Fell: strength. The hands cannot hold that much weight. "
        "Tried: left hand to hold 4."
    )
