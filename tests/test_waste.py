import math
import random
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from attempt import FINISHED, Attempt
from compare_rules import best_waste_level, energy_when_both_finish, should_keep
from features import (
    WASTE_FEATURE_COUNT,
    describe_body,
    move_features,
    waste_features,
)
from network import MoveNetwork, WasteNetwork, load_network, predict_waste, save_network
from practice_data import practice_climbers
from random_wall import is_usable, make_random_wall
from rules import (
    ENERGY,
    LIMBS,
    Move,
    PositionCache,
    State,
    find_position,
    is_finished,
    legal_moves,
    start_state,
    try_move,
)
from solver import cheapest_finish, energy_needed, reachable_moves, wasted_energy
from test_rules import BODY, CONFIG, make_wall
from test_solver import IMPOSSIBLE, TINY_WALL
from train_network import Examples
from train_waste_network import errors, train_waste
from waste_data import make_waste_data, waste_examples

SEEDS = range(12)  # not in any of the three groups
ROUNDING = 1e-9


@pytest.fixture(scope="module")
def solved_walls():
    """(wall, moves_from, needed, cache) for the usable walls among the seeds.

    The cache saves time: the tests ask about the same body positions again.
    """
    solved = []
    for wall in [TINY_WALL, *(make_random_wall(seed) for seed in SEEDS)]:
        if is_usable(wall, BODY, CONFIG):
            cache = PositionCache(BODY, wall, CONFIG)
            moves_from = reachable_moves(BODY, wall, CONFIG, cache)
            solved.append((wall, moves_from, energy_needed(moves_from, wall), cache))
    return solved


def endless_start(wall):
    return replace(start_state(wall, CONFIG), energy=math.inf)


def test_best_move_wastes_0_and_no_move_wastes_less(solved_walls):
    positions = 0
    for wall, moves_from, needed, _ in solved_walls:
        for state in needed:
            if is_finished(state, wall):
                continue
            wastes = [
                wasted_energy(state, new_state, cost, needed)
                for _, new_state, cost in moves_from[state]
            ]
            assert min(wastes) == pytest.approx(0, abs=ROUNDING)
            assert min(wastes) >= -ROUNDING
            assert max(wastes) <= 30
            positions += 1
    assert positions > 1000


def test_energy_needed_from_the_start_matches_cheapest_finish(solved_walls):
    solvable = 0
    for wall, _, needed, cache in solved_walls:
        solution = cheapest_finish(BODY, wall, CONFIG, cache)
        start = endless_start(wall)
        if solution is None:
            assert start not in needed
        else:
            assert needed[start] == pytest.approx(solution.cost)
            solvable += 1
    assert 0 < solvable < len(solved_walls)  # both kinds of wall were checked


def test_energy_needed_from_other_positions_matches_cheapest_finish(solved_walls):
    rng = random.Random(0)
    for wall, moves_from, needed, cache in solved_walls:
        states = list(moves_from)
        for state in rng.sample(states, min(3, len(states))):
            # Search forward on the same wall, but starting from this position.
            # The holds are the same, so the cache is still right.
            start = {limb: getattr(state, limb) for limb in LIMBS}
            moved_start = replace(wall, start=start)
            solution = cheapest_finish(BODY, moved_start, CONFIG, cache)
            if solution is None:
                assert state not in needed
            else:
                assert needed[state] == pytest.approx(solution.cost)


def test_waste_on_the_tiny_wall_by_hand():
    # Every move costs 5, and both hands have to move once.
    flat_cost = replace(CONFIG, bend_cost=0)
    moves_from = reachable_moves(BODY, TINY_WALL, flat_cost)
    needed = energy_needed(moves_from, TINY_WALL)
    start = endless_start(TINY_WALL)
    assert needed[start] == 10

    wastes = {
        move: wasted_energy(start, new_state, cost, needed)
        for move, new_state, cost in moves_from[start]
    }
    assert wastes[Move("left_hand", 4)] == 0
    # Both hands on hold 3 is no closer to the finish, so its 5 is all waste.
    assert wastes[Move("left_hand", 3)] == 5


def test_waste_is_never_above_30():
    needed = {"before": 20.0, "near": 30.0, "far": 100.0}

    assert wasted_energy("before", "near", 7, needed) == 17
    assert wasted_energy("before", "far", 7, needed) == 30
    assert wasted_energy("before", "no way to the finish", 7, needed) == 30


def test_wall_without_a_finish_needs_nothing():
    assert energy_needed(reachable_moves(BODY, IMPOSSIBLE, CONFIG), IMPOSSIBLE) == {}


def test_28_numbers_worked_out_by_hand():
    wall = make_wall(
        {0: (90, 40), 1: (110, 40), 2: (80, 150), 3: (120, 150), 4: (100, 200), 5: (150, 290)}
    )
    wall = replace(wall, finish={"left_hand": 5, "right_hand": 5})
    state = State(left_hand=2, right_hand=3, left_foot=0, right_foot=1, energy=100)

    # A climber of 60 kg that can hold 45 kg with one hand: 45 / 60 = 0.75.
    climber = replace(BODY, weight=60, hand_strength=45)
    own_body = describe_body(climber, practiced_height=160.7)

    features = waste_features(state, Move("left_hand", 4), wall, (100, 100), own_body)

    # After the move the limbs are at (100, 200), (120, 150), (90, 40) and
    # (110, 40). Their average is (105, 107.5).
    after = [-0.05, 0.925, 0.15, 0.425, -0.15, -0.675, 0.05, -0.675]
    current = [-0.2, 0.5, 0.2, 0.5, -0.1, -0.6, 0.1, -0.6]  # from (100, 100)
    target = [0, 1]
    limb = [1, 0, 0, 0]
    strength = [0.75]
    finish_from_hips = [0.5, 1.9]  # (150, 290) from (100, 100)
    finish_from_target = [0.5, 0.9]  # (150, 290) from (100, 200)
    assert features == pytest.approx(
        after
        + current
        + target
        + limb
        + strength
        + finish_from_hips
        + finish_from_target
        + [0]
    )
    assert len(features) == WASTE_FEATURE_COUNT == 28

    to_finish = waste_features(state, Move("left_hand", 5), wall, (100, 100), own_body)
    assert to_finish[-5:] == pytest.approx([0.5, 1.9, 0, 0, 1])


def test_examples_are_all_working_moves_of_the_picked_positions():
    seed = 5  # a wall that both of its practice climbers can finish
    features, wastes = waste_examples(seed, 5, BODY, CONFIG)
    wall = make_random_wall(seed)
    rng = random.Random(seed)
    expected = []
    climbers = practice_climbers(seed, BODY)  # the same two as in the practice data
    for climber in climbers:
        needed_moves = reachable_moves(climber, wall, CONFIG)
        needed = energy_needed(needed_moves, wall)
        own_body = describe_body(climber, climber.height)

        # Pick the same positions again, and ask the rules themselves about each move.
        can_finish = [
            s for s in needed_moves if s in needed and not is_finished(s, wall)
        ]
        for state in rng.sample(can_finish, 5):
            position, _ = find_position(state, climber, wall, CONFIG)
            about = (wall, position.hip_center, own_body)
            for move in legal_moves(state, wall):
                if try_move(state, move, climber, wall, CONFIG).state is not None:
                    expected.append(move_features(state, move, *about))
    assert [numbers[:23] for numbers in features] == expected
    assert len({numbers[22] for numbers in features}) == 2  # both strengths
    assert len(wastes) == len(features)
    assert wastes.count(0) >= 2 * 5  # every position has a best move


def test_walls_without_a_finish_are_skipped():
    # next stops at the first wall that fits, and fails if there is none.
    seed = next(
        seed
        for seed in SEEDS
        if all(
            is_usable(make_random_wall(seed), climber, CONFIG)
            and cheapest_finish(climber, make_random_wall(seed), CONFIG) is None
            for climber in practice_climbers(seed, BODY)
        )
    )
    assert waste_examples(seed, 60, BODY, CONFIG) == ([], [])


def test_same_seed_gives_the_same_data():
    first = make_waste_data([1, 2], 4, BODY, CONFIG)
    second = make_waste_data([1, 2], 4, BODY, CONFIG)

    for name in ("features", "labels", "seeds"):
        np.testing.assert_array_equal(first[name], second[name])
    assert first["features"].shape == (len(first["labels"]), WASTE_FEATURE_COUNT)


def test_training_makes_the_loss_go_down():
    features, wastes = waste_examples(1, 20, BODY, CONFIG)
    examples = Examples(torch.tensor(features), torch.tensor(wastes).float())
    torch.manual_seed(0)
    network = WasteNetwork()
    before, _ = errors(predict_waste(network, examples.features), examples.labels)
    history = train_waste(network, examples)
    after, _ = errors(predict_waste(network, examples.features), examples.labels)

    assert len(history) == 15
    assert history[-1] < history[0]
    assert after < before


def test_errors_by_hand():
    assert errors(torch.tensor([1.0, 5.0]), torch.tensor([2.0, 2.0])) == (2, 5)


def test_saved_waste_network_gives_the_same_answers(tmp_path):
    path = tmp_path / "network.pt"
    network = WasteNetwork()
    save_network(path, network, {"height": 160}, asdict(CONFIG))
    loaded = load_network(path, {"height": 160}, asdict(CONFIG), WasteNetwork)

    features = torch.rand(6, WASTE_FEATURE_COUNT)
    assert torch.equal(loaded(features), network(features))
    with pytest.raises(RuntimeError):  # 28 inputs do not fit in the first network
        load_network(path, {"height": 160}, asdict(CONFIG), MoveNetwork)


def seeds_with(*finished_and_fell):
    return [{"finished": done, "fell": fell} for done, fell in finished_and_fell]


def test_best_level_uses_the_average_of_the_seeds():
    # 0.8 has the luckiest seed, but 0.9 is better on average.
    counts = {0.8: seeds_with((99, 0), (80, 0), (80, 0)), 0.9: seeds_with(*[(90, 5)] * 3)}
    assert best_waste_level(counts) == (0.9, 90)


def test_equal_levels_fewer_falls_then_the_higher_level():
    fewer_falls = {0.8: seeds_with((90, 1), (90, 2)), 0.9: seeds_with((90, 2), (90, 2))}
    assert best_waste_level(fewer_falls)[0] == 0.8
    all_equal = {0.9: seeds_with((90, 1)), 0.8: seeds_with((90, 1))}
    assert best_waste_level(all_equal)[0] == 0.9


def test_keep_only_if_better():
    assert should_keep(89.34, 89)
    assert not should_keep(89, 89)
    assert not should_keep(88.67, 89)


def test_energy_only_counts_walls_that_both_finished():
    def attempt(ending, energy):
        return Attempt(0, 0, ending, State(0, 0, 0, 0, energy), ())

    old = [attempt(FINISHED, 20), attempt(FINISHED, 90), attempt(ENERGY, 1)]
    new = [attempt(FINISHED, 30), attempt(ENERGY, 2), attempt(FINISHED, 80)]
    assert energy_when_both_finish(old, new) == (1, 20, 30)
    assert energy_when_both_finish(old[2:], new[2:]) == (0, None, None)
