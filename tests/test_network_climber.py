import random
from dataclasses import replace

import pytest
import torch

import network_climber
import rules
from attempt import FINISHED, OUT_OF_MOVES, run_attempt
from compare_climbers import best_level
from network import MoveNetwork
from network_climber import (
    NO_NEW_MOVES,
    Situation,
    choose_highest,
    climb,
    holds_after,
    network_chooser,
    peeking_chooser,
    random_chooser,
)
from practice_data import make_data
from random_wall import make_random_wall
from rules import LIMBS, Move, legal_moves, start_state
from test_rules import BODY, CONFIG, START, WALL
from train_network import Examples, train

SEEDS = range(12)  # not in any of the three groups


def holds_of(state):
    return tuple(getattr(state, limb) for limb in LIMBS)


@pytest.fixture(scope="module")
def network():
    """A network trained for a moment, so that climbs are more than one move."""
    data = make_data(range(100, 106), BODY, CONFIG)
    examples = Examples(
        torch.from_numpy(data["features"]), torch.from_numpy(data["labels"]).float()
    )
    torch.manual_seed(0)
    network = MoveNetwork()
    train(network, examples, examples)
    return network


class FakeNetwork:
    """Gives the chances we want, in the order of the moves."""

    def __init__(self, chances):
        self.chances = chances

    def __call__(self, features):
        assert len(features) == len(self.chances)
        return torch.logit(torch.tensor(self.chances))


def test_rules_never_judge_a_move_before_it_is_played(network, monkeypatch):
    tried = []  # one entry for every try_move call
    asked = []  # positions looked up outside try_move
    playing = False
    real_try_move = rules.try_move
    real_cache_lookup = rules.PositionCache.find_position
    real_find_position = rules.find_position

    def counting_try_move(state, move, *others):
        nonlocal playing
        tried.append((state, move))
        playing = True
        result = real_try_move(state, move, *others)
        playing = False
        return result

    def watched_cache_lookup(cache, state):
        if not playing:
            asked.append(holds_of(state))
        return real_cache_lookup(cache, state)

    def watched_find_position(state, *others):
        if not playing:
            asked.append(holds_of(state))
        return real_find_position(state, *others)

    monkeypatch.setattr(network_climber, "try_move", counting_try_move)
    monkeypatch.setattr(rules, "try_move", counting_try_move)
    monkeypatch.setattr(rules.PositionCache, "find_position", watched_cache_lookup)
    monkeypatch.setattr(rules, "find_position", watched_find_position)

    total_moves = 0
    for seed in SEEDS:
        tried.clear()
        asked.clear()
        attempt = climb(
            make_random_wall(seed), BODY, CONFIG, network_chooser(network, 0.9)
        )
        total_moves += len(attempt.moves)

        # Exactly one call per move played, for that move.
        assert [move for _, move in tried] == list(attempt.moves)
        # Apart from that, it only looked up positions it was really in.
        positions_it_was_in = {holds_of(state) for state, _ in tried}
        positions_it_was_in.add(holds_of(attempt.state))
        assert set(asked) <= positions_it_was_in
    assert total_moves > 2 * len(SEEDS)  # the climbs were long enough to matter


def test_never_returns_to_the_same_holds():
    longest = 0
    for seed in SEEDS:
        wall = make_random_wall(seed)
        # The peeking climber makes the longest climbs.
        attempt = climb(wall, BODY, CONFIG, peeking_chooser(wall, BODY, CONFIG))
        state = start_state(wall, CONFIG)
        visited = [holds_of(state)]
        for move in attempt.moves:
            visited.append(holds_after(state, move))
            state = replace(state, **{move.limb: move.hold})
        assert len(visited) == len(set(visited))
        longest = max(longest, len(visited))
    assert longest > 5


def test_climb_matches_run_attempt(network):
    choosers = [network_chooser(network, 0.9), choose_highest]
    for seed in SEEDS:
        wall = make_random_wall(seed)
        for choose in [*choosers, random_chooser(random.Random(seed))]:
            attempt = climb(wall, BODY, CONFIG, choose)
            again = run_attempt(attempt.moves, BODY, wall, CONFIG)
            if attempt.ending == NO_NEW_MOVES:
                assert again.ending == OUT_OF_MOVES
            else:
                assert attempt == again


def test_confidence_level_decides_which_moves_count():
    low, high, highest = Move("left_hand", 6), Move("left_hand", 9), Move("left_hand", 11)
    situation = Situation(WALL, START, (100, 110), [low, high, highest])

    def chosen(*chances):
        return network_chooser(FakeNetwork(chances), 0.9)(situation)

    assert chosen(0.99, 0.95, 0.5) == high  # the highest one above the level
    assert chosen(0.99, 0.6, 0.5) == low
    assert chosen(0.2, 0.3, 0.6) == highest  # none is sure enough: most likely
    assert chosen(0.6, 0.3, 0.2) == low


def test_hand_move_to_the_finish_comes_first():
    # The left hand is already high, so moving a foot gains more height.
    state = replace(START, left_hand=11, right_hand=10, left_foot=0)
    finish, foot_up = Move("left_hand", 12), Move("left_foot", 9)
    situation = Situation(WALL, state, (100, 200), [foot_up, finish])
    assert choose_highest(situation) == finish

    # A foot on the finish hold does not count as finishing.
    foot_on_finish, other_foot_up = Move("left_foot", 12), Move("left_foot", 13)
    situation = Situation(WALL, state, (100, 200), [other_foot_up, foot_on_finish])
    assert choose_highest(situation) == other_foot_up  # equally high: first one


def test_giving_up_ends_the_attempt():
    attempt = climb(WALL, BODY, CONFIG, lambda situation: None)

    assert attempt.ending == NO_NEW_MOVES
    assert attempt.moves == ()


def test_peeking_climber_can_finish_wall_1():
    attempt = climb(WALL, BODY, CONFIG, peeking_chooser(WALL, BODY, CONFIG))

    assert attempt.ending == FINISHED
    assert all(isinstance(move, Move) for move in attempt.moves)


def test_best_level_has_most_finishes_then_fewest_falls():
    counts = {
        0.5: {"finished": 5, "fell": 5},
        0.9: {"finished": 8, "fell": 3},
        0.95: {"finished": 8, "fell": 1},
        0.99: {"finished": 7, "fell": 0},
    }
    assert best_level(counts) == 0.95


def test_climbers_get_only_legal_moves():
    seen = []

    def choose(situation):
        seen.append(situation)
        return None

    climb(WALL, BODY, CONFIG, choose)
    assert seen[0].moves == legal_moves(START, WALL)
