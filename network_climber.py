"""Climb a wall in one attempt, choosing one move at a time. No drawing here.

`climb` plays the moves. A "chooser" picks them: a function that gets a Situation
and returns one of its moves. Only the peeking chooser gets to know the rules.
"""

import math
from dataclasses import dataclass, replace

import torch

from attempt import FINISH_SCORE, FINISHED, Attempt, average_hold_height
from features import move_features, waste_features
from network import chance_works, predict_waste
from rules import (
    LIMBS,
    PositionCache,
    State,
    is_finished,
    legal_moves,
    start_state,
    try_move,
)
from wall import Wall

NO_NEW_MOVES = "no new moves"


@dataclass(frozen=True)
class Situation:
    """What the climber knows when it chooses a move."""

    wall: Wall
    state: State
    hip_center: tuple  # its own body position right now
    moves: list  # the moves it may choose from


def holds_after(state, move):
    """The four holds after a move, whether or not the move would work."""
    return tuple(
        move.hold if limb == move.limb else getattr(state, limb) for limb in LIMBS
    )


def highest_move(moves, situation):
    """The move that gains the most height. A hand move to the finish comes first.

    If moves are equally good, the first one in the list wins.
    """
    wall, state = situation.wall, situation.state

    def goodness(move):
        # wall.finish only has the hands, so a foot on that hold does not count.
        is_finish = wall.finish.get(move.limb) == move.hold
        old_height = wall.holds[getattr(state, move.limb)][1]
        return is_finish, wall.holds[move.hold][1] - old_height

    return max(moves, key=goodness)


def confident_moves(network, confidence_level, situation, own_body):
    """The moves the network is sure enough about.

    If there are none, only the move that is most likely to work.
    """
    wall, state, hip_center = situation.wall, situation.state, situation.hip_center
    moves = situation.moves
    features = [
        move_features(state, move, wall, hip_center, own_body) for move in moves
    ]
    chances = chance_works(network, torch.tensor(features)).tolist()
    confident = [
        move for move, chance in zip(moves, chances) if chance >= confidence_level
    ]
    return confident or [moves[chances.index(max(chances))]]


def network_chooser(network, confidence_level, own_body):
    """Choose the highest move that the network is sure enough about.

    own_body is what the climber knows about itself, as explained in features.py.
    """

    def choose(situation):
        moves = confident_moves(network, confidence_level, situation, own_body)
        return highest_move(moves, situation)

    return choose


def lowest_waste_chooser(network, waste_network, confidence_level, own_body):
    """Of the moves the first network is sure enough about, choose the one that
    wastes the least energy according to the second network.

    Both networks get the same own_body, which is explained in features.py.
    """

    def choose(situation):
        moves = confident_moves(network, confidence_level, situation, own_body)
        wall, state, hip_center = situation.wall, situation.state, situation.hip_center
        features = [
            waste_features(state, move, wall, hip_center, own_body) for move in moves
        ]
        wastes = predict_waste(waste_network, torch.tensor(features)).tolist()
        return moves[wastes.index(min(wastes))]

    return choose


def random_chooser(rng):
    """Baseline: any move. rng is a random.Random, so a seed can repeat it."""
    return lambda situation: rng.choice(situation.moves)


def choose_highest(situation):
    """Baseline: always the highest move, without asking whether it works."""
    return highest_move(situation.moves, situation)


def peeking_chooser(wall, body, config):
    """The highest move that really is safe. NOT a fair climber: it asks the rules.

    It shows how good the height rule is when it never makes a wrong prediction.
    Like the network, it does not know about energy.
    """
    cache = PositionCache(body, wall, config)

    def choose(situation):
        rested = replace(situation.state, energy=math.inf)
        safe = [
            move
            for move in situation.moves
            if try_move(rested, move, body, wall, config, cache).state is not None
        ]
        return highest_move(safe, situation) if safe else None

    return choose


def climb(wall, body, config, choose):
    """Make one attempt, and return it like run_attempt does.

    choose gets a Situation and returns a move, or None to give up. The rules
    judge a move only when it is played.
    """
    cache = PositionCache(body, wall, config)
    state = start_state(wall, config)
    best_height = average_hold_height(state, wall)
    visited = {tuple(getattr(state, limb) for limb in LIMBS)}
    played = []

    while True:
        new_moves = [
            move
            for move in legal_moves(state, wall)
            if holds_after(state, move) not in visited
        ]
        move = None
        if new_moves:
            position, _ = cache.find_position(state)
            move = choose(Situation(wall, state, position.hip_center, new_moves))
        if move is None:
            return Attempt(best_height, best_height, NO_NEW_MOVES, state, tuple(played))

        played.append(move)
        result = try_move(state, move, body, wall, config, cache)
        if result.fall_reason is not None:
            return Attempt(
                best_height, best_height, result.fall_reason, state, tuple(played)
            )

        visited.add(holds_after(state, move))
        state = result.state
        best_height = max(best_height, average_hold_height(state, wall))
        if is_finished(state, wall):
            score = FINISH_SCORE + state.energy
            return Attempt(score, best_height, FINISHED, state, tuple(played))
