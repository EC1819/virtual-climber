"""Play a whole list of moves and score it. No drawing here."""

from dataclasses import dataclass

from rules import (
    LIMBS,
    Move,
    State,
    holds_in_use,
    is_finished,
    is_legal_move,
    start_state,
    try_move,
)

CANDIDATE_LENGTH = 25  # moves in one candidate
FINISH_SCORE = 1000  # more than any height, so finishing always wins

# How an attempt can end, besides the fall reasons in rules.py.
FINISHED = "finished"
OUT_OF_MOVES = "out of moves"


@dataclass(frozen=True)
class Attempt:
    score: float
    best_height: float  # the highest average hold height reached
    ending: str  # FINISHED, OUT_OF_MOVES, or the reason for the fall
    state: State  # the last state on the wall
    moves: tuple  # the moves that were played, including one that ended in a fall


def random_move(rng, wall):
    return Move(rng.choice(LIMBS), rng.choice(list(wall.holds)))


def random_candidate(rng, wall):
    """A list of random moves. rng is a random.Random, so a seed can repeat it."""
    return [random_move(rng, wall) for _ in range(CANDIDATE_LENGTH)]


def average_hold_height(state, wall):
    heights = [wall.holds[hold][1] for hold in holds_in_use(state).values()]
    return sum(heights) / len(heights)


def run_attempt(candidate, body, wall, config, cache=None):
    """Play the moves in order until a fall, the finish, or the end of the list."""
    state = start_state(wall, config)
    best_height = average_hold_height(state, wall)
    played = []

    for move in candidate:
        if not is_legal_move(state, move):
            continue  # skipped, at no cost

        played.append(move)
        result = try_move(state, move, body, wall, config, cache)
        if result.fall_reason is not None:
            return Attempt(
                best_height, best_height, result.fall_reason, state, tuple(played)
            )

        state = result.state
        best_height = max(best_height, average_hold_height(state, wall))
        if is_finished(state, wall):
            score = FINISH_SCORE + state.energy
            return Attempt(score, best_height, FINISHED, state, tuple(played))

    return Attempt(best_height, best_height, OUT_OF_MOVES, state, tuple(played))
