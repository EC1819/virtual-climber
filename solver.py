"""Find the cheapest possible climb with Dijkstra's algorithm.

Each set of four holds is a point. Each move that works is a link between two
points, and its length is the energy the move costs. The best possible climb is
then the shortest path from the start to a finish.
"""

import heapq
import math
from dataclasses import dataclass, replace

from rules import (
    LIMBS,
    Move,
    PositionCache,
    is_finished,
    is_legal_move,
    move_cost,
    start_state,
    try_move,
)


@dataclass(frozen=True)
class Solution:
    moves: tuple
    cost: float  # the energy all moves cost together
    fits_budget: bool  # whether the real starting energy is enough


def working_moves(state, body, wall, config, cache):
    """Every move that works from this state, as (move, new state, cost)."""
    for limb in LIMBS:
        for hold in wall.holds:
            move = Move(limb, hold)
            if not is_legal_move(state, move):
                continue
            new_state = try_move(state, move, body, wall, config, cache).state
            if new_state is not None:
                position, _ = cache.find_position(new_state)
                yield move, new_state, move_cost(position, config)


def cheapest_finish(body, wall, config, cache=None):
    """The finish that costs the least energy, or None if no finish exists."""
    if cache is None:
        cache = PositionCache(body, wall, config)

    # With endless energy, energy is the same in every state. So two states are
    # equal exactly when the four holds are equal.
    start = replace(start_state(wall, config), energy=math.inf)
    lowest_cost = {start: 0.0}  # the cheapest way found so far to each state
    arrived_by = {}  # state -> (state before it, move), to rebuild the route
    handled = set()

    # The queue always gives us its cheapest entry. The counter only breaks ties,
    # because Python cannot compare two states.
    queue = [(0.0, 0, start)]
    counter = 1
    while queue:
        cost, _, state = heapq.heappop(queue)
        if state in handled:
            continue  # an older, more expensive entry
        handled.add(state)

        # Everything still in the queue costs at least this much, and moves never
        # give energy back. So the first finish we take out is the cheapest.
        if is_finished(state, wall):
            moves = rebuild_moves(state, arrived_by)
            return Solution(moves, cost, cost <= config.starting_energy)

        for move, new_state, extra in working_moves(state, body, wall, config, cache):
            new_cost = cost + extra
            if new_cost < lowest_cost.get(new_state, math.inf):
                lowest_cost[new_state] = new_cost
                arrived_by[new_state] = (state, move)
                heapq.heappush(queue, (new_cost, counter, new_state))
                counter += 1

    return None  # every state we can get to was handled, and none is a finish


def rebuild_moves(state, arrived_by):
    """Walk back from the finish to the start, then turn the moves around."""
    moves = []
    while state in arrived_by:
        state, move = arrived_by[state]
        moves.append(move)
    return tuple(reversed(moves))
