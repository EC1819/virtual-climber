"""Find the cheapest possible climb, and wasted energy, with Dijkstra's algorithm.

Each set of four holds is a point. Each move that works is a link between two
points, and its length is the energy the move costs. The best possible climb is
then the shortest path from the start to a finish.

cheapest_finish searches forward, from the start. energy_needed searches
backward, from every finish, which answers the question for all points at once.
"""

import heapq
import math
from dataclasses import dataclass, replace

from rules import (
    PositionCache,
    is_finished,
    legal_moves,
    move_cost,
    start_state,
    try_move,
)

MOST_WASTE = 30  # also used for a move after which the finish can't be reached


@dataclass(frozen=True)
class Solution:
    moves: tuple
    cost: float  # the energy all moves cost together
    fits_budget: bool  # whether the real starting energy is enough


def working_moves(state, body, wall, config, cache):
    """Every move that works from this state, as (move, new state, cost)."""
    for move in legal_moves(state, wall):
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


def reachable_moves(body, wall, config, cache=None):
    """Every state the climber can get to, with the moves that work from it.

    Energy is endless, as in cheapest_finish. The climb ends at a finish, so a
    finished state has no moves.
    """
    if cache is None:
        cache = PositionCache(body, wall, config)

    start = replace(start_state(wall, config), energy=math.inf)
    moves_from = {}  # state -> list of (move, new state, cost)
    found = {start}
    to_explore = [start]
    while to_explore:
        state = to_explore.pop()
        if is_finished(state, wall):
            moves_from[state] = []
            continue

        moves_from[state] = list(working_moves(state, body, wall, config, cache))
        for _, new_state, _ in moves_from[state]:
            if new_state not in found:
                found.add(new_state)
                to_explore.append(new_state)
    return moves_from


def energy_needed(moves_from, wall):
    """The least energy still needed to finish, for every state that can finish.

    moves_from comes from reachable_moves. States that cannot reach a finish are
    left out of the answer.
    """
    # Turn every link around: which states lead to this one, and at what cost?
    arrivals = {state: [] for state in moves_from}
    for state, moves in moves_from.items():
        for _, new_state, cost in moves:
            arrivals[new_state].append((state, cost))

    # Dijkstra again, but every finish is a starting point, and needs nothing.
    needed = {state: 0.0 for state in moves_from if is_finished(state, wall)}
    queue = [(0.0, number, state) for number, state in enumerate(needed)]
    counter = len(queue)  # only breaks ties, as in cheapest_finish
    handled = set()
    while queue:
        energy, _, state = heapq.heappop(queue)
        if state in handled:
            continue
        handled.add(state)

        for earlier_state, cost in arrivals[state]:
            new_energy = cost + energy
            if new_energy < needed.get(earlier_state, math.inf):
                needed[earlier_state] = new_energy
                heapq.heappush(queue, (new_energy, counter, earlier_state))
                counter += 1
    return needed


def wasted_energy(state, new_state, cost, needed):
    """How much more energy a move uses than the best move from the same state.

    needed comes from energy_needed, and must include the state.
    """
    if new_state not in needed:
        return MOST_WASTE
    return min(cost + needed[new_state] - needed[state], MOST_WASTE)
