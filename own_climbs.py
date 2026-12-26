"""Turn the climber's own climbs into practice examples. This is called DAgger.

The climber climbs with its own two networks. Afterwards, the rules and the solver
say what every move would have done in the situations it got into. The climber never
gets to know this during a climb. Nothing is trained or saved here.
"""

import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
import torch

from chosen_climber import build_climbers
from features import FEATURE_COUNT, WASTE_FEATURE_COUNT, describe_body, move_features
from network_climber import climb
from practice_data import random_climbers
from random_wall import is_usable, make_random_wall, own_climb_seeds
from rules import legal_moves
from solve_walls import WORKERS
from solver import energy_needed, reachable_moves
from waste_data import position_examples


@dataclass
class Examples:
    """What some climbs give, for both networks. It starts empty."""

    move_features: list = field(default_factory=list)
    worked: list = field(default_factory=list)  # 1 or 0, for the first network
    waste_features: list = field(default_factory=list)
    wastes: list = field(default_factory=list)  # in energy, for the energy network
    endings: list = field(default_factory=list)  # one for each climb


def own_climbers(round_number, seed, body):
    """The climbers for this wall in this round."""
    return random_climbers(f"own climbs, round {round_number}, wall {seed}", body)


def watch_climb(wall, climber, config, choose):
    """Make one normal climb. Returns the attempt and every situation in it.

    climb asks for a move before it plays it. So the last situation before a fall
    is there too.
    """
    situations = []

    def watched_choose(situation):
        situations.append(situation)
        return choose(situation)

    attempt = climb(wall, climber, config, watched_choose)
    return attempt, situations


def add_climb(examples, situations, wall, climber, config):
    """Add the examples of one climb, from the situations of watch_climb."""
    own_body = describe_body(climber, climber.height)  # it practices at its own height
    moves_from = reachable_moves(climber, wall, config)
    needed = energy_needed(moves_from, wall)

    for situation in situations:
        # The solver works with endless energy, so its states have that too.
        state = replace(situation.state, energy=math.inf)
        hip_center = situation.hip_center

        # Not situation.moves: that leaves out moves back to where it was before.
        working = {move for move, _, _ in moves_from[state]}
        for move in legal_moves(state, wall):
            examples.move_features.append(
                move_features(state, move, wall, hip_center, own_body)
            )
            examples.worked.append(int(move in working))

        if state in needed:  # otherwise the finish can't be reached from here
            features, wastes = position_examples(
                state, moves_from[state], needed, wall, hip_center, own_body
            )
            examples.waste_features += features
            examples.wastes += wastes


def wall_examples(seed, round_number, body, config, network, waste_network, climbing):
    """Let the climbers of this wall climb it, and return their examples.

    A climber that can't hold the start is skipped.
    """
    wall = make_random_wall(seed)
    examples = Examples()
    for climber in own_climbers(round_number, seed, body):
        if not is_usable(wall, climber, config):
            continue
        own_body = describe_body(climber, climber.height)
        choose = build_climbers(network, waste_network, climbing, own_body).chosen
        attempt, situations = watch_climb(wall, climber, config, choose)
        examples.endings.append(attempt.ending)
        add_climb(examples, situations, wall, climber, config)
    return examples


def climb_round(round_number, body, config, network, waste_network, climbing):
    """Climb all walls of a round, and return the examples for both networks.

    climbing is a dictionary with the settings of climbing.json. The answer has
    "moves" and "waste", with the same arrays as in the files of practice_data.py
    and waste_data.py, and "endings": how often each ending happened.
    """
    seeds = own_climb_seeds(round_number)
    make_examples = partial(
        wall_examples,
        round_number=round_number,
        body=body,
        config=config,
        network=network,
        waste_network=waste_network,
        climbing=climbing,
    )
    everything = Examples()
    move_seeds = []  # the wall that each example came from
    waste_seeds = []
    # As in waste_data.py. The initializer runs once in every new process: one thread
    # each is enough, because the processes already share the work.
    with ProcessPoolExecutor(
        max_workers=WORKERS, initializer=torch.set_num_threads, initargs=(1,)
    ) as executor:
        answers = executor.map(make_examples, seeds)
        for number, (seed, answer) in enumerate(zip(seeds, answers), start=1):
            everything.move_features += answer.move_features
            everything.worked += answer.worked
            everything.waste_features += answer.waste_features
            everything.wastes += answer.wastes
            everything.endings += answer.endings
            move_seeds += [seed] * len(answer.worked)
            waste_seeds += [seed] * len(answer.wastes)
            if number % 50 == 0 or number == len(seeds):
                print(f"{number} of {len(seeds)} walls", flush=True)

    # reshape keeps the right number of columns even if there are no examples.
    return {
        "moves": {
            "features": np.array(everything.move_features, dtype=np.float32).reshape(
                -1, FEATURE_COUNT
            ),
            "labels": np.array(everything.worked, dtype=np.uint8),
            "seeds": np.array(move_seeds, dtype=np.int32),
        },
        "waste": {
            "features": np.array(everything.waste_features, dtype=np.float32).reshape(
                -1, WASTE_FEATURE_COUNT
            ),
            "labels": np.array(everything.wastes, dtype=np.float32),
            "seeds": np.array(waste_seeds, dtype=np.int32),
        },
        "endings": Counter(everything.endings),
    }
