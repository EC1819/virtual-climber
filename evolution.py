"""Improve candidates over many generations. No drawing here."""

import json
import random
from dataclasses import dataclass

from attempt import Attempt, random_candidate, random_move, run_attempt
from rules import PositionCache


@dataclass(frozen=True)
class EvolutionConfig:
    generations: int
    population: int  # candidates in each generation
    elites: int  # best candidates copied unchanged
    parents: int  # best candidates that children are made from
    mutation_rate: float  # chance that a move is replaced by a random one


@dataclass(frozen=True)
class Generation:
    """The best candidate of one generation, and how its attempt went."""

    best_candidate: list
    best_attempt: Attempt


def load_evolution_config(path):
    with open(path, encoding="utf-8") as file:
        return EvolutionConfig(**json.load(file))


def crossover(first, second, cut):
    """The first `cut` moves of one parent, then the rest of the other."""
    return first[:cut] + second[cut:]


def mutate(candidate, rate, rng, wall):
    """Replace each move by a random one, with a chance of `rate`."""
    return [
        random_move(rng, wall) if rng.random() < rate else move for move in candidate
    ]


def next_generation(ranked, settings, rng, wall):
    """Make a new population from candidates sorted from best to worst."""
    # Elitism: the best few go on unchanged, so the best score cannot drop.
    population = ranked[: settings.elites]

    # Selection: only the best candidates can become parents.
    parents = ranked[: settings.parents]
    while len(population) < settings.population:
        first, second = rng.sample(parents, 2)  # two different places in the list
        cut = rng.randint(1, len(first) - 1)  # so both parents give at least one move
        child = crossover(first, second, cut)
        population.append(mutate(child, settings.mutation_rate, rng, wall))
    return population


def evolve(seed, settings, body, wall, config, cache=None):
    """Run evolution and return one Generation per generation, in order."""
    rng = random.Random(seed)
    if cache is None:
        cache = PositionCache(body, wall, config)

    population = [random_candidate(rng, wall) for _ in range(settings.population)]
    history = []
    for number in range(1, settings.generations + 1):
        results = [
            (candidate, run_attempt(candidate, body, wall, config, cache))
            for candidate in population
        ]
        results.sort(key=lambda result: result[1].score, reverse=True)
        history.append(Generation(*results[0]))

        if number < settings.generations:
            ranked = [candidate for candidate, _ in results]
            population = next_generation(ranked, settings, rng, wall)
    return history
