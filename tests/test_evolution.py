import random

import pytest

from attempt import random_candidate
from evolution import EvolutionConfig, crossover, evolve, mutate, next_generation
from rules import PositionCache
from test_rules import BODY, CONFIG, WALL

SETTINGS = EvolutionConfig(
    generations=30, population=40, elites=3, parents=10, mutation_rate=0.08
)
CACHE = PositionCache(BODY, WALL, CONFIG)


def run(seed):
    return evolve(seed, SETTINGS, BODY, WALL, CONFIG, CACHE)


def random_population(seed):
    rng = random.Random(seed)
    return [random_candidate(rng, WALL) for _ in range(SETTINGS.population)]


def test_same_seed_gives_the_same_result():
    assert run(1) == run(1)
    assert run(1) != run(2)


@pytest.mark.parametrize("seed", range(5))
def test_best_score_never_goes_down(seed):
    scores = [generation.best_attempt.score for generation in run(seed)]

    assert len(scores) == SETTINGS.generations
    assert scores == sorted(scores)
    assert scores[-1] > scores[0]  # and it does improve


def test_new_candidates_still_have_25_moves():
    population = random_population(0)
    rng = random.Random(0)
    for _ in range(20):
        population = next_generation(population, SETTINGS, rng, WALL)
        assert len(population) == SETTINGS.population
        assert {len(candidate) for candidate in population} == {25}


def test_elites_are_copied_unchanged():
    population = random_population(0)
    new = next_generation(population, SETTINGS, random.Random(0), WALL)

    assert new[: SETTINGS.elites] == population[: SETTINGS.elites]


def test_crossover_joins_the_start_of_one_parent_to_the_end_of_the_other():
    assert crossover([1, 2, 3, 4], [5, 6, 7, 8], 1) == [1, 6, 7, 8]
    assert crossover([1, 2, 3, 4], [5, 6, 7, 8], 3) == [1, 2, 3, 8]


def test_mutation_rate():
    candidate = random_population(0)[0]

    assert mutate(candidate, 0, random.Random(0), WALL) == candidate
    assert mutate(candidate, 1, random.Random(0), WALL) != candidate
