"""Choose the best round of practice, on the validation walls.

The climbers have the five strengths of compare_strengths.py. Each one gets one
attempt on every validation wall that it can climb. Every climb counts the same.

The way to choose was fixed before seeing any results:
- The best level of a round has the most finishes, as the average of the three energy
  networks. If equal: fewer falls, then the higher level.
- The best round has the most finishes at its best level. If equal, the earliest
  round. So round 0 stays if practice didn't help.
- Seed 0 is used, even if another seed did better.

The round and the best level of every round are saved in climbing.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import torch

from attempt import FINISHED
from body import build_body, lengths_only, load_climber_measurements
from chosen_climber import load_climbing_settings, network_paths
from compare_climbers import CLIMBING_CONFIG, count_endings
from compare_rules import average, best_waste_level
from compare_strengths import STRENGTHS
from comparison import PROJECT_FOLDER, load_solved
from features import describe_body
from network import OutOfDateError, WasteNetwork, load_network
from network_climber import climb, lowest_waste_chooser
from practice_rounds import ROUNDS
from random_wall import make_random_wall
from rules import BALANCE, REACH, STRENGTH, load_config
from solve_walls import WORKERS
from train_network import move_network_path
from train_waste_network import WASTE_NETWORK_SEEDS, waste_network_path

CONFIDENCE_LEVELS = (0.8, 0.9, 0.95)

# The climber of the two lists at the end. Its hands hold half of its weight, so it
# can climb the same walls as the climber with a strength of 50%.
LIST_CLIMBER = {"weight": 60, "hand_strength": 30}
LIST_PERCENT = 50


def climb_all(paths, levels, bodies, measurements, config):
    """Climb with the two networks in these files, at each of these levels.

    bodies is a list of (body, wall seeds). Returns the attempts of each level, in the
    order of the bodies and their walls. This can run in its own process.
    """
    move_path, waste_path = paths
    settings = asdict(config)
    network = load_network(move_path, measurements, settings)
    waste_network = load_network(waste_path, measurements, settings, WasteNetwork)
    attempts = {level: [] for level in levels}
    for body, seeds in bodies:
        walls = [make_random_wall(seed) for seed in seeds]
        own_body = describe_body(body, measurements["height"])
        for level in levels:
            choose = lowest_waste_chooser(network, waste_network, level, own_body)
            attempts[level] += [climb(wall, body, config, choose) for wall in walls]
    return attempts


def compare(rounds, bodies, measurements, config):
    """Climb with every round, level and seed.

    Returns the counts of the endings as counts[round][level], with one item for each
    seed of the energy network.
    """
    counts = {number: {level: [] for level in CONFIDENCE_LEVELS} for number in rounds}
    with ProcessPoolExecutor(
        max_workers=WORKERS, initializer=torch.set_num_threads, initargs=(1,)
    ) as executor:
        jobs = {}
        for number in rounds:
            for seed in WASTE_NETWORK_SEEDS:
                paths = move_network_path(number), waste_network_path(seed, number)
                jobs[number, seed] = executor.submit(
                    climb_all, paths, CONFIDENCE_LEVELS, bodies, measurements, config
                )
        for (number, seed), job in jobs.items():
            for level, attempts in job.result().items():
                counts[number][level].append(count_endings(attempts))
            print(f"round {number}, seed {seed} is done", flush=True)
    return counts


def choose_round(counts):
    """The best round, and the best level of every round, for these counts."""
    best = {number: best_waste_level(counts[number]) for number in sorted(counts)}
    # max keeps the first one if there are more, so the earliest round.
    chosen = max(best, key=lambda number: best[number][1])
    return chosen, [level for level, _ in best.values()]


def print_table(counts, chosen, levels):
    print("\nAverage of the three energy networks")
    print(
        f"{'round':>5}{'level':>7}{'finished':>10}{'fell':>8}{'no energy':>11}"
        f"{'no new moves':>14}"
    )
    for number, by_level in counts.items():
        for level, by_seed in by_level.items():
            finished, fell, no_energy, no_moves = (
                average(count[name] for count in by_seed)
                for name in ("finished", "fell", "no energy", "no new moves")
            )
            note = ""
            if level == levels[number]:
                note = "  chosen" if number == chosen else "  best of its round"
            print(
                f"{number:5}{level:7}{finished:10.2f}{fell:8.2f}{no_energy:11.2f}"
                f"{no_moves:14.2f}{note}"
            )


def save_choice(chosen, levels):
    """Change only the round and the levels in climbing.json."""
    climbing = load_climbing_settings()
    climbing["round"] = chosen
    climbing["waste_confidence_levels"] = levels
    with open(CLIMBING_CONFIG, "w", encoding="utf-8") as file:
        json.dump(climbing, file, indent=2)
        file.write("\n")


def changed_walls(before, after):
    """Walls that went from a fall to a finish, and walls the other way around.

    before and after map each wall seed to an ending. Running out of energy is not
    counted as a fall here, as in the table.
    """
    falls = (REACH, BALANCE, STRENGTH)
    better = [s for s in before if before[s] in falls and after[s] == FINISHED]
    worse = [s for s in before if before[s] == FINISHED and after[s] in falls]
    return better, worse


def print_changed_walls(chosen, levels, seeds, measurements, config):
    """The two lists for LIST_CLIMBER, with the climbers as they are now saved."""
    if chosen == 0:
        print("\nRound 0 is the chosen round, so there are no other climbs to compare.")
        return
    body = build_body({**measurements, **LIST_CLIMBER})
    endings = {}
    for number in (0, chosen):
        level = levels[number]
        attempts = climb_all(
            network_paths(number), [level], [(body, seeds)], measurements, config
        )[level]
        endings[number] = dict(zip(seeds, (attempt.ending for attempt in attempts)))

    better, worse = changed_walls(endings[0], endings[chosen])
    print(
        f"\nA climber of {LIST_CLIMBER['weight']} kg and "
        f"{LIST_CLIMBER['hand_strength']} kg per hand, on {len(seeds)} walls"
    )
    print(f"Falls in round 0, finishes in round {chosen} ({len(better)}): {better}")
    print(f"Finishes in round 0, falls in round {chosen} ({len(worse)}): {worse}")


def load_climbable_walls(measurements, settings):
    """The seeds of the validation walls that each strength can climb."""
    solved = load_solved(STRENGTHS.validation_file, measurements, settings)
    if not set(STRENGTHS.values) <= set(solved):
        sys.exit(
            f"{STRENGTHS.validation_file.name} is missing or not complete. "
            "Run compare_strengths.py first."
        )
    return {
        percent: [answer["seed"] for answer in solved[percent] if answer["climbable"]]
        for percent in STRENGTHS.values
    }


def main():
    torch.set_num_threads(1)
    # My own weight and strength are not used, as in compare_strengths.py.
    measurements = lengths_only(load_climber_measurements(PROJECT_FOLDER))
    config = load_config(PROJECT_FOLDER / "config.json")
    try:
        seeds = load_climbable_walls(measurements, asdict(config))
        bodies = [
            (STRENGTHS.make_body(measurements, percent), seeds[percent])
            for percent in STRENGTHS.values
        ]
        print(f"{sum(len(walls) for _, walls in bodies)} climbs for every combination")
        counts = compare(range(ROUNDS + 1), bodies, measurements, config)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. Run practice_rounds.py first.")
    except OutOfDateError as error:
        sys.exit(str(error))

    chosen, levels = choose_round(counts)
    print_table(counts, chosen, levels)
    save_choice(chosen, levels)
    print(f"\nChosen: round {chosen}, level {levels[chosen]}")
    print(f"Saved in {CLIMBING_CONFIG.name}, with the best level of every round")
    print_changed_walls(chosen, levels, seeds[LIST_PERCENT], measurements, config)


if __name__ == "__main__":
    main()
