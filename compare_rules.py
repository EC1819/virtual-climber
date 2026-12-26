"""Decide whether the second network is good enough to keep.

The old rule plays the highest move the first network is sure about. The new rule
plays the one with the lowest predicted waste. Both get one attempt on every
validation wall that can be climbed.

The decision was fixed before seeing any results:
- For each confidence level, average the finishes over the three seeds, and take
  the best level. If equal: fewer falls, then the higher level.
- Keep the new network only if that average is higher than the old rule's finishes.
- If it is kept, use seed 0, even if another seed did better.

This is about the networks of round 0. So climbing.json always starts again at round
0, without the levels of later rounds.
"""

import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from attempt import FINISHED
from body import build_body, load_climber_measurements
from compare_climbers import CLIMBING_CONFIG, climbable_walls, count_endings
from features import describe_body
from network import OutOfDateError, WasteNetwork, load_network
from network_climber import climb, lowest_waste_chooser, network_chooser
from rules import load_config
from train_waste_network import WASTE_NETWORK_SEEDS, waste_network_path

PROJECT_FOLDER = Path(__file__).parent
CONFIDENCE_LEVELS = (0.8, 0.9, 0.95, 0.98)
SEED_TO_KEEP = 0


def average(numbers):
    numbers = list(numbers)
    return sum(numbers) / len(numbers)


def best_waste_level(counts_by_level):
    """The level with the most finishes on average, and that average.

    counts_by_level maps each level to a list with the counts of every seed.
    """

    def goodness(level):
        counts = counts_by_level[level]
        finished = average(count["finished"] for count in counts)
        fell = average(count["fell"] for count in counts)
        return finished, -fell, level

    level = max(counts_by_level, key=goodness)
    return level, goodness(level)[0]


def should_keep(average_finished, old_finished):
    """Only a real improvement counts. Equal means drop."""
    return average_finished > old_finished


def energy_when_both_finish(old_attempts, new_attempts):
    """How many walls both rules finished, and the average energy each had left."""
    both = [
        (old.state.energy, new.state.energy)
        for old, new in zip(old_attempts, new_attempts)
        if old.ending == new.ending == FINISHED
    ]
    if not both:
        return 0, None, None
    return len(both), average(old for old, _ in both), average(new for _, new in both)


def print_table(old_level, old_attempts, new_attempts):
    """new_attempts maps (level, seed) to the attempts of the new rule."""
    print(f"\n{'':22}{'':>9}{'':>6}{'':>11}{'':>14}{'walls both finished':>32}")
    print(
        f"{'':22}{'finished':>9}{'fell':>6}{'no energy':>11}{'no new moves':>14}"
        f"{'walls':>8}{'old energy':>12}{'new energy':>12}"
    )

    def row(name, attempts):
        counts = count_endings(attempts)
        return (
            f"{name:22}{counts['finished']:9}{counts['fell']:6}"
            f"{counts['no energy']:11}{counts['no new moves']:14}"
        )

    print(row(f"old rule, {old_level}", old_attempts))
    for (level, seed), attempts in new_attempts.items():
        walls, old_energy, new_energy = energy_when_both_finish(old_attempts, attempts)
        text = row(f"new rule, {level}, seed {seed}", attempts)
        if walls:
            text += f"{walls:8}{old_energy:12.2f}{new_energy:12.2f}"
        print(text)


def main():
    torch.set_num_threads(1)
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    settings = asdict(config)
    try:
        walls = climbable_walls(measurements, settings).values()
        network = load_network(
            PROJECT_FOLDER / "models" / "move_network.pt", measurements, settings
        )
        waste_networks = {
            seed: load_network(
                waste_network_path(seed), measurements, settings, WasteNetwork
            )
            for seed in WASTE_NETWORK_SEEDS
        }
        with open(CLIMBING_CONFIG, encoding="utf-8") as file:
            old_level = json.load(file)["confidence_level"]
    except FileNotFoundError as error:
        sys.exit(
            f"{error.filename} is missing. Run compare_climbers.py, waste_data.py "
            "and train_waste_network.py first."
        )
    except OutOfDateError as error:
        sys.exit(str(error))

    def climb_all(choose):
        return [climb(wall, body, config, choose) for wall in walls]

    own_body = describe_body(body, measurements["height"])
    print(f"\n{len(walls)} climbable validation walls, one attempt each")
    old_attempts = climb_all(network_chooser(network, old_level, own_body))
    new_attempts = {
        (level, seed): climb_all(
            lowest_waste_chooser(network, waste_network, level, own_body)
        )
        for level in CONFIDENCE_LEVELS
        for seed, waste_network in waste_networks.items()
    }
    print_table(old_level, old_attempts, new_attempts)

    counts_by_level = {
        level: [
            count_endings(new_attempts[level, seed]) for seed in WASTE_NETWORK_SEEDS
        ]
        for level in CONFIDENCE_LEVELS
    }
    print("\nAverage finishes over the three seeds")
    for level, counts in counts_by_level.items():
        print(f"level {level}: {average(count['finished'] for count in counts):.2f}")

    old_finished = count_endings(old_attempts)["finished"]
    level, average_finished = best_waste_level(counts_by_level)
    keep = should_keep(average_finished, old_finished)
    print(f"\nBest level of the new rule: {level}, {average_finished:.2f} finishes")
    print(f"Old rule: {old_finished} finishes")
    print(f"Decision: {f'KEEP, with seed {SEED_TO_KEEP}' if keep else 'DROP'}")

    decision = {
        "confidence_level": old_level,  # of the old rule
        "use_waste_network": keep,
        "round": 0,
        "waste_confidence_levels": [level],  # one for each round
    }
    with open(CLIMBING_CONFIG, "w", encoding="utf-8") as file:
        json.dump(decision, file, indent=2)
        file.write("\n")
    print(f"Saved in {CLIMBING_CONFIG.name}")


if __name__ == "__main__":
    main()
