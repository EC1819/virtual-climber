"""Let the climber practice in rounds.

In every round, the climber of the round before climbs new walls. The rules and the
solver label its examples (see own_climbs.py), and they are added to all examples so
far. Then new networks are trained from the beginning on everything together.

Round 0 is the climber that only had random practice. Its files are never changed.
climbing.json isn't changed either, so this doesn't decide which round climbs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from body import build_body, load_climber_measurements
from chosen_climber import load_climbing_settings, network_paths
from network import OutOfDateError, WasteNetwork, load_network, save_network
from own_climbs import climb_round
from rules import load_config
from train_network import (
    Examples,
    load_examples,
    models_folder,
    move_network_path,
    train_move_network,
)
from train_waste_network import (
    WASTE_NETWORK_SEEDS,
    train_energy_network,
    waste_network_path,
)

PROJECT_FOLDER = Path(__file__).parent
ROUNDS = 3


def add_examples(examples, data):
    """All examples together. data has arrays, as climb_round gives them."""
    return Examples(
        torch.cat([examples.features, torch.from_numpy(data["features"])]),
        torch.cat([examples.labels, torch.from_numpy(data["labels"]).float()]),
    )


def save_move_network(path, training, validation, measurements, settings):
    """Train and save the first network. Runs in its own process."""
    torch.set_num_threads(1)  # always gives the same result
    network, _ = train_move_network(training, validation)
    save_network(path, network, measurements, settings)


def save_energy_network(path, seed, training, measurements, settings):
    """Train and save the energy network of one seed. Runs in its own process."""
    torch.set_num_threads(1)
    network = train_energy_network(seed, training)
    save_network(path, network, measurements, settings)


def train_round(round_number, moves, validation, wastes, measurements, settings):
    """Train the four networks of a round at the same time, and save them.

    moves and wastes are all examples so far, for the two kinds of network.
    validation is only used to print how good the first network is.
    """
    models_folder(round_number).mkdir(parents=True, exist_ok=True)
    about = (measurements, settings)
    with ProcessPoolExecutor(max_workers=1 + len(WASTE_NETWORK_SEEDS)) as executor:
        # The paths are made here, so the other processes only have to use them.
        jobs = [
            executor.submit(
                save_move_network,
                move_network_path(round_number),
                moves,
                validation,
                *about,
            )
        ]
        for seed in WASTE_NETWORK_SEEDS:
            path = waste_network_path(seed, round_number)
            jobs.append(
                executor.submit(save_energy_network, path, seed, wastes, *about)
            )
        for job in jobs:
            job.result()  # waits, and stops here if something went wrong


def print_endings(round_number, endings):
    climbs = endings.total()
    print(
        f"\nRound {round_number}: {climbs} climbs by the climber of round "
        f"{round_number - 1}"
    )
    for ending, count in endings.most_common():
        print(f"{ending:14}{count:6}{count / climbs:8.1%}")


def practice(rounds, measurements, config):
    """Do all rounds, one after the other."""
    body = build_body(measurements)
    settings = asdict(config)
    # The random practice. The examples of every round are added to it.
    moves = load_examples("training", measurements, settings)
    validation = load_examples("validation", measurements, settings)
    wastes = load_examples("waste_training", measurements, settings)
    # Every round climbs with the level of round 0. The other rounds have none yet.
    climbing = {**load_climbing_settings(), "round": 0}

    for round_number in range(1, rounds + 1):
        print(f"\nRound {round_number}: climbing", flush=True)
        move_path, waste_path = network_paths(round_number - 1)
        result = climb_round(
            round_number,
            body,
            config,
            load_network(move_path, measurements, settings),
            load_network(waste_path, measurements, settings, WasteNetwork),
            climbing,
        )
        print_endings(round_number, result["endings"])

        moves = add_examples(moves, result["moves"])
        wastes = add_examples(wastes, result["waste"])
        print(
            f"New examples: {len(result['moves']['labels']):,} for the first network "
            f"(now {len(moves.labels):,}), {len(result['waste']['labels']):,} for the "
            f"energy network (now {len(wastes.labels):,})\n",
            flush=True,
        )
        train_round(round_number, moves, validation, wastes, measurements, settings)
        print(f"\nSaved the networks in {models_folder(round_number)}", flush=True)

    print("\nEvery round had other walls and other climbers, so don't compare the")
    print("endings of the rounds with each other.")


def main():
    measurements = load_climber_measurements(PROJECT_FOLDER)
    config = load_config(PROJECT_FOLDER / "config.json")
    try:
        practice(ROUNDS, measurements, config)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except OutOfDateError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
