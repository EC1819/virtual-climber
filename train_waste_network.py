"""Train the network that predicts wasted energy, once for each of three seeds."""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from body import load_climber_measurements
from network import (
    WASTE_SCALE,
    OutOfDateError,
    WasteNetwork,
    predict_waste,
    save_network,
)
from rules import load_config
from train_network import BATCH_SIZE, SCHEDULE, load_examples, models_folder

PROJECT_FOLDER = Path(__file__).parent
WASTE_NETWORK_SEEDS = (0, 1, 2)


def waste_network_path(seed, round_number=0):
    return models_folder(round_number) / f"waste_network_{seed}.pt"


def errors(predictions, wastes):
    """The average error in units of energy, and the average squared error."""
    difference = predictions - wastes
    return difference.abs().mean().item(), (difference**2).mean().item()


def train_waste(network, training, name="network"):
    """Train the network, and return the average loss of every epoch."""
    targets = training.labels / WASTE_SCALE
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(network.parameters())
    history = []

    for epochs, learning_rate in SCHEDULE:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        for _ in range(epochs):
            total_loss = 0.0
            order = torch.randperm(len(targets))
            for batch in order.split(BATCH_SIZE):
                loss = loss_function(network(training.features[batch]), targets[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)

            history.append(total_loss / len(targets))
            print(
                f"{name}, epoch {len(history):2}: training loss {history[-1]:.4f}",
                flush=True,
            )
    return history


def train_energy_network(seed, training):
    """Train a new network from the beginning."""
    torch.manual_seed(seed)
    network = WasteNetwork()
    train_waste(network, training, f"seed {seed}")
    return network


def train_seed(seed):
    """Train and save the network of one seed. Returns its validation errors."""
    torch.set_num_threads(1)  # always gives the same result
    measurements = load_climber_measurements(PROJECT_FOLDER)
    settings = asdict(load_config(PROJECT_FOLDER / "config.json"))
    training = load_examples("waste_training", measurements, settings)
    validation = load_examples("waste_validation", measurements, settings)

    network = train_energy_network(seed, training)
    models_folder().mkdir(exist_ok=True)
    save_network(waste_network_path(seed), network, measurements, settings)
    return errors(predict_waste(network, validation.features), validation.labels)


def main():
    measurements = load_climber_measurements(PROJECT_FOLDER)
    settings = asdict(load_config(PROJECT_FOLDER / "config.json"))
    try:
        training = load_examples("waste_training", measurements, settings)
        validation = load_examples("waste_validation", measurements, settings)
    except FileNotFoundError:
        sys.exit("There is no waste data yet. Run waste_data.py first.")
    except OutOfDateError as error:
        sys.exit(f"{error} Run waste_data.py again.")

    # The networks don't depend on each other, so each gets its own process.
    with ProcessPoolExecutor(max_workers=len(WASTE_NETWORK_SEEDS)) as executor:
        network_errors = list(executor.map(train_seed, WASTE_NETWORK_SEEDS))

    average_waste = training.labels.mean()
    print(f"\n{'Validation data':34}{'average error':>14}{'squared error':>15}")
    rows = {
        f"always {average_waste:.2f} (training average)": errors(
            average_waste, validation.labels
        )
    }
    for seed, seed_errors in zip(WASTE_NETWORK_SEEDS, network_errors):
        rows[f"network, seed {seed}"] = seed_errors
    for name, (average, squared) in rows.items():
        print(f"{name:34}{average:14.2f}{squared:15.2f}")
    print(f"\nSaved the networks in {models_folder()}")


if __name__ == "__main__":
    main()
