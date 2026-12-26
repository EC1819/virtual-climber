"""Train the network on the practice data, and compare it with two baselines."""

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from body import build_body, lengths_only, load_climber_measurements
from chart import save_loss_chart
from game import limb_label
from network import (
    LogisticRegression,
    MoveNetwork,
    OutOfDateError,
    chance_works,
    check_up_to_date,
    save_network,
)
from practice_data import DATA_FOLDER, practice_moves
from random_wall import VALIDATION_SEEDS, make_random_wall
from rules import HANDS, LIMBS, load_config, try_move

PROJECT_FOLDER = Path(__file__).parent
MODELS_FOLDER = PROJECT_FOLDER / "models"

SEED = 0
BATCH_SIZE = 256
# Big steps first, then small ones to settle: (epochs, learning rate).
SCHEDULE = ((11, 0.001), (4, 0.0001))

SURE = 0.95
HIGH_HANDS = 200  # cm; average height of both hands that counts as high
MISTAKES_TO_SHOW = 5


@dataclass(frozen=True)
class Examples:
    features: torch.Tensor  # one row of 23 numbers per move
    labels: torch.Tensor  # 1.0 if the move worked, 0.0 if not


@dataclass(frozen=True)
class Epoch:
    """How good the network was after one epoch."""

    training_loss: float
    training_accuracy: float
    validation_loss: float
    validation_accuracy: float


def models_folder(round_number=0):
    """Where the networks of a round are. Round 0 is before any practice in rounds."""
    if round_number == 0:
        return MODELS_FOLDER
    return MODELS_FOLDER / f"round_{round_number}"


def move_network_path(round_number=0):
    return models_folder(round_number) / "move_network.pt"


def load_examples(name, measurements, config):
    path = DATA_FOLDER / f"{name}.npz"
    with np.load(path) as data:
        saved = (
            json.loads(str(data["measurements"])),
            json.loads(str(data["config"])),
        )
        current = (lengths_only(measurements), config)
        check_up_to_date(f"The {name} data", saved, current)
        return Examples(
            torch.from_numpy(data["features"]),
            torch.from_numpy(data["labels"]).float(),
        )


def measure(network, examples):
    """The loss, and the share of moves the network is right about."""
    with torch.no_grad():
        scores = network(examples.features)
        loss = nn.BCEWithLogitsLoss()(scores, examples.labels).item()
        right = (scores > 0) == (examples.labels == 1)
    return loss, right.float().mean().item()


def train(network, training, validation):
    """Train the network and return one Epoch for every epoch."""
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(network.parameters())
    history = []

    for epochs, learning_rate in SCHEDULE:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        for _ in range(epochs):
            # Shuffle, then go through all examples in batches.
            order = torch.randperm(len(training.labels))
            for batch in order.split(BATCH_SIZE):
                scores = network(training.features[batch])
                loss = loss_function(scores, training.labels[batch])
                optimizer.zero_grad()  # forget the gradients of the last batch
                loss.backward()  # work out the gradient of every weight
                optimizer.step()  # change every weight a little

            epoch = Epoch(*measure(network, training), *measure(network, validation))
            history.append(epoch)
            print(
                f"epoch {len(history):2}: "
                f"training loss {epoch.training_loss:.4f}, "
                f"accuracy {epoch.training_accuracy:.1%} | "
                f"validation loss {epoch.validation_loss:.4f}, "
                f"accuracy {epoch.validation_accuracy:.1%}",
                flush=True,
            )
    return history


def train_move_network(training, validation):
    """Train a new network from the beginning. Also returns what train returns."""
    torch.manual_seed(SEED)
    network = MoveNetwork()
    history = train(network, training, validation)
    return network, history


def print_confusion_matrix(says_works, worked):
    def count(said, really):
        return int(((says_works == said) & (worked == really)).sum())

    print("\nConfusion matrix (validation)")
    print(f"{'':22}{'really worked':>15}{'really fell':>15}")
    print(f"{'network says works':22}{count(True, True):15,}{count(True, False):15,}")
    print(f"{'network says fell':22}{count(False, True):15,}{count(False, False):15,}")


def print_when_sure(chances, worked):
    sure = chances >= SURE
    print(f"\nAt least {SURE:.0%} sure that a move works: {int(sure.sum()):,} moves")
    if sure.any():
        print(f"It is right about {worked[sure].float().mean().item():.2%} of them")


def print_accuracy_by_group(right, practiced):
    """Accuracy for hands and feet, and low and high on the wall."""
    walls = {seed: make_random_wall(seed) for seed in VALIDATION_SEEDS}

    def is_high(seed, state):
        heights = [walls[seed].holds[getattr(state, hand)][1] for hand in HANDS]
        return sum(heights) / 2 > HIGH_HANDS

    hand_move = torch.tensor([example.move.limb in HANDS for _, example in practiced])
    high = torch.tensor([is_high(seed, example.state) for seed, example in practiced])
    groups = {
        "hand moves": hand_move,
        "foot moves": ~hand_move,
        f"hands up to {HIGH_HANDS} cm": ~high,
        f"hands above {HIGH_HANDS} cm": high,
    }
    print("\nAccuracy by group (validation)")
    for name, members in groups.items():
        accuracy = right[members].float().mean().item()
        print(f"{name:20}{accuracy:7.1%} of {int(members.sum()):,} moves")


def describe_mistake(seed, example, chance, config):
    """One wrong prediction in words."""
    wall = make_random_wall(seed)
    climber, state, move = example.climber, example.state, example.move
    old_hold = getattr(state, move.limb)
    others = ", ".join(
        f"{limb_label(limb)} on {getattr(state, limb)}"
        for limb in LIMBS
        if limb != move.limb
    )
    if chance > 0.5:
        said = f"{chance:.2%} sure that it works"
    else:
        said = f"{1 - chance:.2%} sure that it falls"

    result = try_move(state, move, climber, wall, config)
    really = f"fell ({result.fall_reason})" if result.fall_reason else "worked"
    return (
        f"Wall {seed}, a climber of {climber.weight:.0f} kg who can hold "
        f"{climber.hand_strength:.0f} kg with one hand: "
        f"{limb_label(move.limb)} from hold {old_hold} "
        f"{wall.holds[old_hold]} to hold {move.hold} {wall.holds[move.hold]}, "
        f"with {others}. The network was {said}. It really {really}."
    )


def print_confident_mistakes(chances, right, practiced, config):
    """The wrong predictions the network was surest about, each move once."""
    print("\nMistakes the network was most sure about")
    confidence = (chances - 0.5).abs()
    confidence[right] = -1  # right answers go to the end
    shown = set()
    for index in confidence.argsort(descending=True).tolist():
        if right[index] or len(shown) == MISTAKES_TO_SHOW:
            break
        seed, example = practiced[index]
        key = (seed, example.climber, example.state, example.move)
        if key in shown:
            continue  # the same move can be in the data more than once
        shown.add(key)
        text = describe_mistake(seed, example, chances[index].item(), config)
        print(f"{len(shown)}. {text}")


def report(network, validation, body, config):
    # The data holds only the 23 numbers. Making the moves again, in the same
    # order, tells us which wall, climber, holds and limb each row was about.
    practiced = [
        (seed, example)
        for seed in VALIDATION_SEEDS
        for example in practice_moves(seed, body, config)
    ]
    chances = chance_works(network, validation.features)
    worked = validation.labels == 1
    says_works = chances > 0.5
    right = says_works == worked

    print_confusion_matrix(says_works, worked)
    print_when_sure(chances, worked)
    print_accuracy_by_group(right, practiced)
    print_confident_mistakes(chances, right, practiced, config)


def main():
    torch.set_num_threads(1)  # as fast here, and always gives the same result
    measurements = load_climber_measurements(PROJECT_FOLDER)
    body = build_body(measurements)
    config = load_config(PROJECT_FOLDER / "config.json")
    settings = asdict(config)
    try:
        training = load_examples("training", measurements, settings)
        validation = load_examples("validation", measurements, settings)
    except FileNotFoundError:
        sys.exit("There is no practice data yet. Run practice_data.py first.")
    except OutOfDateError as error:
        sys.exit(f"{error} Run practice_data.py again.")

    always_fell = (validation.labels == 0).float().mean().item()
    print(f'\nBaseline 1, always "fell": accuracy {always_fell:.1%}')

    print("\nBaseline 2, logistic regression")
    torch.manual_seed(SEED)
    baseline_history = train(LogisticRegression(), training, validation)

    print("\nThe network")
    network, history = train_move_network(training, validation)

    print("\nAccuracy on the validation data")
    print(f'always "fell"         {always_fell:.1%}')
    print(f"logistic regression   {baseline_history[-1].validation_accuracy:.1%}")
    print(f"network               {history[-1].validation_accuracy:.1%}")

    MODELS_FOLDER.mkdir(exist_ok=True)
    save_network(move_network_path(), network, measurements, settings)
    save_loss_chart(
        MODELS_FOLDER / "loss.png",
        [epoch.training_loss for epoch in history],
        [epoch.validation_loss for epoch in history],
    )
    report(network, validation, body, config)
    print(f"\nSaved the network and the loss chart in {MODELS_FOLDER}")


if __name__ == "__main__":
    main()
