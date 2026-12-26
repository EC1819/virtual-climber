"""Watch the chosen network climber: python replay_network.py --seed 20000

It climbs the random wall of that seed in one attempt. Then the playback of
replay.py shows the moves it chose.

With --weight and --strength, both in kg, another climber makes the climb. With
--round 0 it is the climber of that round of practice, instead of the chosen round.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass

import pygame
import torch

from attempt import Attempt
from body import build_body
from body_options import read_options
from chosen_climber import UnknownRoundError, load_climbers
from climber_picture import draw_climber
from drawing import (
    MARGIN,
    draw_bars,
    draw_help,
    draw_text,
    open_window,
    panel_x,
)
from features import describe_body, move_features, waste_features
from final_comparison import PROJECT_FOLDER, RESULT_FILE, describe_attempt
from network import OutOfDateError, chance_works, predict_waste
from network_climber import NO_NEW_MOVES, climb
from pictures import WallPicture
from playback import Player, ReplayError, make_player
from random_wall import TEST_SEEDS, is_usable, make_random_wall
from rules import load_config
from secret_walls import SecretWallError, check_not_secret

HELP_LINES = ("Space: pause", "R: replay", "N: show / hide numbers")


@dataclass(frozen=True)
class Prediction:
    """What the networks said about a move before it was played."""

    chance: float  # that it works, from 0 to 1
    waste: float | None  # energy, or None if the second network was dropped


@dataclass(frozen=True)
class NetworkReplay:
    attempt: Attempt
    player: Player
    predictions: list  # one for every move played
    round_number: int  # the round of practice of the climber


def make_replay(seed, body, config, climbers):
    """Climb the wall of this seed, and get the climb ready to show."""
    wall = make_random_wall(seed)
    attempt = climb(wall, body, config, climbers.chosen)
    player = make_player(seed, wall, body, config, attempt)
    predictions = predict_moves(player.playback, climbers)
    return NetworkReplay(attempt, player, predictions, climbers.round_number)


def predict_moves(playback, climbers):
    """Ask the networks again about every move that was played."""
    predictions = []
    for state, move, hip_center in zip(
        playback.states, playback.attempt.moves, playback.hip_centers
    ):
        about = (state, move, playback.run.wall, hip_center, climbers.own_body)
        chance = chance_works(climbers.network, torch.tensor([move_features(*about)]))
        waste = None
        if climbers.use_waste_network:
            waste = predict_waste(
                climbers.waste_network, torch.tensor([waste_features(*about)])
            ).item()
        predictions.append(Prediction(chance.item(), waste))
    return predictions


def load_test_result(seed):
    """The saved final test, or None if this wall is not one of its walls."""
    if seed not in TEST_SEEDS:
        return None
    with open(RESULT_FILE, encoding="utf-8") as file:
        return json.load(file)


def check_same_as_saved(seed, attempt, result):
    """Stop if the climb differs from the one in the final test."""
    chosen = next(climber for climber in result["climbers"] if climber["chosen"])
    for saved in chosen["attempts"]:
        if saved["seed"] == seed and saved != describe_attempt(seed, attempt):
            raise ReplayError(
                f"The climb on wall {seed} is not the one that was saved in "
                f"{RESULT_FILE.name}. The networks or settings have changed."
            )


def message_for(frame, attempt):
    """The playback calls every end without a fall or finish "Out of moves"."""
    if frame.message and attempt.ending == NO_NEW_MOVES:
        return "Gave up: every move leads back to holds it was already on."
    return frame.message


def draw_replay(surface, replay, wall_picture):
    player = replay.player
    run = player.run
    frame = player.frame()
    wall_picture.draw(surface)
    draw_climber(surface, run.wall, run.body, frame.pose, frame.moving_limb)

    x = panel_x(surface)
    y = draw_text(surface, f"Wall {run.seed}", x, MARGIN, 26)
    y = draw_text(surface, f"Practice round {replay.round_number}", x, y, 26)
    moves = len(replay.attempt.moves)
    y = draw_text(surface, f"Move {frame.move_number} of {moves}", x, y, 26)
    y = draw_bars(
        surface, frame.energy, run.config.starting_energy, frame.effort, y + 15
    )

    y += 40
    if frame.move_number > 0:
        prediction = replay.predictions[frame.move_number - 1]
        y = draw_text(surface, "Before this move", x, y, 26)
        y = draw_text(surface, f"Sure it works: {prediction.chance:.1%}", x, y, 26)
        if prediction.waste is not None:
            text = f"Predicted waste: {prediction.waste:.1f}"
            y = draw_text(surface, text, x, y, 26)

    y += 25
    for text in ("Paused" if player.paused else "", message_for(frame, replay.attempt)):
        if text:
            y = draw_text(surface, text, x, y, 26) + 8
    draw_help(surface, HELP_LINES)


def handle_key(key, player):
    if key == pygame.K_SPACE:
        player.toggle_pause()
    elif key == pygame.K_r:
        player.restart()


def show(replay):
    """Open the window and play until the user closes it."""
    surface = open_window(replay.player.run.wall)
    wall_picture = WallPicture(replay.player.run.wall)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                handle_key(event.key, replay.player)
                wall_picture.handle_key(event.key)
        draw_replay(surface, replay, wall_picture)
        pygame.display.flip()
        # As in replay.py: at most 60 pictures per second, and no skipping ahead.
        replay.player.advance(min(clock.tick(60) / 1000, 0.1))


def add_round_option(parser):
    parser.add_argument(
        "--round",
        type=int,
        help="the round of practice, for example 0 (default: the chosen round)",
    )


def load_replay(seed, measurements, round_number=None):
    """Load everything, check it, and climb the wall of this seed.

    Without a round_number, the climber is the one of the chosen round.
    If something is missing or has changed, the script stops with a message.
    """
    torch.set_num_threads(1)
    try:
        check_not_secret(seed)
        result = load_test_result(seed)
        body = build_body(measurements)
        config = load_config(PROJECT_FOLDER / "config.json")
        own_body = describe_body(body, measurements["height"])
        climbers = load_climbers(measurements, asdict(config), own_body, round_number)
        if not is_usable(make_random_wall(seed), body, config):
            sys.exit(f"The climber cannot hold the start of wall {seed}. Try another.")

        replay = make_replay(seed, body, config, climbers)
        if result is not None:
            check_same_as_saved(seed, replay.attempt, result)
        return replay
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except (
        OutOfDateError,
        ReplayError,
        SecretWallError,
        UnknownRoundError,
    ) as error:
        sys.exit(str(error))


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Watch the network climb a wall.")
    parser.add_argument("--seed", type=int, required=True, help="for example 20000")
    add_round_option(parser)
    options, measurements = read_options(parser, arguments)

    replay = load_replay(options.seed, measurements, options.round)
    try:
        show(replay)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
