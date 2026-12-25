"""Watch a saved run: python replay.py results/seed_6.json"""

import argparse
import sys

import pygame

from climber_picture import draw_climber
from drawing import (
    MARGIN,
    draw_bars,
    draw_help,
    draw_text,
    open_window,
    panel_x,
)
from pictures import WallPicture
from playback import Player, ReplayError, load_run

HELP_LINES = (
    "Left / Right: generation",
    "Home / End: first / last",
    "F: first finish",
    "Space: pause",
    "R: replay",
    "N: show / hide numbers",
)


def draw_replay(surface, player, wall_picture):
    run = player.run
    frame = player.frame()
    wall_picture.draw(surface)
    draw_climber(surface, run.wall, run.body, frame.pose, frame.moving_limb)

    x = panel_x(surface)
    attempt = player.playback.attempt
    y = draw_text(surface, f"Seed {run.seed}", x, MARGIN, 26)
    generation = f"Generation {player.generation} of {player.last_generation}"
    y = draw_text(surface, generation, x, y, 26)
    y = draw_text(surface, f"Score: {attempt.score:.2f}", x, y, 26)
    y = draw_text(
        surface, f"Move {frame.move_number} of {len(attempt.moves)}", x, y, 26
    )
    y = draw_bars(
        surface, frame.energy, run.config.starting_energy, frame.effort, y + 15
    )

    y += 40
    paused = "Paused" if player.paused else ""
    for text in (paused, player.notice, frame.message):
        if text:
            y = draw_text(surface, text, x, y, 26) + 8
    draw_help(surface, HELP_LINES)


def handle_key(key, player):
    if key == pygame.K_LEFT:
        player.show_generation(player.generation - 1)
    elif key == pygame.K_RIGHT:
        player.show_generation(player.generation + 1)
    elif key == pygame.K_HOME:
        player.show_generation(1)
    elif key == pygame.K_END:
        player.show_generation(player.last_generation)
    elif key == pygame.K_f:
        player.show_first_finish()
    elif key == pygame.K_SPACE:
        player.toggle_pause()
    elif key == pygame.K_r:
        player.restart()


def show(player):
    """Open the window and play until the user closes it."""
    surface = open_window(player.run.wall)
    wall_picture = WallPicture(player.run.wall)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                handle_key(event.key, player)
                wall_picture.handle_key(event.key)
        draw_replay(surface, player, wall_picture)
        pygame.display.flip()
        # tick waits, so there are at most 60 pictures per second, and returns
        # the milliseconds since the last one. min() stops the replay from
        # skipping ahead if the window was frozen, for example while dragged.
        player.advance(min(clock.tick(60) / 1000, 0.1))


def main():
    parser = argparse.ArgumentParser(description="Replay a saved evolution run.")
    parser.add_argument("file", help="for example results/seed_6.json")
    path = parser.parse_args().file
    try:
        show(Player(load_run(path)))
    except FileNotFoundError:
        sys.exit(f"There is no file {path}. Run run_evolution.py first.")
    except ReplayError as error:
        sys.exit(str(error))
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
