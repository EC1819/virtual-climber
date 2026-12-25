"""Change the climber's height and watch it climb: python height_lab.py --seed 20003

The slider goes from 140 to 200 cm. When you let go of it, the climber of that
height makes one new attempt. height_slider.py has the logic behind this window.
"""

import argparse
import sys
from dataclasses import asdict, dataclass

import pygame
import torch

from attempt import FINISHED
from body import (
    MAX_HEIGHT,
    MIN_HEIGHT,
    build_body,
    load_climber_measurements,
    scale_measurements,
)
from chosen_climber import load_climbers
from climber_picture import draw_climber
from colors import (
    BOX_CHOSEN_COLOR,
    BOX_ENERGY_COLOR,
    BOX_FELL_COLOR,
    BOX_FINISHED_COLOR,
    BOX_NO_MOVES_COLOR,
    BOX_NO_START_COLOR,
    BOX_TEXT_COLOR,
    SLIDER_COLOR,
    SLIDER_KNOB_COLOR,
    TEXT_COLOR,
)
from compare_heights import PROJECT_FOLDER
from drawing import (
    MARGIN,
    draw_bars,
    draw_help,
    draw_text,
    load_font,
    open_window,
    panel_x,
    window_size,
)
from features import describe_body
from height_slider import (
    NO_START,
    STRIP_HEIGHTS,
    HeightLab,
    RefusedWallError,
    Slider,
    clamp_height,
    feet_and_inches,
)
from network import OutOfDateError
from network_climber import NO_NEW_MOVES
from pictures import WallPicture
from replay_network import message_for
from rules import BALANCE, ENERGY, REACH, STRENGTH, load_config

# All in pixels
BAR_HEIGHT = 100  # the slider and the strip, below the wall and the panel
SLIDER_SIDE = 40  # empty space on both sides of the slider
SLIDER_Y = 24  # the middle of the slider, from the top of the bar
STRIP_Y = 52  # the top of the boxes, from the top of the bar
BOX_SIZE = (46, 28)
KNOB_RADIUS = 10

BOX_COLORS = {
    FINISHED: BOX_FINISHED_COLOR,
    REACH: BOX_FELL_COLOR,
    BALANCE: BOX_FELL_COLOR,
    STRENGTH: BOX_FELL_COLOR,
    ENERGY: BOX_ENERGY_COLOR,
    NO_NEW_MOVES: BOX_NO_MOVES_COLOR,
    NO_START: BOX_NO_START_COLOR,
}

ARROWS = {pygame.K_LEFT: -1, pygame.K_RIGHT: 1}

HELP_LINES = (
    "Drag, or Left / Right: height",
    "Click a box: that height",
    "Up / Down: change the wall",
    "Space: pause",
    "R: replay",
    "S: ask the solver",
    "N: show / hide numbers",
)


@dataclass(frozen=True)
class Bar:
    """Where everything in the bar is, in pixels of the window."""

    top: int
    slider: Slider

    def is_on_slider(self, position):
        x, y = position
        ends = self.slider.left - KNOB_RADIUS, self.slider.x_of(MAX_HEIGHT) + KNOB_RADIUS
        return ends[0] <= x <= ends[1] and self.top <= y < self.top + STRIP_Y - 4

    def box(self, height):
        """The box of this height. It is right under its place on the slider."""
        box = pygame.Rect((0, self.top + STRIP_Y), BOX_SIZE)
        box.centerx = round(self.slider.x_of(height))
        return box

    def box_height_at(self, position):
        """The height of the box at this place, or None if there is no box."""
        for height in STRIP_HEIGHTS:
            if self.box(height).collidepoint(position):
                return height
        return None


def make_bar(wall):
    width, height = window_size(wall)
    return Bar(height, Slider(SLIDER_SIDE, width - 2 * SLIDER_SIDE))


def draw_bar(surface, lab, bar):
    y = bar.top + SLIDER_Y
    left, right = (bar.slider.x_of(height) for height in (MIN_HEIGHT, MAX_HEIGHT))
    pygame.draw.line(surface, SLIDER_COLOR, (left, y), (right, y), 6)
    # A small mark at my own height.
    own_x = bar.slider.x_of(clamp_height(lab.measurements["height"]))
    pygame.draw.line(surface, TEXT_COLOR, (own_x, y - 16), (own_x, y + 16), 2)
    knob = (bar.slider.x_of(lab.height), y)
    pygame.draw.circle(surface, SLIDER_KNOB_COLOR, knob, KNOB_RADIUS)

    font = load_font(22)
    for height, ending in lab.strip.items():
        box = bar.box(height)
        pygame.draw.rect(surface, BOX_COLORS[ending], box, border_radius=4)
        if ending == NO_START:  # the only dark box, so it gets light text
            color = TEXT_COLOR
            pygame.draw.rect(surface, SLIDER_COLOR, box, 1, border_radius=4)
        else:
            color = BOX_TEXT_COLOR
        if height == lab.height:
            pygame.draw.rect(
                surface, BOX_CHOSEN_COLOR, box.inflate(6, 6), 3, border_radius=6
            )
        number = font.render(str(height), True, color)
        surface.blit(number, number.get_rect(center=box.center))


def draw_panel(surface, lab, frame):
    """frame is what the playback shows now, or None if there is no climb."""
    x = panel_x(surface)
    y = draw_text(surface, f"Wall {lab.seed}", x, MARGIN, 26)
    y = draw_text(surface, f"{lab.height:g} cm", x, y + 6, 40)
    y = draw_text(surface, feet_and_inches(lab.height), x, y, 26) + 10

    if frame is not None:
        moves = len(lab.attempt.moves)
        y = draw_text(surface, f"Move {frame.move_number} of {moves}", x, y, 26)
        starting_energy = lab.config.starting_energy
        y = draw_bars(surface, frame.energy, starting_energy, frame.effort, y + 6) + 30
        message = message_for(frame, lab.attempt)
    elif lab.start_pose is None:
        message = "At this height, the climber can't hold the start position."
    else:
        message = "Let go to climb."

    paused = "Paused" if lab.player is not None and lab.player.paused else ""
    for text in (paused, message, lab.solver_message(), lab.notice):
        if text:
            y = draw_text(surface, text, x, y, 24) + 8
    draw_help(surface, HELP_LINES)


def draw_lab(surface, lab, wall_picture, bar):
    # WallPicture fills everything it gets with the background color.
    wall_picture.draw(surface)
    # The part above the bar, which is as large as the other windows. Drawing on
    # it draws on the window, but nothing can come out below it.
    upper = surface.subsurface((0, 0, surface.get_width(), bar.top))

    frame = None if lab.player is None else lab.player.frame()
    if frame is not None:
        draw_climber(upper, lab.wall, lab.body, frame.pose, frame.moving_limb)
    elif lab.start_pose is not None:
        draw_climber(upper, lab.wall, lab.body, lab.start_pose, None)
    draw_panel(upper, lab, frame)
    draw_bar(surface, lab, bar)


def handle_event(event, lab, wall_picture, bar):
    """Pass a click, drag or key press on to the lab or the wall picture."""
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        box_height = bar.box_height_at(event.pos)
        if box_height is not None:
            lab.jump_to(box_height)
        elif bar.is_on_slider(event.pos):
            lab.drag_to(bar.slider.height_at(event.pos[0]))
    elif event.type == pygame.MOUSEMOTION and event.buttons[0] and lab.dragging:
        lab.drag_to(bar.slider.height_at(event.pos[0]))
    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
        lab.let_go()
    elif event.type == pygame.KEYUP and event.key in ARROWS:
        lab.let_go()
    elif event.type == pygame.KEYDOWN:
        handle_key(event.key, lab)
        wall_picture.handle_key(event.key)


def handle_key(key, lab):
    if key in ARROWS:
        lab.press_arrow(ARROWS[key])
    elif key == pygame.K_UP:
        lab.change_wall(1)
    elif key == pygame.K_DOWN:
        lab.change_wall(-1)
    elif key == pygame.K_s:
        lab.ask_solver()
    elif key == pygame.K_SPACE and lab.player is not None:
        lab.player.toggle_pause()
    elif key == pygame.K_r and lab.player is not None:
        lab.player.restart()


def show(lab):
    """Open the window and play until the user closes it."""
    surface = open_window(lab.wall, extra_height=BAR_HEIGHT)
    bar = make_bar(lab.wall)  # every random wall has the same size
    wall_picture = WallPicture(lab.wall)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            wall = lab.wall
            handle_event(event, lab, wall_picture, bar)
            if lab.wall is not wall:
                show_numbers = wall_picture.show_numbers
                wall_picture = WallPicture(lab.wall)
                wall_picture.show_numbers = show_numbers
        draw_lab(surface, lab, wall_picture, bar)
        pygame.display.flip()
        # As in replay.py: at most 60 pictures per second, and no skipping ahead.
        lab.advance(min(clock.tick(60) / 1000, 0.1))


def load_lab(seed):
    """Load everything and climb the wall of this seed at my own height.

    If something is missing or has changed, the script stops with a message.
    """
    torch.set_num_threads(1)
    try:
        measurements = load_climber_measurements(PROJECT_FOLDER)
        config = load_config(PROJECT_FOLDER / "config.json")
        settings = asdict(config)

        def chooser_for(height):
            body = build_body(scale_measurements(measurements, height))
            own_body = describe_body(body, measurements["height"])
            return load_climbers(measurements, settings, own_body).chosen

        return HeightLab(seed, measurements, config, chooser_for)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except (OutOfDateError, RefusedWallError) as error:
        sys.exit(str(error))


def main():
    parser = argparse.ArgumentParser(description="Change the climber's height.")
    parser.add_argument("--seed", type=int, required=True, help="for example 20003")
    seed = parser.parse_args().seed

    lab = load_lab(seed)
    try:
        show(lab)
    finally:
        lab.close()
        pygame.quit()


if __name__ == "__main__":
    main()
