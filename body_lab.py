"""Change the climber's body and watch it climb: python body_lab.py --seed 20003

There is a slider for the height, the weight, and what one hand can hold. When you
let go of one, the climber with that body makes one attempt. With --weight and
--strength, both in kg, it starts with other values than your own.
body_sliders.py has the logic behind this window.
"""

import argparse
import sys
from dataclasses import asdict, dataclass

import pygame
import torch

from attempt import FINISHED
from body import build_body
from body_options import PROJECT_FOLDER, read_options
from body_sliders import (
    HEIGHT,
    NO_START,
    RANGES,
    STRIPS,
    WEIGHT,
    BodyLab,
    OutOfRangeError,
    RefusedWallError,
    Slider,
    feet_and_inches,
)
from chosen_climber import build_climbers, load_climbers, load_climbing_settings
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
from drawing import (
    MARGIN,
    draw_effort,
    draw_energy,
    draw_text,
    load_font,
    open_window,
)
from features import describe_body
from network import OutOfDateError
from network_climber import NO_NEW_MOVES
from pictures import WallPicture, picture_size
from replay_network import message_for
from rules import BALANCE, ENERGY, REACH, STRENGTH, load_config

# All in pixels
PANEL_WIDTH = 480  # wider than in the other windows
TEXT_WIDTH = PANEL_WIDTH - MARGIN
SECOND_COLUMN = 240  # the move and the hands, from the left of the panel
BARS_Y = 54
MESSAGES_Y = 104
MESSAGE_GAP = 6
FIRST_SLIDER_Y = 236  # the title of the first slider
SLIDER_STEP = 122  # from one title to the next
LINE_Y = 42  # the slider's line, from its title
BOXES_Y = 62  # the top of the boxes, from the title
BOX_SIZE = (32, 26)
KNOB_RADIUS = 9
HELP_Y = 608
HELP_LINE = 16
SECOND_HELP_COLUMN = 254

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
    "Drag, or Left / Right: change it",
    "Tab: next slider",
    "Click a box: that value",
    "B: back to my own body",
)
MORE_HELP_LINES = (
    "Up / Down: change the wall",
    "Space: pause    R: replay",
    "S: ask the solver",
    "N: show / hide numbers",
)


@dataclass(frozen=True)
class Row:
    """One slider with its title and its strip, in pixels of the window."""

    name: str
    top: int  # of the title
    slider: Slider

    @property
    def line_y(self):
        return self.top + LINE_Y

    def is_on_slider(self, position):
        x, y = position
        right = self.slider.left + self.slider.width
        on_line = self.slider.left - KNOB_RADIUS <= x <= right + KNOB_RADIUS
        return on_line and abs(y - self.line_y) < BOXES_Y - LINE_Y - 4

    def box(self, value):
        """The box of this value. It is right under its place on the slider."""
        box = pygame.Rect((0, self.top + BOXES_Y), BOX_SIZE)
        box.centerx = round(self.slider.x_of(value))
        return box

    def box_value_at(self, position):
        """The value of the box at this place, or None if there is no box."""
        for value in STRIPS[self.name]:
            if self.box(value).collidepoint(position):
                return value
        return None


def make_rows(wall):
    """The three sliders, from top to bottom."""
    # The first and last box end where the text does, so the line is a bit shorter.
    left = picture_size(wall)[0] + BOX_SIZE[0] / 2
    width = TEXT_WIDTH - BOX_SIZE[0]
    return [
        Row(name, FIRST_SLIDER_Y + number * SLIDER_STEP, Slider(*limits, left, width))
        for number, (name, limits) in enumerate(RANGES.items())
    ]


def title_of(name, value):
    number = f"{round(value, 1):g}"
    if name == HEIGHT:
        return f"Height: {number} cm ({feet_and_inches(value)})"
    if name == WEIGHT:
        return f"Weight: {number} kg"
    return f"One hand can hold: {number} kg"


def draw_row(surface, lab, row):
    value = lab.values[row.name]
    left = surface.get_width() - PANEL_WIDTH
    draw_text(surface, title_of(row.name, value), left, row.top, 28, TEXT_WIDTH)
    y = row.line_y
    ends = row.slider.left, row.slider.left + row.slider.width
    pygame.draw.line(surface, SLIDER_COLOR, (ends[0], y), (ends[1], y), 6)
    # A small mark at my own value, long enough to come out behind the ring.
    own_x = row.slider.x_of(lab.own[row.name])
    pygame.draw.line(surface, TEXT_COLOR, (own_x, y - 16), (own_x, y + 16), 2)
    knob = (row.slider.x_of(value), y)
    if row.name == lab.chosen:
        pygame.draw.circle(surface, BOX_CHOSEN_COLOR, knob, KNOB_RADIUS + 3)
    pygame.draw.circle(surface, SLIDER_KNOB_COLOR, knob, KNOB_RADIUS)

    for box_value, ending in lab.strip(row.name).items():
        draw_box(surface, row.box(box_value), box_value, ending)
    if value in STRIPS[row.name]:
        # After all boxes, because it is a bit larger than the space between them.
        outline = row.box(value).inflate(6, 6)
        pygame.draw.rect(surface, BOX_CHOSEN_COLOR, outline, 3, border_radius=6)


def draw_box(surface, box, value, ending):
    """An ending of None means that this box isn't ready yet."""
    color = BOX_TEXT_COLOR
    if ending is None:
        color = SLIDER_COLOR
    else:
        pygame.draw.rect(surface, BOX_COLORS[ending], box, border_radius=4)
    if ending == NO_START:  # the only dark box, so it gets light text
        color = TEXT_COLOR
    if ending in (None, NO_START):
        pygame.draw.rect(surface, SLIDER_COLOR, box, 1, border_radius=4)
    number = load_font(20).render(str(value), True, color)
    surface.blit(number, number.get_rect(center=box.center))


def draw_messages(surface, texts, x):
    """Draw the texts that are not empty. Returns the y below the last one."""
    y = MESSAGES_Y
    for text in texts:
        if text:
            y = draw_text(surface, text, x, y, 24, TEXT_WIDTH) + MESSAGE_GAP
    return y


def draw_panel(surface, lab, frame):
    """frame is what the playback shows now, or None if there is no climb."""
    left = surface.get_width() - PANEL_WIDTH
    middle = left + SECOND_COLUMN
    draw_text(surface, f"Wall {lab.seed}", left, MARGIN, 28)

    if frame is not None:
        move = f"Move {frame.move_number} of {len(lab.attempt.moves)}"
        if lab.player.paused:
            move += " (paused)"
        draw_text(surface, move, middle, MARGIN, 28)
        draw_energy(surface, frame.energy, lab.config.starting_energy, left, BARS_Y)
        draw_effort(surface, frame.effort, middle, BARS_Y)
        message = message_for(frame, lab.attempt)
    elif lab.start_pose is None:
        message = "This climber can't hold the start position."
    else:
        message = "Let go to climb."
    texts = (message, lab.help_message(), lab.solver_message(), lab.notice)
    draw_messages(surface, texts, left)

    help_columns = (
        (HELP_LINES, left, SECOND_HELP_COLUMN),
        (MORE_HELP_LINES, left + SECOND_HELP_COLUMN, TEXT_WIDTH - SECOND_HELP_COLUMN),
    )
    for lines, x, width in help_columns:
        for number, text in enumerate(lines):
            draw_text(surface, text, x, HELP_Y + number * HELP_LINE, 21, width)


def draw_lab(surface, lab, wall_picture, rows):
    # WallPicture fills everything it gets with the background color.
    wall_picture.draw(surface)
    frame = None if lab.player is None else lab.player.frame()
    if frame is not None:
        draw_climber(surface, lab.wall, lab.body, frame.pose, frame.moving_limb)
    elif lab.start_pose is not None:
        draw_climber(surface, lab.wall, lab.body, lab.start_pose, None)
    draw_panel(surface, lab, frame)
    for row in rows:
        draw_row(surface, lab, row)


def handle_event(event, lab, wall_picture, rows):
    """Pass a click, drag or key press on to the lab or the wall picture."""
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        handle_click(event.pos, lab, rows)
    elif event.type == pygame.MOUSEMOTION and event.buttons[0] and lab.dragging:
        for row in rows:
            if row.name == lab.chosen:  # also if the mouse is over another slider
                lab.drag_to(row.name, row.slider.value_at(event.pos[0]))
    elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
        lab.let_go()
    elif event.type == pygame.KEYUP and event.key in ARROWS:
        lab.let_go()
    elif event.type == pygame.KEYDOWN:
        handle_key(event.key, lab)
        wall_picture.handle_key(event.key)


def handle_click(position, lab, rows):
    for row in rows:
        box_value = row.box_value_at(position)
        if box_value is not None:
            lab.jump_to(row.name, box_value)
        elif row.is_on_slider(position):
            lab.drag_to(row.name, row.slider.value_at(position[0]))


def handle_key(key, lab):
    if key in ARROWS:
        lab.press_arrow(ARROWS[key])
    elif key == pygame.K_TAB:
        lab.choose_next_slider()
    elif key == pygame.K_b:
        lab.go_back_to_own_body()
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
    surface = open_window(lab.wall, PANEL_WIDTH)
    rows = make_rows(lab.wall)  # every random wall has the same size
    wall_picture = WallPicture(lab.wall)
    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            wall = lab.wall
            handle_event(event, lab, wall_picture, rows)
            if lab.wall is not wall:
                show_numbers = wall_picture.show_numbers
                wall_picture = WallPicture(lab.wall)
                wall_picture.show_numbers = show_numbers
        draw_lab(surface, lab, wall_picture, rows)
        pygame.display.flip()
        # As in replay.py: at most 60 pictures per second, and no skipping ahead.
        lab.advance(min(clock.tick(60) / 1000, 0.1))


def load_lab(seed, measurements):
    """Load everything and climb the wall of this seed with my own body.

    If something is missing or has changed, the script stops with a message.
    """
    torch.set_num_threads(1)
    try:
        config = load_config(PROJECT_FOLDER / "config.json")
        practiced_height = measurements["height"]
        own_body = describe_body(build_body(measurements), practiced_height)
        # Reading files is slow, so the networks and settings are loaded only here.
        climbers = load_climbers(measurements, asdict(config), own_body)
        climbing = load_climbing_settings()

        def chooser_for(body):
            """The same two networks, for a climber that knows its own body."""
            own_body = describe_body(body, practiced_height)
            return build_climbers(
                climbers.network, climbers.waste_network, climbing, own_body
            ).chosen

        return BodyLab(seed, measurements, config, chooser_for)
    except FileNotFoundError as error:
        sys.exit(f"{error.filename} is missing. The README says how to make it.")
    except (OutOfDateError, OutOfRangeError, RefusedWallError) as error:
        sys.exit(str(error))


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Change the climber's body.")
    parser.add_argument("--seed", type=int, required=True, help="for example 20003")
    options, measurements = read_options(parser, arguments)

    lab = load_lab(options.seed, measurements)
    try:
        show(lab)
    finally:
        lab.close()
        pygame.quit()


if __name__ == "__main__":
    main()
