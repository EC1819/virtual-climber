"""Draw the text panel, and the window for climbing by hand.

Only this file, pictures.py, climber_picture.py, replay.py, replay_network.py,
body_lab.py and make_gif.py use pygame.
"""

from functools import lru_cache

import pygame

from climber_picture import draw_climber
from colors import (
    BAR_BACK_COLOR,
    EFFORT_HIGH_COLOR,
    EFFORT_LOW_COLOR,
    EFFORT_MIDDLE_COLOR,
    ENERGY_HIGH_COLOR,
    ENERGY_LOW_COLOR,
    ENERGY_MIDDLE_COLOR,
    TEXT_COLOR,
)
from pictures import (
    MARGIN,
    WallPicture,
    picture_size,
    to_wall,
)

PANEL_WIDTH = 240  # pixels for the text next to the wall
TEXT_WIDTH = PANEL_WIDTH - MARGIN  # also how wide the energy and effort bars are
BAR_THICKNESS = 14  # pixels, for the energy and the effort
BAR_GAP = 10  # pixels between the two

HELP_LINES = (
    "Click a hand or foot,",
    "then click a hold.",
    "Click a shared hold again",
    "to switch hands.",
    "",
    "R: start again",
    "Esc: deselect",
    "N: show / hide numbers",
)


def window_size(wall, panel_width=PANEL_WIDTH):
    width, height = picture_size(wall)
    return width + panel_width, height


@lru_cache
def load_font(size):
    """Load a font size once and remember it, because loading is slow."""
    return pygame.font.Font(None, size)


def draw_text(surface, text, x, y, size=22, width=TEXT_WIDTH):
    """Draw text that wraps at this width. Returns the y below it."""
    font = load_font(size)
    picture = font.render(text, True, TEXT_COLOR, None, width)
    surface.blit(picture, (x, y))
    return y + max(picture.get_height(), font.get_linesize())


def panel_x(surface):
    return surface.get_width() - PANEL_WIDTH


def energy_color(energy):
    if energy > 50:
        return ENERGY_HIGH_COLOR
    if energy >= 20:
        return ENERGY_MIDDLE_COLOR
    return ENERGY_LOW_COLOR


def effort_color(percent):
    if percent < 50:
        return EFFORT_LOW_COLOR
    if percent < 80:
        return EFFORT_MIDDLE_COLOR
    return EFFORT_HIGH_COLOR


def draw_bar(surface, text, part, color, x, y):
    """Draw a text with a bar below it. part (0 to 1) is how much of it is filled.

    Returns the y of the bar.
    """
    y = draw_text(surface, text, x, y, 30)
    pygame.draw.rect(surface, BAR_BACK_COLOR, (x, y, TEXT_WIDTH, BAR_THICKNESS))
    filled = round(TEXT_WIDTH * part)
    pygame.draw.rect(surface, color, (x, y, filled, BAR_THICKNESS))
    return y


def draw_energy(surface, energy, starting_energy, x, y):
    return draw_bar(
        surface,
        f"Energy: {energy:.1f}",
        energy / starting_energy,
        energy_color(energy),
        x,
        y,
    )


def draw_effort(surface, effort, x, y):
    """Draw how hard the hands work.

    effort is the one from the rules: the part of its strength each hand uses.
    """
    # Round first, so that the number and the color can't disagree.
    percent = round(100 * effort)
    return draw_bar(
        surface, f"Hands: {percent}%", percent / 100, effort_color(percent), x, y
    )


def draw_bars(surface, energy, starting_energy, effort, y):
    """Draw the energy, and below it the effort. Returns the y of the lower bar."""
    x = panel_x(surface)
    y = draw_energy(surface, energy, starting_energy, x, y)
    return draw_effort(surface, effort, x, y + BAR_THICKNESS + BAR_GAP)


def draw_help(surface, lines):
    y = surface.get_height() - 190
    for text in lines:
        y = draw_text(surface, text, panel_x(surface), y)


def draw_panel(surface, game):
    y = draw_bars(
        surface, game.state.energy, game.config.starting_energy, game.effort, MARGIN
    )
    draw_text(surface, game.message, panel_x(surface), y + 40, 26)
    draw_help(surface, HELP_LINES)


def draw_game(surface, game, wall_picture):
    wall_picture.draw(surface)
    # You have to click hands and feet here, so show them behind the body too.
    draw_climber(
        surface, game.wall, game.body, game.pose, game.selected, show_hidden=True
    )
    draw_panel(surface, game)


def handle_event(event, game, wall_picture):
    """Pass a click or key press on to the game or the wall picture."""
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        game.click(to_wall(event.pos, game.wall))
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
        game.reset()
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
        game.deselect()
    elif event.type == pygame.KEYDOWN:
        wall_picture.handle_key(event.key)


def open_window(wall, panel_width=PANEL_WIDTH):
    pygame.init()
    # SCALED shrinks the picture if the screen is too small for it.
    surface = pygame.display.set_mode(
        window_size(wall, panel_width), pygame.SCALED | pygame.RESIZABLE
    )
    pygame.display.set_caption("virtual-climber")
    return surface


def run(game):
    """Open the window and play until the user closes it."""
    surface = open_window(game.wall)
    wall_picture = WallPicture(game.wall)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            else:
                handle_event(event, game, wall_picture)
        draw_game(surface, game, wall_picture)
        pygame.display.flip()
        clock.tick(60)  # at most 60 pictures per second
    pygame.quit()
