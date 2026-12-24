"""Draw the wall and climber, and the window for climbing by hand.

Only this file, replay.py and replay_network.py use pygame.
"""

import pygame

PIXELS_PER_CM = 2
MARGIN = 20  # empty pixels around the wall
PANEL_WIDTH = 240  # pixels for the text next to the wall
HOLD_RADIUS_CM = 5

BACKGROUND = (40, 44, 52)
WALL_COLOR = (222, 211, 193)
FLOOR_COLOR = (90, 80, 70)
HOLD_COLOR = (52, 101, 164)
FINISH_COLOR = (196, 49, 49)
NUMBER_COLOR = (255, 255, 255)
CLIMBER_COLOR = (30, 30, 30)
SELECTED_COLOR = (230, 126, 34)
TEXT_COLOR = (235, 235, 235)
ENERGY_COLOR = (88, 166, 92)
ENERGY_BACK_COLOR = (75, 80, 90)

HELP_LINES = (
    "Click a hand or foot,",
    "then click a hold.",
    "Click a shared hold again",
    "to switch hands.",
    "",
    "R: start again",
    "Esc: deselect",
)


def window_size(wall):
    return (
        round(wall.width * PIXELS_PER_CM) + 2 * MARGIN + PANEL_WIDTH,
        round(wall.height * PIXELS_PER_CM) + 2 * MARGIN,
    )


def to_screen(point, wall):
    """Turn cm into pixels. Screens count y down from the top, so y is flipped."""
    x, y = point
    return (
        round(MARGIN + x * PIXELS_PER_CM),
        round(MARGIN + (wall.height - y) * PIXELS_PER_CM),
    )


def to_wall(pixel, wall):
    """The opposite of to_screen: turn a clicked pixel into cm."""
    pixel_x, pixel_y = pixel
    return (
        (pixel_x - MARGIN) / PIXELS_PER_CM,
        wall.height - (pixel_y - MARGIN) / PIXELS_PER_CM,
    )


def draw_wall(surface, wall):
    surface.fill(BACKGROUND)
    left, top = to_screen((0, wall.height), wall)
    right, bottom = to_screen((wall.width, 0), wall)
    pygame.draw.rect(surface, WALL_COLOR, (left, top, right - left, bottom - top))
    pygame.draw.line(surface, FLOOR_COLOR, (0, bottom), (right + MARGIN, bottom), 4)


def draw_holds(surface, wall):
    font = pygame.font.Font(None, 20)
    finish_holds = set(wall.finish.values())
    for hold_id, position in wall.holds.items():
        color = FINISH_COLOR if hold_id in finish_holds else HOLD_COLOR
        center = to_screen(position, wall)
        pygame.draw.circle(surface, color, center, HOLD_RADIUS_CM * PIXELS_PER_CM)
        number = font.render(str(hold_id), True, NUMBER_COLOR)
        surface.blit(number, number.get_rect(center=center))


def draw_climber(surface, wall, body, pose, selected):
    def line(start, end, color=CLIMBER_COLOR):
        pygame.draw.line(surface, color, to_screen(start, wall), to_screen(end, wall), 5)

    limbs = pose.limbs
    line(pose.hip_center, pose.shoulder_center)
    line(limbs["left_hand"].root, limbs["right_hand"].root)  # shoulders
    line(limbs["left_foot"].root, limbs["right_foot"].root)  # hips
    for name, limb in limbs.items():
        color = SELECTED_COLOR if name == selected else CLIMBER_COLOR
        line(limb.root, limb.joint, color)
        line(limb.joint, limb.end, color)
        pygame.draw.circle(surface, color, to_screen(limb.joint, wall), 4)

    # The head is only for looks. Its top is at the climber's full height.
    head_radius = 0.065 * body.height
    x, shoulder_y = pose.shoulder_center
    head_y = shoulder_y + (body.height - body.shoulder_height) - head_radius
    line(pose.shoulder_center, (x, head_y))
    pygame.draw.circle(
        surface, CLIMBER_COLOR, to_screen((x, head_y), wall), head_radius * PIXELS_PER_CM
    )


def draw_text(surface, text, x, y, size=22):
    """Draw text that wraps at the panel's width. Returns the y below it."""
    font = pygame.font.Font(None, size)
    picture = font.render(text, True, TEXT_COLOR, None, PANEL_WIDTH - MARGIN)
    surface.blit(picture, (x, y))
    return y + max(picture.get_height(), font.get_linesize())


def panel_x(surface):
    return surface.get_width() - PANEL_WIDTH


def draw_energy(surface, energy, starting_energy, y):
    """Draw the energy number and bar. Returns the y of the bar."""
    x = panel_x(surface)
    y = draw_text(surface, f"Energy: {energy:.1f}", x, y, 30)

    bar_width = PANEL_WIDTH - MARGIN
    filled = round(bar_width * energy / starting_energy)
    pygame.draw.rect(surface, ENERGY_BACK_COLOR, (x, y, bar_width, 14))
    pygame.draw.rect(surface, ENERGY_COLOR, (x, y, filled, 14))
    return y


def draw_help(surface, lines):
    y = surface.get_height() - 190
    for text in lines:
        y = draw_text(surface, text, panel_x(surface), y)


def draw_panel(surface, game):
    y = draw_energy(surface, game.state.energy, game.config.starting_energy, MARGIN)
    draw_text(surface, game.message, panel_x(surface), y + 40, 26)
    draw_help(surface, HELP_LINES)


def draw_game(surface, game):
    draw_wall(surface, game.wall)
    draw_climber(surface, game.wall, game.body, game.pose, game.selected)
    draw_holds(surface, game.wall)  # after the climber, so the numbers stay readable
    draw_panel(surface, game)


def handle_event(event, game):
    """Pass a click or key press on to the game."""
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        game.click(to_wall(event.pos, game.wall))
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
        game.reset()
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
        game.deselect()


def open_window(wall):
    pygame.init()
    # SCALED shrinks the picture if the screen is too small for it.
    surface = pygame.display.set_mode(
        window_size(wall), pygame.SCALED | pygame.RESIZABLE
    )
    pygame.display.set_caption("virtual-climber")
    return surface


def run(game):
    """Open the window and play until the user closes it."""
    surface = open_window(game.wall)
    clock = pygame.time.Clock()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            else:
                handle_event(event, game)
        draw_game(surface, game)
        pygame.display.flip()
        clock.tick(30)  # at most 30 pictures per second
    pygame.quit()
