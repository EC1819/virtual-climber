"""Draw the wall and its holds.

Everything is drawn BIG times too large and then shrunk, for smooth edges.
"""

import math
import random

import pygame

from colors import (
    BACKGROUND,
    BOLT_HOLE_COLOR,
    FINISH_COLOR,
    FINISH_RING_COLOR,
    HOLD_BOLT_COLOR,
    HOLD_COLORS,
    MAT_COLOR,
    MAT_EDGE_COLOR,
    NUMBER_COLOR,
    PANEL_LINE_COLOR,
    WALL_COLOR,
)

PIXELS_PER_CM = 2
MARGIN = 20  # empty pixels around the wall
BIG = 3  # how many times too large everything is drawn before shrinking
BIG_PIXELS_PER_CM = BIG * PIXELS_PER_CM

# All in cm
PANEL_SIZE = (100, 120)  # width and height of one wall panel
BOLT_HOLE_SPACING = 20
FINISH_RING_RADIUS = 8
SHADOW_SHIFT = (1.2, -1.6)  # to the right and down

SHADOW_DARKNESS = 90  # from 0 (invisible) to 255 (black)


def picture_size(wall):
    """The pixels for the wall and its margins, without the text panel."""
    return (
        round(wall.width * PIXELS_PER_CM) + 2 * MARGIN,
        round(wall.height * PIXELS_PER_CM) + 2 * MARGIN,
    )


def to_big(point, wall):
    """Turn cm into pixels of the big picture. Screens count y down from the
    top, so y is flipped."""
    x, y = point
    return (
        BIG * MARGIN + x * BIG_PIXELS_PER_CM,
        BIG * MARGIN + (wall.height - y) * BIG_PIXELS_PER_CM,
    )


def to_screen(point, wall):
    """Turn cm into pixels of the window."""
    x, y = to_big(point, wall)
    return round(x / BIG), round(y / BIG)


def to_wall(pixel, wall):
    """The opposite of to_screen: turn a clicked pixel into cm."""
    pixel_x, pixel_y = pixel
    return (
        (pixel_x - MARGIN) / PIXELS_PER_CM,
        wall.height - (pixel_y - MARGIN) / PIXELS_PER_CM,
    )


class WallPicture:
    """The wall and its holds, drawn once and reused for every frame."""

    def __init__(self, wall):
        self.show_numbers = True
        self._picture = make_wall_picture(wall)
        # Ready-made too, because adding the numbers every frame takes time.
        self._picture_with_numbers = self._picture.copy()
        self._picture_with_numbers.blit(make_numbers_picture(wall), (0, 0))

    def handle_key(self, key):
        if key == pygame.K_n:
            self.show_numbers = not self.show_numbers

    def draw(self, surface):
        surface.fill(BACKGROUND)
        picture = self._picture_with_numbers if self.show_numbers else self._picture
        surface.blit(picture, (0, 0))


def make_wall_picture(wall):
    width, height = picture_size(wall)
    big = pygame.Surface((width * BIG, height * BIG))
    draw_panels(big, wall)
    draw_shadows(big, wall)
    finish_holds = set(wall.finish.values())
    for hold_id, position in wall.holds.items():
        draw_hold(big, wall, hold_id, position, hold_id in finish_holds)
    return pygame.transform.smoothscale(big, (width, height))


def draw_panels(big, wall):
    """Draw the empty wall: panels, bolt holes and the mat."""
    big.fill(BACKGROUND)
    left, top = to_big((0, wall.height), wall)
    right, floor = to_big((wall.width, 0), wall)
    pygame.draw.rect(big, WALL_COLOR, (left, top, right - left, floor - top))

    panel_width, panel_height = PANEL_SIZE
    thick = 2 * BIG
    for x in range(panel_width, math.ceil(wall.width), panel_width):
        line_x, _ = to_big((x, 0), wall)
        pygame.draw.line(big, PANEL_LINE_COLOR, (line_x, top), (line_x, floor), thick)
    for y in range(panel_height, math.ceil(wall.height), panel_height):
        _, line_y = to_big((0, y), wall)
        pygame.draw.line(big, PANEL_LINE_COLOR, (left, line_y), (right, line_y), thick)

    # Start half a step in, so no bolt hole is on the edge between two panels.
    half = BOLT_HOLE_SPACING // 2
    for x in range(half, math.ceil(wall.width), BOLT_HOLE_SPACING):
        for y in range(half, math.ceil(wall.height), BOLT_HOLE_SPACING):
            pygame.draw.circle(big, BOLT_HOLE_COLOR, to_big((x, y), wall), 2 * BIG)

    # The mat fills everything below the floor line, y = 0.
    pygame.draw.rect(big, MAT_COLOR, (0, floor, big.get_width(), big.get_height()))
    pygame.draw.rect(big, MAT_EDGE_COLOR, (0, floor, big.get_width(), 4 * BIG))


def hold_shape(hold_id):
    """The outline of a hold, as points in cm around its center.

    The hold's number is the seed, so a hold has the same shape every time.
    """
    rng = random.Random(hold_id)
    half_width = rng.uniform(6.5, 7.8)
    half_height = rng.uniform(5, 6.5)
    corners = 8
    points = []
    for corner in range(corners):
        angle = 2 * math.pi * corner / corners
        push = rng.uniform(0.72, 1)  # how far this corner is pushed inward
        points.append(
            (push * half_width * math.cos(angle), push * half_height * math.sin(angle))
        )
    return round_corners(points, times=3)


def round_corners(points, times):
    """Cut every corner off, a few times. Each time the shape gets rounder."""
    for _ in range(times):
        cut = []
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
            # Replace each side by its middle half, which leaves out the corners.
            cut.append((0.75 * x1 + 0.25 * x2, 0.75 * y1 + 0.25 * y2))
            cut.append((0.25 * x1 + 0.75 * x2, 0.25 * y1 + 0.75 * y2))
        points = cut
    return points


def hold_color(hold_id, is_finish):
    return FINISH_COLOR if is_finish else HOLD_COLORS[hold_id % len(HOLD_COLORS)]


def place_shape(shape, center, wall, size=1, shift=(0, 0)):
    """Move a shape to its place on the big picture, made smaller by size."""
    return [
        to_big((center[0] + size * x + shift[0], center[1] + size * y + shift[1]), wall)
        for x, y in shape
    ]


def draw_shadows(big, wall):
    """Draw a black copy of every hold on a see-through layer, and blur it."""
    layer = pygame.Surface(big.get_size(), pygame.SRCALPHA)
    for hold_id, position in wall.holds.items():
        points = place_shape(hold_shape(hold_id), position, wall, shift=SHADOW_SHIFT)
        pygame.draw.polygon(layer, (0, 0, 0, SHADOW_DARKNESS), points)
    big.blit(pygame.transform.gaussian_blur(layer, 2 * BIG), (0, 0))


def draw_hold(big, wall, hold_id, position, is_finish):
    """Draw a hold as three layers: a dark edge, its color and a light top."""
    shape = hold_shape(hold_id)
    color = pygame.Color(hold_color(hold_id, is_finish))
    dark = color.lerp("black", 0.35)  # 35% of the way to black
    light = color.lerp("white", 0.25)

    pygame.draw.polygon(big, dark, place_shape(shape, position, wall))
    pygame.draw.polygon(
        big, color, place_shape(shape, position, wall, size=0.84, shift=(0, 0.7))
    )
    pygame.draw.polygon(
        big, light, place_shape(shape, position, wall, size=0.5, shift=(-0.6, 1.6))
    )
    center = to_big(position, wall)
    pygame.draw.circle(big, HOLD_BOLT_COLOR, center, 0.9 * BIG_PIXELS_PER_CM)
    if is_finish:
        radius = FINISH_RING_RADIUS * BIG_PIXELS_PER_CM
        pygame.draw.circle(big, FINISH_RING_COLOR, center, radius, 2 * BIG)


def make_numbers_picture(wall):
    """The hold numbers on a see-through picture, so they can be left out."""
    picture = pygame.Surface(picture_size(wall), pygame.SRCALPHA)
    font = pygame.font.Font(None, 17)
    for hold_id, position in wall.holds.items():
        number = font.render(str(hold_id), True, NUMBER_COLOR)
        x, y = to_screen(position, wall)
        picture.blit(number, number.get_rect(midleft=(x + 13, y - 12)))
    return picture
